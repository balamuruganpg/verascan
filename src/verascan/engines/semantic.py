"""Semantic similarity detection via sentence-transformers + FAISS.

This module is **optional** — install with ``pip install verascan[semantic]``.

When TensorFlow is also installed, sentence-transformers can fail to import
due to Keras version conflicts. We handle this gracefully: if the import
fails for *any* reason, we report clear instructions rather than a cryptic
traceback.
"""

from __future__ import annotations

import logging
import math
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable
from decimal import Decimal
from functools import lru_cache
from itertools import accumulate, groupby
from numbers import Integral, Real
from typing import Any

import numpy as np
from tqdm import tqdm

import verascan._env  # noqa: F401
from verascan.normalize import space_identifier_separators
from verascan.report import MatchRecord, binary64_cutoff, stored_similarity

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dependency availability (Lazy probing)
# ---------------------------------------------------------------------------

_PROBED: bool = False
_SEMANTIC_ERROR: str | None = None


def _probe_semantic_deps() -> str | None:
    """Try importing semantic deps and return an error string or ``None``."""
    global _PROBED, _SEMANTIC_ERROR  # noqa: PLW0603
    if _PROBED:
        return _SEMANTIC_ERROR

    errors: list[str] = []

    # -- sentence-transformers -------------------------------------------
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        errors.append("sentence-transformers (not installed)")
    except Exception as exc:
        # Covers Keras/TF conflicts, broken installs, etc.
        errors.append(f"sentence-transformers ({type(exc).__name__}: {exc})")

    # -- faiss -----------------------------------------------------------
    try:
        import faiss  # noqa: F401
    except ImportError:
        errors.append("faiss-cpu (not installed)")
    except Exception as exc:
        errors.append(f"faiss-cpu ({type(exc).__name__}: {exc})")

    _PROBED = True
    if errors:
        _SEMANTIC_ERROR = (
            "Semantic matching is unavailable.\n"
            "  Problems:\n" + "\n".join(f"    - {e}" for e in errors) + "\n\n"
            "  To fix, run:  pip install verascan[semantic]\n"
            "  If you have TensorFlow/Keras conflicts, also try:\n"
            "    pip install tf-keras\n"
            "    # or: pip uninstall tensorflow keras  (if you don't need TF)"
        )
    else:
        _SEMANTIC_ERROR = None

    return _SEMANTIC_ERROR


def is_available() -> bool:
    """Return ``True`` if semantic matching dependencies are usable."""
    return _probe_semantic_deps() is None


def require() -> None:
    """Raise :class:`ImportError` with actionable message if deps are broken."""
    err = _probe_semantic_deps()
    if err is not None:
        raise ImportError(err)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

# Passages overlap so a shared ending past the model window can still match.
_PASSAGE_WINDOW = 32
_PASSAGE_STRIDE = 16
# Every window must clear this before a score of 1.0 means the same document.
_SAME_WINDOW = 0.9995
_IDENTITY_CAP = 0.9999
_SIM_CHUNK = 4096
# A one-word or other short token span is not a contained passage.
_MIN_CONTAINED_TOKENS = 6
# One lexical word is not a passage, even when WordPiece splits it.
_MIN_CONTAINED_WORDS = 2
_NEAR_CONTAINED_SCORE = 0.95
# A passage split across documents is covered by pieces at least this long.
_MIN_SPLIT_PIECE = 2
_SPLIT_COVER_SCORE = 0.90
_MAX_TRAILING_COMMENT_WORDS = 2


def _validate_semantic_parameters(threshold: float, batch_size: int) -> None:
    """Validate the options for cosine similarity and encoding before importing extras."""
    if (
        isinstance(threshold, (bool, np.bool_, np.timedelta64))
        or not isinstance(threshold, (Real, Decimal))
        or (isinstance(threshold, Decimal) and not threshold.is_finite())
        or not 0.0 <= threshold <= 1.0
    ):
        raise ValueError("Semantic threshold must be between 0 and 1.")
    if isinstance(batch_size, (bool, np.bool_, np.timedelta64)) or not isinstance(batch_size, Integral):
        raise TypeError("batch_size must be an integer.")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")


def _content_limit(model: Any) -> int | None:
    """Tokens the model can embed, excluding special tokens. ``None`` skips windows."""
    tokenizer = getattr(model, "tokenizer", None)
    max_seq = getattr(model, "max_seq_length", None)
    if tokenizer is None or max_seq is None:
        return None
    try:
        limit = int(max_seq)
    except (TypeError, ValueError):
        return None
    counter = getattr(tokenizer, "num_special_tokens_to_add", None)
    special = 0
    if counter is not None:
        try:
            special = int(counter(False))
        except TypeError:
            try:
                special = int(counter())
            except (TypeError, ValueError):
                special = 0
        except ValueError:
            special = 0
    limit -= special
    if limit < 1:
        return None
    return limit


def _token_ids(tokenizer: Any, text: str) -> list[Any] | None:
    encode = getattr(tokenizer, "encode", None)
    if encode is None:
        return None
    try:
        # verbose=False avoids a false "indexing errors" warning on long text
        # we only tokenize so it can be split into windows.
        ids = encode(text, add_special_tokens=False, verbose=False)
    except TypeError:
        try:
            ids = encode(text, add_special_tokens=False)
        except TypeError:
            ids = encode(text)
    if isinstance(ids, dict):
        ids = ids.get("input_ids", [])
    try:
        return list(ids)
    except TypeError:
        return None


def _sliding(ids: list[Any], window: int, stride: int) -> list[list[Any]]:
    if len(ids) <= window:
        return [ids]
    chunks: list[list[Any]] = []
    start = 0
    while start < len(ids):
        chunks.append(ids[start : start + window])
        if start + window >= len(ids):
            break
        start += stride
    return chunks


def _prepare_text(model: Any, text: str) -> tuple[list[str], list[Any] | None]:
    """Return passage strings and the token ids they were cut from.

    Short strings, including empty and whitespace-only text, stay intact so
    their embedding matches a single ``encode`` call. Token ids are ``None``
    when the text cannot be tokenized. An empty list is a real tokenization
    of blank text and is not treated as a contained passage.
    """
    limit = _content_limit(model)
    tokenizer = getattr(model, "tokenizer", None)
    if limit is None or tokenizer is None:
        return [text], None
    ids = _token_ids(tokenizer, text)
    if ids is None or len(ids) <= limit:
        return [text], ids
    decode = getattr(tokenizer, "decode", None)
    if decode is None:
        return [text], ids
    window = min(_PASSAGE_WINDOW, limit)
    stride = min(_PASSAGE_STRIDE, window)
    segments: list[str] = []
    for chunk in _sliding(ids, window, stride):
        piece = decode(chunk)
        segments.append(piece if isinstance(piece, str) else str(piece))
    return (segments or [text]), ids


def _contains_token_span(haystack: list[Any], needle: list[Any]) -> bool:
    """True when every token of *needle* sits in *haystack* as one slice."""
    if not needle or len(needle) > len(haystack):
        return False
    span = len(needle)
    if haystack[:span] == needle or haystack[-span:] == needle:
        return True
    first = needle[0]
    start = 1
    last = len(haystack) - span
    while start <= last:
        try:
            found = haystack.index(first, start, last + 1)
        except ValueError:
            return False
        if haystack[found : found + span] == needle:
            return True
        start = found + 1
    return False


def _pair_contains(eval_ids: list[Any] | None, train_ids: list[Any] | None) -> bool:
    """True when one text's tokens are a proper subspan of the other's.

    Equal lengths are document identity and stay on the embedding path.
    Blank token lists are not a passage contained in something else. A span
    shorter than :data:`_MIN_CONTAINED_TOKENS` is not a passage either: one
    common word is a subspan of almost any document.
    """
    if not eval_ids or not train_ids or len(eval_ids) == len(train_ids):
        return False
    if len(eval_ids) < len(train_ids):
        if len(eval_ids) < _MIN_CONTAINED_TOKENS:
            return False
        return _contains_token_span(train_ids, eval_ids)
    if len(train_ids) < _MIN_CONTAINED_TOKENS:
        return False
    return _contains_token_span(eval_ids, train_ids)


_PassageWord = tuple[tuple[Any, ...], bool]


def _containment_ids(
    ids: list[Any] | None, words: list[_PassageWord], unknown: set[Any]
) -> list[Any] | None:
    """Use the source spelling for unknown IDs without changing model input."""
    if ids is None or not any(token in unknown for token in ids):
        return ids
    spelled = [token for tokens, _ in words for token in tokens]
    # A slow tokenizer may tokenize words differently from a whole row.
    # Use the annotated IDs only when the two tokenizations agree.
    if [token[0] if isinstance(token, tuple) else token for token in spelled] != ids:
        return None
    return spelled


def _eligible_words(words: list[_PassageWord]) -> bool:
    return (
        sum(lexical for _, lexical in words) >= _MIN_CONTAINED_WORDS
        and sum(len(ids) for ids, _ in words) >= _MIN_CONTAINED_TOKENS
    )


def _score_contained_span() -> float:
    """Score a verbatim contained passage below whole-document agreement.

    Identical tokens embed to the same vector, so the span cosine is 1.
    The pair is stored at the identity cap even when the threshold is higher.
    A threshold above the cap then leaves the pair unmatched. Promoting the
    score to 1.0 would claim the shorter text is the same document.
    """
    return _IDENTITY_CAP


def _one_token_removed(shorter: list[_PassageWord], longer: list[_PassageWord]) -> bool:
    """True when *shorter* is *longer* with exactly one word removed."""
    if len(longer) != len(shorter) + 1:
        return False
    index = 0
    skipped = False
    for token in longer:
        if index < len(shorter) and shorter[index] == token:
            index += 1
        elif not skipped:
            skipped = True
        else:
            return False
    return skipped and index == len(shorter)


def _blocks_exchanged(passage: list[_PassageWord], segment: list[_PassageWord]) -> bool:
    """Recognize two intact lexical runs exchanging places."""
    for cut in range(_MIN_SPLIT_PIECE, len(segment) - _MIN_SPLIT_PIECE + 1):
        if (
            passage[0] == segment[cut]
            and passage == segment[cut:] + segment[:cut]
            and sum(word[1] for word in segment[:cut]) >= _MIN_SPLIT_PIECE
            and sum(word[1] for word in segment[cut:]) >= _MIN_SPLIT_PIECE
        ):
            return True
    return False


def _insertion_window(passage: list[_PassageWord], host: list[_PassageWord]) -> bool:
    window = len(passage) - 1
    if window < _MIN_CONTAINED_WORDS:
        return False
    # In equal-length rows, require the insertion to be inside the passage.
    edge_spans = (passage[1:], passage[:-1]) if len(passage) == len(host) else ()
    for start in range(len(host) - window + 1):
        segment = host[start : start + window]
        if segment in edge_spans:
            continue
        if _eligible_words(segment) and _one_token_removed(segment, passage):
            return True
    return False


def _one_edit_window(passage: list[_PassageWord], host: list[_PassageWord]) -> bool:
    """True when *passage* is one edit from a contiguous slice of *host*.

    The edit is one substitution, one insertion, one interior deletion, or
    one word swap. Two intact lexical blocks can also exchange places,
    including across two whole rows. The source span uses the same eligibility
    floor as verbatim containment.

    Dropping the first or last word of a window leaves a verbatim span. Six
    or more of those tokens are containment. Fewer than that is the same
    pair as hosting the shorter text, so it does not take this rescue.
    """
    length = len(passage)
    host_length = len(host)
    if length == 0:
        return False
    for start in range(host_length - length + 1):
        segment = host[start : start + length]
        diffs = [offset for offset in range(length) if segment[offset] != passage[offset]]
        if not _eligible_words(segment):
            continue
        if length < host_length and len(diffs) == 1:
            return True
        if (
            len(diffs) == 2
            and segment[diffs[0]] == passage[diffs[1]]
            and segment[diffs[1]] == passage[diffs[0]]
        ):
            return True
        if (
            len(diffs) > 2
            and Counter(passage[i] for i in diffs) == Counter(segment[i] for i in diffs)
            and _blocks_exchanged(passage, segment)
        ):
            return True
    # One deleted interior word leaves a passage one word shorter than the
    # original. An edge deletion is a verbatim span of the host, so it stays
    # on the containment path instead of borrowing the neighboring word.
    window = length + 1
    if window <= host_length:
        for start in range(host_length - window + 1):
            segment = host[start : start + window]
            if segment[1:] == passage or segment[:-1] == passage:
                continue
            if _eligible_words(segment) and _one_token_removed(passage, segment):
                return True
    # Either row can contain the insertion when they have equal lengths.
    return _insertion_window(passage, host) or (
        length == host_length and _insertion_window(host, passage)
    )


def _tokenizer_words(tokenizer: Any, text: str, unknown: set[Any]) -> list[_PassageWord] | None:
    """Group subword IDs by the fast tokenizer's pre-tokenization boundaries."""
    if not getattr(tokenizer, "is_fast", False):
        return None
    encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    tokens = zip(encoding.word_ids(), encoding["input_ids"], encoding["offset_mapping"])
    words: list[_PassageWord] = []
    for _, group in groupby(tokens, key=lambda token: token[0]):
        ids = []
        lexical = False
        for _, token_id, (start, end) in group:
            surface = text[start:end]
            ids.append((token_id, surface or text) if token_id in unknown else token_id)
            lexical |= any(char.isalnum() for char in surface)
        words.append((tuple(ids), lexical))
    return words


def _is_lexical_character(char: str) -> bool:
    return char.isalnum() or unicodedata.category(char).startswith("M")


def _passage_word_reader(tokenizer: Any, unknown: set[Any]) -> Callable[[str], list[_PassageWord]]:
    @lru_cache(maxsize=8192)
    def encode_word(word: str) -> _PassageWord:
        ids = _token_ids(tokenizer, word)
        lexical = any(char.isalnum() for char in word)
        if ids is None:
            return (word.lower(),), lexical
        if ids and lexical and not all(map(_is_lexical_character, word)):
            # Slow tokenizers lack offsets. Probe the lexical parts alone so
            # an emitted punctuation token cannot qualify an ignored word.
            lexical = False
            for is_lexical, chars in groupby(word, _is_lexical_character):
                if is_lexical:
                    part = "".join(chars)
                    if any(char.isalnum() for char in part) and _token_ids(tokenizer, part):
                        lexical = True
                        break
        return tuple((token, word) if token in unknown else token for token in ids), lexical

    @lru_cache(maxsize=256)
    def extract(text: str) -> list[_PassageWord]:
        words = _tokenizer_words(tokenizer, text, unknown)
        if words is not None:
            return words
        return [word for word in map(encode_word, text.split()) if word[0]]

    return extract


def _boundary_matcher(
    tokenizer: Any, passage_words: Callable[[str], list[_PassageWord]]
) -> Callable[[str, str], bool]:
    """Build the near-passage check for brackets, comments and identifiers."""

    @lru_cache(maxsize=256)
    def reading(text: str) -> tuple[list[str], list[str], list[int], bool]:
        original = text.split()
        has_comment = False
        first_marker = max(1, len(original) - _MAX_TRAILING_COMMENT_WORDS - 1)
        for marker in range(len(original) - 1, first_marker - 1, -1):
            if not original[marker].startswith("#"):
                continue
            attached = original[marker][1:]
            comment = ([attached] if attached else []) + original[marker + 1 :]
            if 1 <= len(comment) <= _MAX_TRAILING_COMMENT_WORDS and any(
                char.isalnum() for word in comment for char in word
            ):
                original = original[:marker]
                has_comment = True
                break
        words: list[str] = []
        offsets = []
        changed = has_comment
        for index, word in enumerate(original):
            bare = space_identifier_separators(word.strip("()[]{}"))
            changed |= bare != word
            for part in bare.casefold().split():
                words.append(part)
                offsets.append(index)
        return words, original, offsets, changed

    @lru_cache(maxsize=8192)
    def enough_tokens(text: str) -> bool:
        ids = _token_ids(tokenizer, text)
        return ids is not None and len(ids) >= _MIN_CONTAINED_TOKENS

    def matches(left: str, right: str) -> bool:
        if not any(char in left or char in right for char in "_#()[]{}"):
            return False
        left_reading, right_reading = reading(left), reading(right)
        if not (left_reading[3] or right_reading[3]):
            return False
        (passage, raw, _, _), (host, host_raw, offsets, _) = sorted(
            (left_reading, right_reading), key=lambda item: len(item[0])
        )
        if not (_eligible_words(passage_words(" ".join(passage))) and enough_tokens(" ".join(raw))):
            return False
        for start in range(len(host) - len(passage) + 1):
            end = start + len(passage)
            if host[start:end] != passage:
                continue
            first, last = offsets[start], offsets[end - 1]
            # Match complete original words. A fragment of an identifier
            # cannot borrow the rest of that identifier to meet the floor.
            if (start and offsets[start - 1] == first) or (
                end < len(host) and offsets[end] == last
            ):
                continue
            if enough_tokens(" ".join(host_raw[first : last + 1])):
                return True
        return False

    return matches


def _split_passage_pairs(
    train_words: list[list[_PassageWord]], eval_words: list[list[_PassageWord]]
) -> set[tuple[int, int]]:
    """Training rows that together tile an evaluation passage.

    Each piece is a contiguous run of at least :data:`_MIN_SPLIT_PIECE`
    words. A cover that uses only one document is verbatim containment and
    is left to that path. Identical training rows share the span search.
    """
    documents: dict[tuple[_PassageWord, ...], list[int]] = defaultdict(list)
    for doc_index, words in enumerate(train_words):
        documents[tuple(words)].append(doc_index)
    doc_rows = list(documents.values())
    positions: dict[tuple[_PassageWord, _PassageWord], list[tuple[int, int]]] = defaultdict(list)
    for doc_index, document in enumerate(documents):
        for pos, pair in enumerate(zip(document, document[1:])):
            positions[pair].append((doc_index, pos))

    return {
        (eval_index, doc_index)
        for eval_index, words in enumerate(eval_words)
        if _eligible_words(words)
        for doc_index in _split_cover_rows(words, doc_rows, positions)
    }


def _split_cover_rows(
    words: list[_PassageWord],
    doc_rows: list[list[int]],
    positions: dict[tuple[_PassageWord, _PassageWord], list[tuple[int, int]]],
) -> set[int]:
    """Find the rows that can participate in a complete multi-row cover."""
    length = len(words)
    lexical_prefix = list(accumulate((int(lexical) for _, lexical in words), initial=0))
    # At each offset, two row IDs suffice to tell whether a cover can
    # use a row different from any particular candidate.
    suffix_rows: list[set[int] | None] = [None] * length + [set()]
    spans: list[dict[int, int]] = [{} for _ in words]
    next_lengths: dict[tuple[int, int], int] = {}
    for start in range(length - _MIN_SPLIT_PIECE, -1, -1):
        longest = spans[start]
        lengths: dict[tuple[int, int], int] = {}
        for doc_index, pos in positions.get((words[start], words[start + 1]), ()):
            matched = 1 + next_lengths.get((doc_index, pos + 1), 1)
            lengths[doc_index, pos] = matched
            longest[doc_index] = max(longest.get(doc_index, 0), matched)
        next_lengths = lengths

        rows: set[int] = set()
        # Two representatives suffice to decide whether a cover can use
        # a row other than any one candidate, even for duplicate documents.
        for doc_index, matched in longest.items():
            for end in range(start + _MIN_SPLIT_PIECE, start + matched + 1):
                suffix = suffix_rows[end]
                if suffix is None or lexical_prefix[end] - lexical_prefix[start] < _MIN_SPLIT_PIECE:
                    continue
                rows.update(suffix | set(doc_rows[doc_index][:2]))
                if len(rows) >= 2:
                    break
            if len(rows) >= 2:
                break
        if rows:
            suffix_rows[start] = rows

    covered: set[int] = set()
    prefix_rows: list[set[int] | None] = [set()] + [None] * length
    for start in range(length):
        prefix = prefix_rows[start]
        if prefix is None:
            continue
        for doc_index, matched in spans[start].items():
            row_ids = doc_rows[doc_index]
            for end in range(start + _MIN_SPLIT_PIECE, start + matched + 1):
                suffix = suffix_rows[end]
                if suffix is None or lexical_prefix[end] - lexical_prefix[start] < _MIN_SPLIT_PIECE:
                    continue
                other_rows = prefix | suffix
                covered.update(row for row in row_ids if other_rows - {row})
                reached = prefix_rows[end]
                if reached is None:
                    reached = set()
                    prefix_rows[end] = reached
                if len(reached) < 2:
                    reached.update(prefix | set(row_ids[:2]))

    return covered


def _lexical_score(base: float, floor: float, threshold: float) -> float:
    """Keep a rescued passage at or above *threshold* without calling it identical.

    The floor stays above the default threshold. A higher threshold lifts the
    stored score with it, up to the identity cap. A threshold above that cap
    leaves the pair unmatched, the same way a verbatim contained passage does.
    """
    lifted = floor
    if math.isfinite(base):
        lifted = max(base, floor)
    if math.isfinite(threshold):
        lifted = max(lifted, threshold)
    return min(lifted, _IDENTITY_CAP)


def _adjust_semantic_score(
    eval_words: list[_PassageWord],
    train_words: list[_PassageWord],
    eval_ids: list[Any] | None,
    train_ids: list[Any] | None,
    cosine: float,
    *,
    eval_text: str,
    train_text: str,
    boundary_match: Callable[[str, str], bool],
    split_pair: bool,
    threshold: float,
) -> float:
    """Prefer a lexical passage score over a diluted window cosine."""
    if eval_text == train_text:
        return 1.0
    passage, host = sorted((eval_words, train_words), key=len)
    if _pair_contains(eval_ids, train_ids):
        assert eval_ids is not None and train_ids is not None
        contained = eval_words if len(eval_ids) < len(train_ids) else train_words
        if sum(lexical for _, lexical in contained) >= _MIN_CONTAINED_WORDS:
            return _score_contained_span()
    elif sum(lexical for _, lexical in passage) >= _MIN_CONTAINED_WORDS and _one_edit_window(
        passage, host
    ):
        return _lexical_score(cosine, _NEAR_CONTAINED_SCORE, threshold)
    if boundary_match(eval_text, train_text):
        return _lexical_score(cosine, _NEAR_CONTAINED_SCORE, threshold)
    if split_pair:
        return _lexical_score(cosine, _SPLIT_COVER_SCORE, threshold)
    return cosine


def _encode_matrix(model: Any, texts: list[str], batch_size: int, show_progress: bool) -> Any:
    import numpy as np

    matrix = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.ascontiguousarray(matrix, dtype=np.float32)


def _pair_evidence(eval_mat: Any, train_mat: Any) -> tuple[float, bool]:
    """Max cosine, and whether every window on both sides clears ``_SAME_WINDOW``."""
    import numpy as np

    evidence = -math.inf
    eval_best = np.full(eval_mat.shape[0], -math.inf, dtype=np.float64)
    windows_match = True
    for start in range(0, train_mat.shape[0], _SIM_CHUNK):
        sims = eval_mat @ train_mat[start : start + _SIM_CHUNK].T
        evidence = max(evidence, float(np.max(sims)))
        eval_best = np.maximum(eval_best, np.max(sims, axis=1))
        if not bool(np.all(np.max(sims, axis=0) >= _SAME_WINDOW)):
            windows_match = False
    fully_same = windows_match and bool(np.all(eval_best >= _SAME_WINDOW))
    return evidence, fully_same


def _append_match(
    matches: list[MatchRecord],
    *,
    eval_idx: int,
    train_idx: int,
    eval_texts: list[str],
    train_texts: list[str],
    raw_score: float,
    threshold: float,
) -> None:
    if not math.isfinite(raw_score) or raw_score < threshold:
        return
    raw_score = min(raw_score, 1.0)
    matches.append(
        MatchRecord(
            eval_index=eval_idx,
            train_index=train_idx,
            eval_text=eval_texts[eval_idx],
            train_text=train_texts[train_idx],
            score=stored_similarity(raw_score, threshold),
            method="semantic",
            raw_score=raw_score,
        )
    )


def _faiss_matches(
    model: Any,
    train_texts: list[str],
    eval_texts: list[str],
    train_ids: list[list[Any] | None],
    eval_ids: list[list[Any] | None],
    split_pairs: set[tuple[int, int]],
    train_words: list[list[_PassageWord]],
    eval_words: list[list[_PassageWord]],
    *,
    boundary_match: Callable[[str, str], bool],
    threshold: float,
    batch_size: int,
    show_progress: bool,
) -> list[MatchRecord]:
    """Every training row at or above *threshold*. The index order is not assumed."""
    import faiss  # type: ignore[import-untyped]

    logger.info("Encoding %d train texts ...", len(train_texts))
    train_embs = _encode_matrix(model, train_texts, batch_size, show_progress)
    logger.info("Encoding %d eval texts ...", len(eval_texts))
    eval_embs = _encode_matrix(model, eval_texts, batch_size, show_progress)

    index = faiss.IndexFlatIP(train_embs.shape[1])
    index.add(train_embs)
    # k covers the whole training set. A top-10 cap hid extra copies of one row.
    scores_all, indices_all = index.search(eval_embs, len(train_texts))

    matches: list[MatchRecord] = []
    for eval_idx in tqdm(
        range(len(eval_texts)),
        desc="Semantic scan",
        disable=not show_progress,
        leave=False,
    ):
        seen: set[int] = set()
        for rank in range(len(train_texts)):
            train_idx = int(indices_all[eval_idx][rank])
            if train_idx < 0 or train_idx in seen:
                continue
            seen.add(train_idx)
            raw_score = _adjust_semantic_score(
                eval_words[eval_idx],
                train_words[train_idx],
                eval_ids[eval_idx],
                train_ids[train_idx],
                float(scores_all[eval_idx][rank]),
                eval_text=eval_texts[eval_idx],
                train_text=train_texts[train_idx],
                boundary_match=boundary_match,
                split_pair=(eval_idx, train_idx) in split_pairs,
                threshold=threshold,
            )
            _append_match(
                matches,
                eval_idx=eval_idx,
                train_idx=train_idx,
                eval_texts=eval_texts,
                train_texts=train_texts,
                raw_score=raw_score,
                threshold=threshold,
            )
    return matches


def _passage_matches(
    model: Any,
    train_texts: list[str],
    eval_texts: list[str],
    train_segments: list[list[str]],
    eval_segments: list[list[str]],
    train_ids: list[list[Any] | None],
    eval_ids: list[list[Any] | None],
    split_pairs: set[tuple[int, int]],
    train_words: list[list[_PassageWord]],
    eval_words: list[list[_PassageWord]],
    *,
    boundary_match: Callable[[str, str], bool],
    threshold: float,
    batch_size: int,
    show_progress: bool,
) -> list[MatchRecord]:
    """Score each document by its best passage, and cap identity when windows disagree."""
    train_spans: list[tuple[int, int]] = []
    flat_train: list[str] = []
    for segments in train_segments:
        train_spans.append((len(flat_train), len(flat_train) + len(segments)))
        flat_train.extend(segments)
    eval_spans: list[tuple[int, int]] = []
    flat_eval: list[str] = []
    for segments in eval_segments:
        eval_spans.append((len(flat_eval), len(flat_eval) + len(segments)))
        flat_eval.extend(segments)

    logger.info("Encoding %d train passages ...", len(flat_train))
    train_emb = _encode_matrix(model, flat_train, batch_size, show_progress)
    logger.info("Encoding %d eval passages ...", len(flat_eval))
    eval_emb = _encode_matrix(model, flat_eval, batch_size, show_progress)

    matches: list[MatchRecord] = []
    for eval_idx in tqdm(
        range(len(eval_texts)),
        desc="Semantic scan",
        disable=not show_progress,
        leave=False,
    ):
        eval_start, eval_end = eval_spans[eval_idx]
        eval_mat = eval_emb[eval_start:eval_end]
        ranked: list[tuple[float, int]] = []
        for train_idx, (train_start, train_end) in enumerate(train_spans):
            evidence, fully_same = _pair_evidence(eval_mat, train_emb[train_start:train_end])
            # Fixed windows dilute a short passage. Lexical containment,
            # a one-word edit, or a split across documents replaces that cosine.
            cosine = evidence if fully_same else min(evidence, _IDENTITY_CAP)
            raw = _adjust_semantic_score(
                eval_words[eval_idx],
                train_words[train_idx],
                eval_ids[eval_idx],
                train_ids[train_idx],
                cosine,
                eval_text=eval_texts[eval_idx],
                train_text=train_texts[train_idx],
                boundary_match=boundary_match,
                split_pair=(eval_idx, train_idx) in split_pairs,
                threshold=threshold,
            )
            if raw >= threshold:
                ranked.append((raw, train_idx))
        for raw, train_idx in sorted(ranked, key=lambda item: (-item[0], item[1])):
            _append_match(
                matches,
                eval_idx=eval_idx,
                train_idx=train_idx,
                eval_texts=eval_texts,
                train_texts=train_texts,
                raw_score=raw,
                threshold=threshold,
            )
    return matches


def find_semantic_matches(
    train_texts: list[str],
    eval_texts: list[str],
    *,
    threshold: float = 0.85,
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 64,
    show_progress: bool = True,
) -> list[MatchRecord]:
    """Return every pair whose passage cosine is at least *threshold*.

    Texts that fit in the model window are embedded as a single string, so
    short, empty, and whitespace inputs keep their original scores. Longer
    texts are split into overlapping passages. A score of 1.0 means those
    passages agree; a shared prefix alone cannot report document identity.

    A verbatim passage of at least six tokens and two lexical words contained in the
    other text is scored from that token span, including an evaluation row
    that is exactly the ending of a longer training row. One lexical word
    is not that passage, including a word the tokenizer splits into six
    pieces. The span cosine is 1. It is reported at the identity cap, which
    is below 1, including when *threshold* is higher than the cap. A higher
    threshold does not relabel the shorter text as the same document.

    One inserted, substituted, or swapped word inside such a passage stays at
    or above *threshold*, up to the identity cap. So do an interior deletion,
    two intact blocks exchanging places, brackets, a short trailing comment,
    or an underscore read as a word boundary. Deleting an edge word leaves a verbatim span:
    six or more tokens keep the containment cap, and a shorter span stays
    unmatched. A passage whose contiguous pieces of at least two words sit
    in different training rows stays at or above *threshold* up to the cap
    too. Neither rescued score is 1. A threshold above the cap leaves the
    pair unmatched. A single common word does not.

    Parameters
    ----------
    train_texts, eval_texts:
        Lists of raw text strings.
    threshold:
        Minimum cosine similarity to report. Must be between 0 and 1.
    model_name:
        Any model supported by ``sentence-transformers``.
    batch_size:
        Encoding batch size.
    show_progress:
        Show tqdm progress bars.

    Raises
    ------
    ValueError
        If *threshold* is outside ``[0, 1]`` or *batch_size* is below 1.
    TypeError
        If *batch_size* is not an integer.
    ImportError
        If the semantic extras are not installed or broken.
    """
    _validate_semantic_parameters(threshold, batch_size)
    threshold = binary64_cutoff(threshold)
    batch_size = int(batch_size)
    require()

    if not train_texts or not eval_texts:
        return []

    from sentence_transformers import SentenceTransformer  # type: ignore[import-untyped]

    logger.info("Loading model '%s' ...", model_name)
    model = SentenceTransformer(model_name)
    tokenizer = getattr(model, "tokenizer", None)
    unknown = {
        "[UNK]",
        "<unk>",
        getattr(tokenizer, "unk_token", None),
        getattr(tokenizer, "unk_token_id", None),
    } - {None}
    prepared_train = [_prepare_text(model, text) for text in train_texts]
    prepared_eval = [_prepare_text(model, text) for text in eval_texts]
    train_segments = [segments for segments, _ids in prepared_train]
    eval_segments = [segments for segments, _ids in prepared_eval]
    passage_words = _passage_word_reader(tokenizer, unknown)
    train_words = [passage_words(text) for text in train_texts]
    eval_words = [passage_words(text) for text in eval_texts]
    train_ids = [
        _containment_ids(ids, words, unknown)
        for (_, ids), words in zip(prepared_train, train_words)
    ]
    eval_ids = [
        _containment_ids(ids, words, unknown) for (_, ids), words in zip(prepared_eval, eval_words)
    ]
    split_pairs = _split_passage_pairs(train_words, eval_words)
    boundary_match = _boundary_matcher(tokenizer, passage_words)
    windowed = any(
        len(segments) != 1 or segments[0] != text
        for segments, text in zip(train_segments, train_texts)
    ) or any(
        len(segments) != 1 or segments[0] != text
        for segments, text in zip(eval_segments, eval_texts)
    )
    if windowed:
        matches = _passage_matches(
            model,
            train_texts,
            eval_texts,
            train_segments,
            eval_segments,
            train_ids,
            eval_ids,
            split_pairs,
            train_words,
            eval_words,
            boundary_match=boundary_match,
            threshold=threshold,
            batch_size=batch_size,
            show_progress=show_progress,
        )
    else:
        matches = _faiss_matches(
            model,
            train_texts,
            eval_texts,
            train_ids,
            eval_ids,
            split_pairs,
            train_words,
            eval_words,
            boundary_match=boundary_match,
            threshold=threshold,
            batch_size=batch_size,
            show_progress=show_progress,
        )

    logger.info("Semantic scan complete: %d matches above %.2f", len(matches), threshold)
    return matches
