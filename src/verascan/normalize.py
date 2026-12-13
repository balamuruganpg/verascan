"""Shared text folding for exact, fuzzy, and n-gram comparison.

A zero-width character, an unusual space, or a confusable letter should not
hide a copy from the default scan. Format characters and exotic spaces are
read two ways — removed, and treated as spaces — and a pair still matches
when one character does both jobs. Callers match a pair when any reading
agrees.
"""

from __future__ import annotations

import re
import string
import unicodedata
from difflib import SequenceMatcher
from typing import NamedTuple

# Lowercase letters that spoof Latin, applied after ``str.lower``.
_CONFUSABLES = str.maketrans(
    {
        # Cyrillic
        "\u0430": "a",  # а
        "\u0432": "b",  # в
        "\u0435": "e",  # е
        "\u043a": "k",  # к
        "\u043c": "m",  # м
        "\u043d": "h",  # н
        "\u043e": "o",  # о
        "\u043f": "n",  # п
        "\u0440": "p",  # р
        "\u0441": "c",  # с
        "\u0442": "t",  # т
        "\u0443": "y",  # у
        "\u0445": "x",  # х
        "\u0454": "e",  # є
        "\u0456": "i",  # і
        "\u0458": "j",  # ј
        "\u0455": "s",  # ѕ
        "\u04bb": "h",  # һ
        "\u0501": "d",  # ԁ
        "\u051b": "q",  # ԛ
        "\u051d": "w",  # ԝ
        "\u0475": "v",  # ѵ
        "\u04cf": "i",  # ӏ
        # Greek
        "\u03b1": "a",  # α
        "\u03b9": "i",  # ι
        "\u03ba": "k",  # κ
        "\u03bd": "v",  # ν
        "\u03bf": "o",  # ο
        "\u03c1": "p",  # ρ
        # Armenian
        "\u0578": "n",  # ո
        "\u0585": "o",  # օ
        # Cherokee
        "\uab70": "d",  # ꭰ, lowercase of Ꭰ
        "\uab7a": "a",  # ꭺ, lowercase of Ꭺ
        "\uabaf": "c",  # ꮯ, lowercase of Ꮯ
        # Hebrew and Canadian Syllabics
        "\u05e1": "o",  # ס
        "\u1455": "c",  # ᑕ
        # Latin lookalikes
        "\u0131": "i",  # ı
        "\u0237": "j",  # ȷ
        "\u0251": "a",  # ɑ
        "\u0261": "g",  # ɡ
        "\u026a": "i",  # ɪ
        "\u1d0f": "o",  # ᴏ
    }
)
_BEFORE_CASE = str.maketrans({"İ": "I", "Ν": "N", "‘": "'", "’": "'", "‐": "-", "‑": "-", "–": "-"})
_IDENTIFIER_SEPARATOR = re.compile(r"(?<=[^\W_])_(?=[^\W_])")
_SURROGATE = re.compile(r"[\ud800-\udfff]")

# ASCII whitespace stays a real word boundary. Every other space can also
# sit inside a word (no-break, thin, figure, ideographic).
_HARD_SPACE = frozenset(" \t\n\r\v\f")
_SOFT_MARKS = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u2800\u3164\uffa0")

_NUMBER_PREFIX = re.compile(r"[+\-−]?\.?\d")
_NUMBER_LEADING_PUNCT = string.punctuation.translate(str.maketrans("", "", "-+."))
_NUMBER_TRAILING_PUNCT = string.punctuation.translate(str.maketrans("", "", "%-+."))


def space_identifier_separators(text: str) -> str:
    """Read an underscore between letters or digits as a word boundary."""
    return _IDENTIFIER_SEPARATOR.sub(" ", text)


def require_unicode_text(text: str, location: str = "") -> None:
    """Reject lone surrogates with a user-facing error before encoding."""
    if not text.isascii() and (match := _SURROGATE.search(text)):
        raise ValueError(f"Invalid Unicode{location}: unpaired surrogate U+{ord(match[0]):04X}.")


class FoldParts(NamedTuple):
    """Readings used by exact, fuzzy, and n-gram."""

    deleted: str
    spaced: str
    skeleton: str
    has_soft: bool


def _is_soft(char: str) -> bool:
    """True for a character that may be deleted or read as a space."""
    code = ord(char)
    if (
        unicodedata.category(char) == "Cf"
        or char in _SOFT_MARKS
        or 0x180B <= code <= 0x180D
        or code == 0x180F
        or 0xFE00 <= code <= 0xFE0F
        or 0xE0100 <= code <= 0xE01EF
    ):
        return True
    return char.isspace() and char not in _HARD_SPACE


def _fold(text: str) -> str:
    """Lowercase, compatibility-normalize, and map confusable letters.

    NFKC turns a no-break space into a normal space, which then splits a
    word. Exotic spaces are marked as format characters first, so each one
    can still be deleted or read as a space. A line or paragraph separator
    stays a real break. Normalize composed and decomposed Turkish capital I
    before case conversion and preserve the shape of Greek capital nu.
    """
    chars: list[str] = []
    for char in text:
        if char in "\u03f2\u03f9":
            # NFKC would turn the lunate form into an ordinary sigma.
            chars.append("c")
        elif unicodedata.category(char) in {"Zl", "Zp"}:
            chars.append(" ")
        elif _is_soft(char):
            chars.append("\u200b")
        else:
            chars.append(char)
    folded = unicodedata.normalize("NFKC", "".join(chars))
    return folded.translate(_BEFORE_CASE).lower().translate(_CONFUSABLES).casefold()


def _collapse(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join(text.split()))


def fold_parts(text: str) -> FoldParts:
    """Return the delete reading, the space reading, and the letter skeleton.

    The two readings are equal when *text* has no format characters and no
    exotic spaces. The skeleton is the word characters in order, after the
    same fold, and is how a mixed reading finds its plain counterpart.
    """
    folded = _fold(text)
    deleted_chars: list[str] = []
    spaced_chars: list[str] = []
    skeleton: list[str] = []
    has_soft = False
    for char in folded:
        if _is_soft(char):
            has_soft = True
            spaced_chars.append(" ")
            continue
        deleted_chars.append(char)
        spaced_chars.append(char)
        if not char.isspace():
            skeleton.append(char)
    return FoldParts(
        _collapse("".join(deleted_chars)),
        _collapse("".join(spaced_chars)),
        unicodedata.normalize("NFD", "".join(skeleton)),
        has_soft,
    )


def match_keys(text: str) -> tuple[str, str]:
    """Return the delete-format and space-format readings of *text*.

    The two strings are equal when *text* has no format characters or exotic
    spaces. A zero-width space inside a word agrees on the first reading. A
    zero-width space, word joiner, or no-break space used instead of a space
    agrees on the second.
    """
    parts = fold_parts(text)
    return parts.deleted, parts.spaced


class FoldLayout(NamedTuple):
    skeleton: str
    gaps: tuple[tuple[bool, bool], ...]


def fold_layout(text: str) -> FoldLayout:
    """Decomposed characters and the gap before each character, plus the tail.

    A gap is ``(has hard space, has soft character)``. Combining marks
    within a word are ordered as if the intervening soft gaps were deleted.
    """
    skeleton: list[str] = []
    gaps: list[tuple[bool, bool]] = []
    hard = False
    soft = False
    decomposed = unicodedata.normalize("NFD", _fold(text))
    for char in decomposed:
        if _is_soft(char):
            soft = True
            continue
        if char.isspace():
            hard = True
            continue
        gaps.append((hard, soft))
        skeleton.append(char)
        hard = False
        soft = False
    gaps.append((hard, soft))

    # NFD alone cannot reorder marks across a soft separator. Order each
    # run of marks while keeping the original slots for its optional gaps.
    if not decomposed.isascii():
        start = 0
        for end, char in enumerate(skeleton):
            combining = unicodedata.combining(char)
            if not combining or gaps[end][0]:
                if end - start > 1:
                    skeleton[start:end] = sorted(skeleton[start:end], key=unicodedata.combining)
                start = end if combining else end + 1
        if len(skeleton) - start > 1:
            skeleton[start:] = sorted(skeleton[start:], key=unicodedata.combining)
    return FoldLayout("".join(skeleton), tuple(gaps))


def _emission(left: tuple[bool, bool], right: tuple[bool, bool]) -> str | None:
    """``"space"`` or ``"empty"`` when both gaps can emit the same separator."""
    empty_ok = not left[0] and not right[0]
    space_ok = (left[0] or left[1]) and (right[0] or right[1])
    if left[0] or right[0]:
        return "space" if space_ok else None
    if empty_ok:
        return "empty"
    return "space" if space_ok else None


def resolved_words(left: str, right: str) -> list[str] | None:
    """Words both strings share after the fold, or ``None`` when they differ.

    A format character or an exotic space may be deleted or read as a space,
    including when the same character does both inside one string. A real
    space cannot be deleted, so ``"the cat"`` does not match ``"thecat"``.
    ASCII punctuation at the ends of words is stripped, matching n-gram tokens.
    """
    skeleton, left_gaps = fold_layout(left)
    other, right_gaps = fold_layout(right)
    if skeleton != other or len(left_gaps) != len(right_gaps):
        return None
    words: list[str] = []
    current: list[str] = []
    for index, char in enumerate(skeleton):
        if index:
            emission = _emission(left_gaps[index], right_gaps[index])
            if emission is None:
                return None
            if emission == "space":
                token = unicodedata.normalize("NFC", "".join(current)).strip(string.punctuation)
                if token:
                    words.append(token)
                current = []
        current.append(char)
    token = unicodedata.normalize("NFC", "".join(current)).strip(string.punctuation)
    if token:
        words.append(token)
    return words


def format_compatible(left: str, right: str) -> bool:
    """True when *left* and *right* are the same text after the fold."""
    return resolved_words(left, right) is not None


def _common_prefix_length(left: str, right: str) -> int:
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right))


def aligned_readings(left: FoldLayout, right: FoldLayout) -> list[tuple[str, str]]:
    """Resolve soft separators in shared spans, leaving text edits in place."""
    if left > right:
        return [(b, a) for a, b in aligned_readings(right, left)]
    a, a_gaps = left
    b, b_gaps = right
    a_choices = list(a_gaps)
    b_choices = list(b_gaps)

    # Match the shared ends directly. SequenceMatcher's repetition heuristic
    # can miss an entire common suffix after an edit to a repetitive row.
    prefix = _common_prefix_length(a, b)
    suffix = _common_prefix_length(a[prefix:][::-1], b[prefix:][::-1])
    a_end, b_end = len(a) - suffix, len(b) - suffix
    blocks = [(0, 0, prefix)]
    blocks.extend(
        (prefix + i, prefix + j, size)
        for i, j, size in SequenceMatcher(
            None, a[prefix:a_end], b[prefix:b_end]
        ).get_matching_blocks()
    )
    blocks.append((a_end, b_end, suffix))
    for i, j, size in blocks:
        if not size:
            continue
        for offset in range(size + 1):
            ah, aso = a_gaps[i + offset]
            bh, bso = b_gaps[j + offset]
            # An edit can align one gap at the ends of two blocks. A real
            # word break takes precedence over a no-gap alignment there.
            if aso and not ah and (bh or (not bso and not a_choices[i + offset][0])):
                a_choices[i + offset] = (bh, False)
            if bso and not bh and (ah or (not aso and not b_choices[j + offset][0])):
                b_choices[j + offset] = (ah, False)

    def render(chars: str, gaps: list[tuple[bool, bool]], spaces: bool) -> str:
        return _collapse(
            "".join(
                (" " if hard or (spaces and soft) else "") + char
                for char, (hard, soft) in zip(chars, gaps)
            )
        )

    return list(
        dict.fromkeys(
            (render(a, a_choices, spaces), render(b, b_choices, spaces)) for spaces in (False, True)
        )
    )


def numeric_token(word: str) -> str | None:
    """Return a number-like token with its signs, decimal points and percent."""
    number = word.lstrip(_NUMBER_LEADING_PUNCT).rstrip(_NUMBER_TRAILING_PUNCT)
    return number if _NUMBER_PREFIX.match(number) else None


def comparison_token(word: str) -> str:
    """Identity of one whitespace token after the scan fold.

    Case and confusable letters fold, and soft separators disappear. Edge
    punctuation is ignored, while numeric signs, leading decimal points,
    and percent signs keep their meaning.
    """
    folded = match_keys(word)[0]
    return numeric_token(folded) or folded.strip(string.punctuation)
