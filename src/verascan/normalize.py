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
from itertools import groupby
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
        # Latin small capitals, which have no case pair
        "\u1d00": "a",  # ᴀ
        "\u0299": "b",  # ʙ
        "\u1d04": "c",  # ᴄ
        "\u1d05": "d",  # ᴅ
        "\u1d07": "e",  # ᴇ
        "\ua730": "f",  # ꜰ
        "\u0262": "g",  # ɢ
        "\u029c": "h",  # ʜ
        "\u1d0a": "j",  # ᴊ
        "\u1d0b": "k",  # ᴋ
        "\u029f": "l",  # ʟ
        "\u1d0d": "m",  # ᴍ
        "\u0274": "n",  # ɴ
        "\u1d18": "p",  # ᴘ
        "\ua7af": "q",  # ꞯ
        "\u0280": "r",  # ʀ
        "\ua731": "s",  # ꜱ
        "\u1d1b": "t",  # ᴛ
        "\u1d1c": "u",  # ᴜ
        "\u1d20": "v",  # ᴠ
        "\u1d21": "w",  # ᴡ
        "\u028f": "y",  # ʏ
        "\u1d22": "z",  # ᴢ
        # Coptic small letters, reached from the capitals by lowercasing. Each
        # maps to the Latin letter UTS #39 gives for the capital or small form.
        "\u2c83": "b",  # ⲃ
        "\u2c85": "r",  # ⲅ
        "\u2c89": "e",  # ⲉ, the same UTS #39 class as Cyrillic є
        "\u2c8d": "z",  # ⲍ
        "\u2c8f": "h",  # ⲏ
        "\u2c93": "i",  # ⲓ
        "\u2c95": "k",  # ⲕ
        "\u2c99": "m",  # ⲙ
        "\u2c9b": "n",  # ⲛ
        "\u2c9f": "o",  # ⲟ
        "\u2ca3": "p",  # ⲣ
        "\u2ca5": "c",  # ⲥ
        "\u2ca7": "t",  # ⲧ
        "\u2ca9": "y",  # ⲩ
        "\u2cad": "x",  # ⲭ
        # Lisu, drawn with Latin capital shapes and without case
        "\ua4d0": "b",  # ꓐ
        "\ua4d1": "p",  # ꓑ
        "\ua4d2": "d",  # ꓒ
        "\ua4d3": "d",  # ꓓ
        "\ua4d4": "t",  # ꓔ
        "\ua4d6": "g",  # ꓖ
        "\ua4d7": "k",  # ꓗ
        "\ua4d9": "j",  # ꓙ
        "\ua4da": "c",  # ꓚ
        "\ua4dc": "z",  # ꓜ
        "\ua4dd": "f",  # ꓝ
        "\ua4df": "m",  # ꓟ
        "\ua4e0": "n",  # ꓠ
        "\ua4e1": "l",  # ꓡ
        "\ua4e2": "s",  # ꓢ
        "\ua4e3": "r",  # ꓣ
        "\ua4e6": "v",  # ꓦ
        "\ua4e7": "h",  # ꓧ
        "\ua4ea": "w",  # ꓪ
        "\ua4eb": "x",  # ꓫ
        "\ua4ec": "y",  # ꓬ
        "\ua4ee": "a",  # ꓮ
        "\ua4f0": "e",  # ꓰ
        "\ua4f2": "i",  # ꓲ
        "\ua4f3": "o",  # ꓳ
        "\ua4f4": "u",  # ꓴ
    }
    # Negative circled and negative squared Latin capitals have no NFKC form.
    | {chr(0x1F150 + i): letter for i, letter in enumerate(string.ascii_lowercase)}
    | {chr(0x1F170 + i): letter for i, letter in enumerate(string.ascii_lowercase)}
)
# Marks that decorate a letter without changing it: Arabic tatweel and
# harakat, and combining overlays, underlines and enclosures. They are
# dropped after NFKC so presentation forms lose them too. U+0338 stays
# because it composes canonically into ≠, ∉ and similar signs.
_DECORATION_MARKS = dict.fromkeys(
    [
        0x0640,
        *range(0x064B, 0x0653),
        0x0670,
        0x0332,
        0x0333,
        *range(0x0334, 0x0338),
        0x20D2,
        0x20D3,
        *range(0x20D8, 0x20DB),
        *range(0x20DD, 0x20E1),
        *range(0x20E2, 0x20E7),
        0x20EA,
        0x20EB,
    ]
)
# Decimal digits that NFKC leaves in place (Arabic-Indic, Devanagari, ...).
_NON_ASCII_DIGIT = re.compile(r"[^\D0-9]")
# Typographic and script-specific punctuation that NFKC leaves unchanged,
# grouped by the ASCII mark it stands in for. NFKC already folds the
# fullwidth and small forms, and the CJK angle brackets U+2329/U+232A.
_PUNCTUATION_FOLDS = {
    "'": "‘’‚‛′‵‹›ʹʻʼʽ❛❜❟׳՚",
    '"': "“”„‟«»ʺ〝〞〟❝❞❠⹂״",
    "-": "‐‑‒–—―֊־⸗−⁃˗",
    "+": "˖",
    ":": "։∶꞉˸׃",
    "*": "∗⁎٭",
    "^": "ˆ˄‸⁁",
    "?": "؟⸮",
    "~": "∼∽〜⁓",
    "\\": "∖⧵⧹⟍",
    ",": "،՝、⹁٬",
    ";": "؛⁏",
    ".": "。۔।٫",
    "/": "⁄∕⧸⟋",
    "%": "٪",
    "|": "∣│",
    "(": "❨❪⟮⸨⦅",
    ")": "❩❫⟯⸩⦆",
    "[": "【〔〖〘〚⟦⁅❲⟬⦗",
    "]": "】〕〗〙〛⟧⁆❳⟭⦘",
    "{": "❴⦃",
    "}": "❵⦄",
    "<": "〈《⟨⟪❬❮❰˂",
    ">": "〉》⟩⟫❭❯❱˃",
}
# Spacing accents used as ASCII marks. NFKC would turn each into a space
# and a combining mark, which splits the word, so they are mapped first.
_BEFORE_NFKC = {"\u00b4": "'", "\u02dc": "~"}
_BEFORE_CASE = str.maketrans(
    {"Ν": "N"}
    | {variant: mark for mark, variants in _PUNCTUATION_FOLDS.items() for variant in variants}
)
_IDENTIFIER_SEPARATOR = re.compile(r"(?<=[^\W_])_(?=[^\W_])")
_SOFT_IDENTIFIER_SEPARATOR = re.compile(r"(?<=[^\W_])(\u200b*)_(?=\u200b*[^\W_])")
_SURROGATE = re.compile(r"[\ud800-\udfff]")

# ASCII whitespace stays a real word boundary. Every other space can also
# sit inside a word (no-break, thin, figure, ideographic).
_HARD_SPACE = frozenset(" \t\n\r\v\f")
_SOFT_MARKS = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u2800\u3164\uffa0")

_NUMBER_PREFIX = re.compile(r"[+\-−]?\.?\d")
_NUMBER_LEADING_PUNCT = string.punctuation.translate(str.maketrans("", "", "-+."))
_NUMBER_TRAILING_PUNCT = string.punctuation.translate(str.maketrans("", "", "%-+."))
_NUMBER_WRAPPERS = {"Ps", "Pe", "Pi", "Pf"}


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


def _fold_dotted_i(text: str) -> str:
    """Fold capital dotted I even when a soft gap interrupts its accents."""
    if "İ" not in text and "\u0307" not in text:
        return text
    chars: list[str] = []
    capital_i = False
    for char in unicodedata.normalize("NFD", text):
        if capital_i and char == "\u0307":
            while chars[-1] == "\u200b":
                chars.pop()
            capital_i = False
            continue
        # Another mark of the same combining class blocks composition with I.
        if char != "\u200b" and unicodedata.combining(char) in {0, 230}:
            capital_i = char == "I"
        chars.append(char)
    return unicodedata.normalize("NFC", "".join(chars))


def _fold(text: str) -> str:
    """Lowercase, compatibility-normalize, and map confusable letters.

    NFKC turns a no-break space into a normal space, which then splits a
    word. Exotic spaces are marked as format characters first, so each one
    can still be deleted or read as a space. A line or paragraph separator
    stays a real break. Normalize composed and decomposed Turkish capital I
    before case conversion and preserve the shape of Greek capital nu.
    Decoration marks are dropped and every decimal digit reads as ASCII.
    A spacing acute or small tilde reads as its ASCII mark before NFKC.
    """
    chars: list[str] = []
    for char in text:
        if char in _BEFORE_NFKC:
            chars.append(_BEFORE_NFKC[char])
        elif char in "\u03f2\u03f9":
            # NFKC would turn the lunate form into an ordinary sigma.
            chars.append("c")
        elif unicodedata.category(char) in {"Zl", "Zp"}:
            chars.append(" ")
        elif _is_soft(char):
            chars.append("\u200b")
        else:
            chars.append(char)
    folded = unicodedata.normalize("NFKC", "".join(chars))
    if not folded.isascii():
        folded = _NON_ASCII_DIGIT.sub(
            lambda digit: str(unicodedata.decimal(digit[0])), folded.translate(_DECORATION_MARKS)
        )
    folded = _fold_dotted_i(folded)
    # Map the base letter even when a canonical accent has composed with it.
    decomposed = unicodedata.normalize("NFD", folded.translate(_BEFORE_CASE).lower())
    return unicodedata.normalize("NFC", decomposed.translate(_CONFUSABLES).casefold())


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


def fold_layout(text: str, *, space_identifiers: bool = False) -> FoldLayout:
    """Decomposed characters and the gap before each character, plus the tail.

    A gap is ``(has hard space, has soft character)``. Combining marks
    within a word are ordered as if the intervening soft gaps were deleted.
    """
    skeleton: list[str] = []
    gaps: list[tuple[bool, bool]] = []
    hard = False
    soft = False
    folded = _fold(text)
    if space_identifiers:
        folded = _SOFT_IDENTIFIER_SEPARATOR.sub(r"\1 ", folded)
    decomposed = unicodedata.normalize("NFD", folded)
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


class _AlignedGaps(NamedTuple):
    gaps: list[tuple[bool, bool]]
    shared: set[int]


def _aligned_gaps(left: FoldLayout, right: FoldLayout) -> tuple[_AlignedGaps, _AlignedGaps]:
    if left > right:
        b_choices, a_choices = _aligned_gaps(right, left)
        return a_choices, b_choices
    a, a_gaps = left
    b, b_gaps = right
    a_choices = list(a_gaps)
    b_choices = list(b_gaps)
    a_shared: set[int] = set()
    b_shared: set[int] = set()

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
            if aso and bso and not (ah or bh):
                a_shared.add(i + offset)
                b_shared.add(j + offset)
            # Only elide a separator based on matching characters on both
            # sides of it. At an edit boundary the neighboring words may
            # differ, so keep the optional break available there.
            inside = 0 < offset < size
            if aso and not ah and (bh or (inside and not bso and not a_choices[i + offset][0])):
                a_choices[i + offset] = (bh, False)
            if bso and not bh and (ah or (inside and not aso and not b_choices[j + offset][0])):
                b_choices[j + offset] = (ah, False)
    return _AlignedGaps(a_choices, a_shared), _AlignedGaps(b_choices, b_shared)


def aligned_readings(left: FoldLayout, right: FoldLayout) -> list[tuple[str, str]]:
    """Resolve soft separators in shared spans, leaving text edits in place."""
    a_choices, b_choices = _aligned_gaps(left, right)

    def render(chars: str, aligned: _AlignedGaps, spaces: bool, shared: bool) -> str:
        return _collapse(
            "".join(
                (" " if hard or (soft and (spaces or (shared and i in aligned.shared))) else "")
                + char
                for i, (char, (hard, soft)) in enumerate(zip(chars, aligned.gaps))
            )
        )

    # Paired soft gaps can delimit shared words even when an unpaired gap
    # inside a changed word needs to disappear.
    readings = [(False, False), (True, False)]
    if a_choices.shared:
        readings.append((False, True))
    return list(
        dict.fromkeys(
            (
                render(left.skeleton, a_choices, spaces, shared),
                render(right.skeleton, b_choices, spaces, shared),
            )
            for spaces, shared in readings
        )
    )


def _source_layout(text: str) -> tuple[FoldLayout, list[tuple[int, int, int]]]:
    """Fold word fragments while retaining their offsets in the original text."""
    chars: list[str] = []
    gaps: list[tuple[bool, bool]] = []
    fragments: list[tuple[int, int, int]] = []
    start = 0
    hard = soft = False
    for separator, group in groupby(text, lambda char: char.isspace() or _is_soft(char)):
        piece = "".join(group)
        end = start + len(piece)
        if separator:
            hard = any(char in "\u2028\u2029" or not _is_soft(char) for char in piece)
            soft = not hard
        else:
            skeleton = fold_layout(piece).skeleton
            if skeleton:
                fragments.append((len(gaps), start, end))
                chars.append(skeleton)
                gaps.append((hard, soft))
                gaps.extend([(False, False)] * (len(skeleton) - 1))
                hard = soft = False
        start = end
    gaps.append((hard, soft))
    return FoldLayout("".join(chars), tuple(gaps)), fragments


def aligned_word_spans(
    left: str, right: str, *, has_edits: bool
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]] | None:
    """Resolve optional separators for the diff and return original text spans."""
    if not any(_is_soft(char) for text in (left, right) if not text.isascii() for char in text):
        return None
    left_layout, left_fragments = _source_layout(left)
    right_layout, right_fragments = _source_layout(right)
    left_gaps, right_gaps = _aligned_gaps(left_layout, right_layout)

    def spans(
        text: str, fragments: list[tuple[int, int, int]], aligned: _AlignedGaps
    ) -> list[tuple[int, int]]:
        words: list[tuple[int, int]] = []
        for gap, start, end in fragments:
            hard, soft = aligned.gaps[gap]
            if words and not hard:
                previous_start, previous_end = words[-1]
                optional_boundary = has_edits and soft and (
                    gap in aligned.shared or any(char.isspace() for char in text[previous_end:start])
                )
                if not optional_boundary:
                    words[-1] = (previous_start, end)
                    continue
            words.append((start, end))
        return words

    return spans(left, left_fragments, left_gaps), spans(right, right_fragments, right_gaps)


def numeric_token(word: str) -> str | None:
    """Return a number-like token with its signs, decimal points and percent."""
    # A period beyond a closing quote or bracket is outside the number.
    word = word.rstrip(_NUMBER_TRAILING_PUNCT)
    before_period = word.rstrip(".")
    if before_period and len(before_period) < len(word) and (
        before_period[-1] in "\"')]}" or unicodedata.category(before_period[-1]) in {"Pe", "Pf"}
    ):
        word = before_period.rstrip(_NUMBER_TRAILING_PUNCT)
    if word.isascii():
        number = word.lstrip(_NUMBER_LEADING_PUNCT)
    else:
        start, end = 0, len(word)
        while start < end and (
            word[start] in _NUMBER_LEADING_PUNCT
            or word[start] in "¡¿"
            or unicodedata.category(word[start]) in _NUMBER_WRAPPERS
        ):
            start += 1
        while end > start and (
            word[end - 1] in _NUMBER_TRAILING_PUNCT
            or unicodedata.category(word[end - 1]) in _NUMBER_WRAPPERS
        ):
            end -= 1
        number = word[start:end]
    return number if _NUMBER_PREFIX.match(number) else None


def comparison_token(word: str) -> str:
    """Identity of one whitespace token after the scan fold.

    Case and confusable letters fold, and soft separators disappear. Edge
    punctuation is ignored, while numeric signs, leading decimal points,
    and percent signs keep their meaning.
    """
    folded = match_keys(word)[0]
    return numeric_token(folded) or folded.strip(string.punctuation)
