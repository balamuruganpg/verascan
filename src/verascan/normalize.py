"""Shared text folding for exact, fuzzy, and n-gram comparison.

A zero-width character, an unusual space, or a confusable letter should not
hide a copy from the default scan. Format characters and exotic spaces are
read two ways — removed, and treated as spaces — and a pair still matches
when one character does both jobs. Callers match a pair when any reading
agrees.
"""

from __future__ import annotations

import string
import unicodedata
from typing import NamedTuple

# Lowercase letters that spoof Latin, applied after ``str.lower``.
# Cyrillic, Greek, and Latin lookalikes sit in one table so a letter next
# to a mapped Cyrillic character is not a clean scan.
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
        "\u03bd": "v",  # ν
        "\u03bf": "o",  # ο
        "\u03c1": "p",  # ρ
        # Latin lookalikes
        "\u0131": "i",  # ı
        "\u0237": "j",  # ȷ
        "\u0251": "a",  # ɑ
        "\u0261": "g",  # ɡ
        "\u026a": "i",  # ɪ
    }
)

# ASCII whitespace stays a real word boundary. Every other space can also
# sit inside a word (no-break, thin, figure, ideographic).
_HARD_SPACE = frozenset(" \t\n\r\v\f")


class FoldParts(NamedTuple):
    """Readings used by exact, fuzzy, and n-gram."""

    deleted: str
    spaced: str
    skeleton: str
    has_soft: bool


def _is_soft(char: str) -> bool:
    """True for a character that may be deleted or read as a space."""
    if unicodedata.category(char) == "Cf":
        return True
    return char.isspace() and char not in _HARD_SPACE


def _fold(text: str) -> str:
    """Casefold, compatibility-normalize, and map confusable letters.

    NFKC turns a no-break space into a normal space, which then splits a
    word. Exotic spaces are marked as format characters first, so each one
    can still be deleted or read as a space. A line or paragraph separator
    stays a real break. Turkish capital I is mapped before ``lower`` so it
    does not pick up a combining dot.
    """
    chars: list[str] = []
    for char in text:
        if char == "\u0130":
            chars.append("I")
        elif unicodedata.category(char) in {"Zl", "Zp"}:
            chars.append(" ")
        elif char.isspace() and char not in _HARD_SPACE:
            chars.append("\u200b")
        else:
            chars.append(char)
    folded = unicodedata.normalize("NFKC", "".join(chars))
    return folded.lower().translate(_CONFUSABLES)


def _collapse(text: str) -> str:
    return " ".join(text.split())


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
        "".join(skeleton),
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


def _decompose(folded: str) -> tuple[str, list[tuple[bool, bool]]]:
    """Word-character skeleton and the gap before each character, plus the tail.

    A gap is ``(has hard space, has soft character)``.
    """
    skeleton: list[str] = []
    gaps: list[tuple[bool, bool]] = []
    hard = False
    soft = False
    for char in folded:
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
    return "".join(skeleton), gaps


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
    folded_left = _fold(left)
    folded_right = _fold(right)
    skeleton, left_gaps = _decompose(folded_left)
    other, right_gaps = _decompose(folded_right)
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
                token = "".join(current).strip(string.punctuation)
                if token:
                    words.append(token)
                current = []
        current.append(char)
    token = "".join(current).strip(string.punctuation)
    if token:
        words.append(token)
    return words


def format_compatible(left: str, right: str) -> bool:
    """True when *left* and *right* are the same text after the fold."""
    return resolved_words(left, right) is not None


def comparison_token(word: str) -> str:
    """Identity of one whitespace token after the scan fold.

    Format characters and exotic spaces disappear. ASCII punctuation at the
    edges disappears, matching the n-gram token. Case and confusable letters
    fold. Two tokens with the same key are not a visible change.
    """
    chars = [char for char in _fold(word) if not _is_soft(char) and not char.isspace()]
    return "".join(chars).strip(string.punctuation)
