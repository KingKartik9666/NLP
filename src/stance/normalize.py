"""Text normalization and Unicode-block script detection for Hindi/Bengali comments."""

from __future__ import annotations

import re
import unicodedata

# Devanagari letters/marks, digits..Bengali block, ZWNJ, ZWJ; excludes dandas U+0964/5.
_INDIC_WORD = r"[\w\u0900-\u0963\u0966-\u09ff\u200c\u200d]"
# A URL never contains a danda and never ends in sentence punctuation, so "(see x.co)."
# keeps ")." outside the mask. Trade-off: a URL that really ends in ")" loses it.
_URL = re.compile(
    r"(?:https?://|www\.)[^\s\u0964\u0965]*[^\s\u0964\u0965.,;:!?'\")\]}]",
    re.IGNORECASE,
)
_USER = re.compile(rf"(?<!\w)@{_INDIC_WORD}+")
_HASH = re.compile(r"(?<!\w)#(?=\w)")
_ELONGATION = re.compile(r"([^\W\d_])\1{2,}")
_SPACE = re.compile(r"\s+")
_PLACEHOLDER = re.compile(r"<(?:url|user)>")

_SCRIPT_RANGES = (
    ("devanagari", 0x0900, 0x097F),
    ("bengali", 0x0980, 0x09FF),
    ("latin", 0x0041, 0x024F),
    ("latin", 0x1E00, 0x1EFF),
)


def normalize(text: str | None) -> str:
    """Return NFC text with URLs/mentions masked, '#' dropped, letter runs of 3+ cut to 2.

    Non-string input (None, NaN, pd.NA) gives "". ZWJ/ZWNJ and virama are kept.
    """
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _URL.sub("<url>", text)
    text = _USER.sub("<user>", text)
    text = _HASH.sub("", text)
    text = _ELONGATION.sub(r"\1\1", text)
    return _SPACE.sub(" ", text).strip()


# ---------------------------------------------------------------- mojibake (pipeline step 4)
# Mojibake here = UTF-8 bytes that were decoded one byte per character as cp1252, with Latin-1
# used for the bytes cp1252 leaves undefined (0x81, 0x8D, 0x8F, 0x90, 0x9D). The data shows both:
# GWSD has Latin-1 style 'â\x80\x99' for a right quote; the AISoMe test files have cp1252 'Ÿ'
# next to raw C1 '\x8f'. So plain text.encode('cp1252') is not enough: map each character back
# to the byte it was read from, then decode one UTF-8 sequence at a time.
_CP1252_SPECIAL = {}
for _b in range(0x80, 0xA0):
    try:
        _CP1252_SPECIAL[bytes([_b]).decode("cp1252")] = _b
    except UnicodeDecodeError:  # undefined in cp1252; those bytes surface as C1 controls
        pass
del _b
_CONT_CHARS = "".join(_CP1252_SPECIAL) + "\u0080-¿"  # characters read from bytes 0x80-0xBF
_LEAD_CHARS = "Â-ô"  # characters read from UTF-8 lead bytes 0xC2-0xF4
_SUSPICIOUS = re.compile(f"[{_LEAD_CHARS}][{_CONT_CHARS}]|[\u0080-\u009f]")
# Residue = what repair could not decode: a lead character, at least one continuation character,
# then one or two more continuation characters or ASCII quotes (the AISoMe files flattened the
# smart-quote bytes 0x91-0x94 to ' and "). Requiring >= 2 characters after the lead keeps genuine
# text such as "café’s" (one lead-like letter + one punctuation mark) untouched.
_RESIDUE = re.compile(
    f"[{_LEAD_CHARS}][{_CONT_CHARS}](?:[{_CONT_CHARS}'\"]){{1,2}}"
    "|[\u0080-\u009f]"
    "|Â(?=\\s)"  # 'Â' + NBSP (C2 A0) whose A0 was flattened to an ASCII space
)
# OOXML escapes a character as _xHHHH_ in xlsx strings. The AISoMe files contain _x000D_ (carriage
# return) whose zeros were turned into Devanagari/Bengali digits by translation, e.g. '_x०००D_'.
_OOXML_ESCAPE = re.compile("_x([0-9A-Fa-f०-९০-৯]{4})_")
_NATIVE_DIGITS = str.maketrans("०१२३४५६७८९"
                               "০১২৩৪৫৬৭৮৯",
                               "01234567890123456789")
_MAX_REPAIR_ROUNDS = 3


def _byte_of(ch: str) -> int | None:
    """The single byte a cp1252/Latin-1 decoder would have turned into `ch`, else None."""
    cp = ord(ch)
    if cp <= 0xFF:
        return cp
    return _CP1252_SPECIAL.get(ch)


def _sequence_length(lead: int) -> int:
    return 2 if lead < 0xE0 else 3 if lead < 0xF0 else 4


def _repair_once(text: str) -> str:
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        lead = _byte_of(text[i])
        if lead is not None and 0xC2 <= lead <= 0xF4:
            size = _sequence_length(lead)
            tail = [_byte_of(ch) for ch in text[i + 1:i + size]]
            if len(tail) == size - 1 and all(b is not None and 0x80 <= b <= 0xBF for b in tail):
                try:
                    decoded = bytes([lead, *tail]).decode("utf-8")  # strict: rejects overlongs
                except UnicodeDecodeError:
                    decoded = ""
                # A real repair yields an assigned character (category Cn = unassigned in this
                # Python's Unicode database; emoji newer than it would be left for the strip).
                if decoded and unicodedata.category(decoded) != "Cn":
                    out.append(decoded)
                    i += size
                    continue
        out.append(text[i])
        i += 1
    return "".join(out)


def repair_mojibake(text: str | None) -> str:
    """Undo cp1252/Latin-1-misdecoded UTF-8, one byte sequence at a time; stdlib only.

    Only a run that starts with a lead-byte character (U+00C2-U+00F4) followed by the right
    number of continuation-byte characters AND decodes as strict UTF-8 is replaced, so a genuine
    "café’s" next to a damaged emoji keeps its apostrophe while the emoji is fixed. Text with no
    suspicious lead+continuation pair or C1 control is returned as is (Devanagari/Bengali letters
    never map to a byte, so Indic text is never touched). Repeats until nothing changes (at most
    3 rounds, which also undoes double encoding), so the result is a fixed point: idempotent.
    Fragments that do not decode (truncated or ambiguous sequences) are left for
    `strip_mojibake_residue`. Non-string input gives "".
    """
    if not isinstance(text, str):
        return ""
    for _ in range(_MAX_REPAIR_ROUNDS):
        if not _SUSPICIOUS.search(text):
            break
        repaired = _repair_once(text)
        if repaired == text:
            break
        text = repaired
    return text


def has_mojibake(text: str) -> bool:
    """True if `text` holds a lead+continuation character pair or a C1 control (a suspect, not proof)."""
    return isinstance(text, str) and bool(_SUSPICIOUS.search(text))


def strip_mojibake_residue(text: str) -> str:
    """Delete mojibake fragments that `repair_mojibake` could not decode, and C1 controls.

    Run after the repair. A fragment is a lead-byte character, a continuation-byte character
    and one or two more continuation characters or ASCII quotes (e.g. "ðŸ'\\x8f", which could be
    either of two emoji, so it is removed rather than guessed). C1 controls (U+0080-U+009F) are
    never real text. Idempotent; clean text is unchanged.
    """
    if not isinstance(text, str):
        return ""
    return _RESIDUE.sub("", text)


def _ooxml_char(match: re.Match) -> str:
    ch = chr(int(match.group(1).translate(_NATIVE_DIGITS), 16))
    return " " if ch.isspace() or unicodedata.category(ch)[0] == "C" else ch


def unescape_ooxml(text: str | None) -> str:
    """Decode OOXML `_xHHHH_` escapes (hex digits may be Devanagari/Bengali); controls -> space."""
    if not isinstance(text, str):
        return ""
    return _OOXML_ESCAPE.sub(_ooxml_char, text)


def clean_text(text: str | None) -> str:
    """The one cleaning entry point for model inputs, identical for training and test text.

    unescape_ooxml -> repair_mojibake -> strip_mojibake_residue -> normalize. The repair must see
    the RAW text: normalize collapses whitespace, and NBSP (U+00A0, byte 0xA0) is both whitespace
    and a UTF-8 continuation byte, so normalizing first would break sequences such as 'Â\\xa0'.
    """
    return normalize(strip_mojibake_residue(repair_mojibake(unescape_ooxml(text))))


def _script_of(ch: str) -> str:
    """Return the script name of one letter or mark, or "other"."""
    cp = ord(ch)
    for name, lo, hi in _SCRIPT_RANGES:
        if lo <= cp <= hi:
            return name
    return "other"


def detect_script(text: str) -> str:
    """Classify text as devanagari, bengali, latin, mixed, other or empty.

    Only letters and combining marks count, so dandas, digits, emoji and joiners are
    ignored, as are the <url>/<user> placeholders from `normalize`. Romanized Hindi or
    Bengali is "latin": this names a script, never a language.
    """
    if not text or not text.strip():
        return "empty"
    text = _PLACEHOLDER.sub(" ", text)
    scripts = {_script_of(ch) for ch in text if unicodedata.category(ch)[0] in "LM"}
    known = scripts - {"other"}
    if len(known) > 1:
        return "mixed"
    if len(known) == 1:
        return known.pop()
    return "other"
