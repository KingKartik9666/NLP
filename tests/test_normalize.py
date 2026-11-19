"""Tests for text normalization and script detection. All inputs are SYNTHETIC."""

import pytest

from stance.normalize import detect_script, normalize


@pytest.mark.parametrize("raw", [None, float("nan"), "", "   ", "\t\n "])
def test_normalize_missing_or_blank_is_empty(raw):
    assert normalize(raw) == ""


def test_normalize_collapses_whitespace():
    assert normalize("  hi   there ") == "hi there"


def test_normalize_replaces_url():
    assert normalize("see https://x.co/a ok") == "see <url> ok"


def test_normalize_replaces_www_url():
    assert normalize("go www.example.org/page now") == "go <url> now"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("(see https://x.co).", "(see <url>)."),
        ("go to https://x.co/a, then", "go to <url>, then"),
        ("really? www.x.co!", "really? <url>!"),
        ("देखो https://x.co।", "देखो <url>।"),
        ("देखो https://x.co॥", "देखो <url>॥"),
        ("देखो https://x.co।ठीक", "देखो <url>।ठीक"),
    ],
)
def test_normalize_url_keeps_trailing_punctuation(raw, expected):
    assert normalize(raw) == expected


def test_normalize_url_keeps_internal_punctuation():
    assert normalize("see https://x.co/a.b?q=1,2 ok") == "see <url> ok"


def test_normalize_replaces_user_mention():
    assert normalize("thanks @user123 for this") == "thanks <user> for this"


def test_normalize_user_mention_keeps_trailing_danda():
    assert normalize("@राम।") == "<user>।"


def test_normalize_strips_hashtag_symbol():
    assert normalize("#ClimateChange is real") == "ClimateChange is real"


def test_normalize_strips_hashtag_symbol_devanagari():
    assert normalize("#जलवायु") == "जलवायु"


def test_normalize_squashes_elongation():
    assert normalize("sooooo bad") == "soo bad"


def test_normalize_keeps_double_letters():
    assert normalize("good see") == "good see"


@pytest.mark.parametrize("raw", ["10000", "!!!", "2000 trees"])
def test_normalize_does_not_squash_non_letters(raw):
    assert normalize(raw) == raw


def test_normalize_applies_nfc():
    assert normalize("e\u0301") == "\u00e9"  # e + combining acute -> precomposed


@pytest.mark.parametrize(
    "raw",
    [
        "র\u200cস",  # Bengali with ZWNJ
        "क्ष",  # Devanagari conjunct (virama)
        "ক্ষ",  # Bengali conjunct (virama)
        "क्\u200dष",  # Devanagari with ZWJ
    ],
)
def test_normalize_preserves_joiners_and_conjuncts(raw):
    assert normalize(raw) == raw


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("नमस्ते", "devanagari"),
        ("নমস্কার", "bengali"),
        ("namaste", "latin"),
        ("नमस्ते hello", "mixed"),
        ("   ", "empty"),
        ("", "empty"),
        ("ami tomake bhalobashi", "latin"),  # romanized Bengali is a script, not a language
        ("aap kaise ho", "latin"),  # romanized Hindi
        ("আমি ভালো।", "bengali"),  # Bengali uses the Devanagari danda U+0964
        ("123 \U0001f642", "other"),
        ("مرحبا", "other"),  # Arabic letters
    ],
)
def test_detect_script(text, expected):
    assert detect_script(text) == expected


def test_detect_script_ignores_placeholders_after_normalize():
    assert detect_script(normalize("नमस्ते https://x.co/a @someone")) == "devanagari"


# ---------------------------------------------------------------- mojibake (step 4)
# All inputs are SYNTHETIC: `_misdecode` builds mojibake by reading UTF-8 bytes as cp1252,
# falling back to Latin-1 for the bytes cp1252 leaves undefined (that is what the data shows:
# AISoMe test files have cp1252 'Ÿ' next to raw C1 '\x8f'; GWSD has Latin-1 style 'â\x80\x99').
from stance.normalize import clean_text, repair_mojibake, strip_mojibake_residue  # noqa: E402


def _misdecode(text: str, latin1_only: bool = False) -> str:
    out = []
    for b in text.encode("utf-8"):
        raw = bytes([b])
        if latin1_only:
            out.append(raw.decode("latin-1"))
            continue
        try:
            out.append(raw.decode("cp1252"))
        except UnicodeDecodeError:
            out.append(raw.decode("latin-1"))
    return "".join(out)


def test_misdecode_helper_matches_data_shapes():
    assert _misdecode("’") == "â€™"
    assert _misdecode("’", latin1_only=True) == "â\x80\x99"
    assert _misdecode("\U0001f44f") == "ðŸ‘\x8f"  # 0x8F is undefined in cp1252


@pytest.mark.parametrize(
    "clean",
    [
        "It’s warming",  # cp1252 punctuation mojibake 'â€™'
        "“quoted” – dash — more…",
        "hot \U0001f525 day",  # emoji: 'ðŸ”¥'
        "clap \U0001f44f\U0001f44f",  # emoji whose last byte is undefined in cp1252
        "थम्स अप \U0001f44d\U0001f3fb",  # Devanagari + emoji with skin-tone modifier
        "গরম \U0001f622",  # Bengali + emoji
        "up ⬆️ arrow",  # 3-byte symbol + variation selector
        "El Niño year",  # 2-byte Latin-1 letter: 'Ã±'
        "33° hot",  # degree sign: 'Â°'
        "a b",  # NBSP: 'Â\xa0' (must be repaired before normalize eats the \xa0)
    ],
)
def test_repair_mojibake_fixes_cp1252_misdecoded_utf8(clean):
    assert repair_mojibake(_misdecode(clean)) == clean


def test_repair_mojibake_fixes_latin1_style_c1_controls():
    assert repair_mojibake(_misdecode("don’t", latin1_only=True)) == "don’t"


def test_repair_mojibake_repairs_per_sequence_next_to_genuine_punctuation():
    # A genuine curly apostrophe (not cp1252-encodable as part of a valid sequence) must not
    # stop the repair of the mojibake elsewhere in the same string.
    damaged = "don’t " + _misdecode("\U0001f602") + " and — " + _misdecode("“ok”")
    assert repair_mojibake(damaged) == "don’t \U0001f602 and — “ok”"


def test_repair_mojibake_double_encoded_reaches_fixed_point():
    assert repair_mojibake(_misdecode(_misdecode("café"))) == "café"


@pytest.mark.parametrize(
    "clean",
    [
        "",
        "plain ASCII, with 'quotes' and \"double\" ones.",
        "naïve café résumé El Niño",
        "café's and café’s",
        "“quoted” – dash — it’s 25°C ± 1",
        "Δθ ειό ν",  # Greek, as in the test files
        "जलवायु परिवर्तन क्‍ष ।",
        "জলবায়ু র‌স ক্ষ ৩৩",
        "emoji already fine \U0001f525\U0001f44d\U0001f3fb",
    ],
)
def test_repair_mojibake_leaves_clean_text_unchanged(clean):
    assert repair_mojibake(clean) == clean


@pytest.mark.parametrize(
    "text",
    [
        _misdecode("It’s \U0001f525"),
        _misdecode(_misdecode("café")),
        "ðŸ'\x8f",  # ambiguous: ASCII quote replaced byte 0x91 or 0x92; not decodable
        "end ðŸ¦",  # truncated emoji: last byte lost
        "naïve",
    ],
)
def test_repair_mojibake_is_idempotent(text):
    once = repair_mojibake(text)
    assert repair_mojibake(once) == once


def test_repair_mojibake_leaves_undecodable_fragments_alone():
    # Never guess: 'ðŸ'\x8f' could be F0 9F 91 8F or F0 9F 92 8F (two different emoji).
    assert repair_mojibake("video ðŸ'\x8f") == "video ðŸ'\x8f"
    assert repair_mojibake("end ðŸ¦") == "end ðŸ¦"


@pytest.mark.parametrize("raw", [None, float("nan")])
def test_repair_mojibake_non_string_is_empty(raw):
    assert repair_mojibake(raw) == ""


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("video ðŸ'\x8fðŸ'\x8fðŸ'\x8f", "video "),  # ambiguous emoji, ASCII quote inside
        ("end ðŸ¦", "end "),  # truncated emoji
        ("text â€\"â€\" more", "text  more"),  # ambiguous quote/dash (0x93/0x94/0x9C/0x9D)
        ("ok ðŸ˜\"ðŸ'\x8d", "ok "),
        ("stray \x8d control", "stray  control"),  # C1 controls are never real text
    ],
)
def test_strip_mojibake_residue_removes_fragments(raw, expected):
    assert strip_mojibake_residue(raw) == expected


@pytest.mark.parametrize(
    "clean",
    [
        "",
        "café’s Pokémon’s Zürich’s",  # lead-like letter + ONE punctuation char
        "naïve “quoted” – 25°C",
        "जलवायु । জলবায়ু র‌স",
        "\U0001f525\U0001f44d\U0001f3fb",
    ],
)
def test_strip_mojibake_residue_leaves_clean_text_unchanged(clean):
    assert strip_mojibake_residue(clean) == clean


def test_strip_mojibake_residue_is_idempotent():
    once = strip_mojibake_residue("a ðŸ'\x8f b â€\" c \x8d")
    assert strip_mojibake_residue(once) == once


def test_clean_text_repairs_before_normalizing():
    # 'Â\xa0' would be split by normalize's whitespace collapse; repair must come first.
    assert clean_text("hello" + _misdecode(" ") + "world " + _misdecode("\U0001f525")) == "hello world \U0001f525"
    assert clean_text("video ðŸ'\x8f  #Climate") == "video Climate"


@pytest.mark.parametrize("raw", [None, "", "   ", "ðŸ'\x8f"])
def test_clean_text_can_be_empty(raw):
    assert clean_text(raw) == ""


def test_repair_mojibake_rejects_sequences_that_decode_to_unassigned_code_points():
    # Seen in the AISoMe Bengali file: 'ï¸\x9c' is valid UTF-8 (EF B8 9C) but decodes to U+FE1C,
    # an unassigned code point, so it is not a real repair; the residue strip removes it instead.
    assert repair_mojibake("up â¬†ï¸\x9c") == "up ⬆ï¸\x9c"
    assert clean_text("up â¬†ï¸\x9c") == "up ⬆"


def test_strip_mojibake_residue_removes_lone_a_circumflex_before_space():
    # 'Â' + flattened NBSP: C2 A0 whose A0 became an ASCII space (seen once in the Bengali file).
    assert strip_mojibake_residue("!!! Â «ok") == "!!!  «ok"
    assert strip_mojibake_residue("Âme Â") == "Âme Â"  # not before whitespace: left alone


from stance.normalize import unescape_ooxml  # noqa: E402


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("a_x000D_b", "a b"),  # OOXML escape of a carriage return -> space
        ("a_x000d_b", "a b"),
        ("a _x०००D_ b", "a   b"),  # same escape with Devanagari zeros (translation artifact)
        ("a _x০০০A_ b", "a   b"),  # Bengali zeros, line feed
        ("a_x0041_b", "aAb"),  # a printable escaped character is decoded
        ("snake_x_case and _x12_ stay", "snake_x_case and _x12_ stay"),
    ],
)
def test_unescape_ooxml(raw, expected):
    assert unescape_ooxml(raw) == expected


def test_clean_text_unescapes_ooxml_before_normalizing():
    assert clean_text("है।‌_x०००D_ ‌_x०००D_ हम") == \
        "है।‌ ‌ हम"
