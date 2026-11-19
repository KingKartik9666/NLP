"""Tests for stance.translate. Pure helpers use SYNTHETIC inputs (never reported as results);
the one real-model smoke test is marked slow and skipped by default (run: pytest -m slow)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from stance import translate as tr
from stance.normalize import detect_script

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "translate.yaml"


# ---------------------------------------------------------------- config and language codes


def test_project_config_loads_with_pinned_revisions():
    cfg = tr.load_translate_config(CONFIG)
    assert set(cfg.models) == {"en-indic", "indic-en"}
    assert all(len(m.revision) == 40 for m in cfg.models.values())
    assert cfg.max_src_tokens <= 256 and cfg.max_length <= 256


@pytest.mark.parametrize("patch", [
    {"num_beams": 0},
    {"dtype": "int8"},
    {"max_src_tokens": 300},
    {"split_policy": {"en-indic": "always", "indic-en": "sentences"}},
])
def test_bad_config_values_raise(tmp_path, patch):
    import yaml

    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw.update(patch)
    path = tmp_path / "t.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        tr.load_translate_config(path)


def test_unpinned_revision_raises(tmp_path):
    import yaml

    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["models"]["en-indic"]["revision"] = "main"
    path = tmp_path / "t.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="pinned"):
        tr.load_translate_config(path)


def test_language_codes_and_directions():
    assert tr.flores_code("hi") == "hin_Deva" and tr.flores_code("ben_Beng") == "ben_Beng"
    assert tr.direction_of("en", "bn") == "en-indic"
    assert tr.direction_of("hin_Deva", "eng_Latn") == "indic-en"
    with pytest.raises(ValueError):
        tr.direction_of("hi", "bn")
    with pytest.raises(ValueError):
        tr.flores_code("fr")


# ---------------------------------------------------------------- segmentation


def word_counter(texts):
    """SYNTHETIC token counter: one token per whitespace word."""
    return [len(t.split()) for t in texts]


def test_merge_contentless_attaches_punctuation_to_neighbour():
    assert tr.merge_contentless(["Yes!", "!", "No."]) == ["Yes! !", "No."]
    assert tr.merge_contentless(["!!", "Yes."]) == ["!! Yes."]
    assert tr.merge_contentless(["?!"]) == ["?!"]
    assert tr.merge_contentless([]) == []


def test_split_sentences_hindi_danda_and_question_mark():
    text = "जलवायु परिवर्तन गंभीर है। क्या यह झूठ है? हाँ!! 3.5 प्रतिशत"
    parts = tr.split_sentences(text, "hin_Deva")
    assert parts == ["जलवायु परिवर्तन गंभीर है।", "क्या यह झूठ है?", "हाँ! !", "3.5 प्रतिशत"]
    assert tr.split_sentences("   ", "hin_Deva") == []


def test_split_words_to_budget_respects_budget_and_keeps_text():
    text = "a b c d e f g"
    windows = tr.split_words_to_budget(text, word_counter, budget=3)
    assert windows == ["a b c", "d e f", "g"]
    assert " ".join(windows) == text


def test_plan_segments_policies():
    long_text = "one two three. four five six seven eight nine."
    assert tr.plan_segments("  ", "eng_Latn", "sentences", word_counter, 5) == []
    assert tr.plan_segments("one two.", "eng_Latn", "over_budget", word_counter, 5) == ["one two."]
    assert tr.plan_segments("one two. three four.", "eng_Latn", "sentences", word_counter, 5) == [
        "one two.", "three four."]
    # over budget -> sentences; the 6-word sentence is further cut into word windows of <= 5
    assert tr.plan_segments(long_text, "eng_Latn", "over_budget", word_counter, 5) == [
        "one two three.", "four five six seven eight", "nine."]
    with pytest.raises(ValueError):
        tr.plan_segments("x", "eng_Latn", "never", word_counter, 5)


def test_join_segments_and_cleanup():
    assert tr.join_segments(["A.", " ", "B. "]) == "A. B."
    assert tr.clean_up_tokenization("it 's here , is n't it ?") == "it's here, isn't it?"


# ---------------------------------------------------------------- cache


def test_cache_key_depends_on_every_setting():
    base = {"num_beams": 4, "revision": "x"}
    k = tr.cache_key("t", "eng_Latn", "hin_Deva", base)
    assert k == tr.cache_key("t", "eng_Latn", "hin_Deva", dict(reversed(list(base.items()))))
    assert k != tr.cache_key("t", "eng_Latn", "hin_Deva", {**base, "num_beams": 1})
    assert k != tr.cache_key("t", "eng_Latn", "ben_Beng", base)
    assert k != tr.cache_key("t ", "eng_Latn", "hin_Deva", base)


def test_cache_roundtrip_later_lines_win_and_torn_line_ignored(tmp_path):
    path = tmp_path / "c.jsonl"
    cache = tr.TranslationCache(path)
    cache.put_many([("k1", "src", "eng_Latn", "hin_Deva", tr.TranslationResult("one", 1, 5))])
    cache.put_many([("k1", "src", "eng_Latn", "hin_Deva", tr.TranslationResult("two", 1, 5))])
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"schema": 1, "key": "k2", "res')  # interrupted write
    again = tr.TranslationCache(path)
    assert len(again) == 1 and again.get("k1").text == "two" and again.get("k2") is None


# ---------------------------------------------------------------- tokenizer (SYNTHETIC vocab)


class FakeSpm:
    def EncodeAsPieces(self, text):  # noqa: N802 (sentencepiece API name)
        return [tr.SPM_SPACE + w for w in text.split()]


SPECIAL = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
SRC_VOCAB = {**SPECIAL, "eng_Latn": 4, "hin_Deva": 5, "▁hello": 6, "▁world": 7}
TGT_VOCAB = {**SPECIAL, "▁hello": 10, "▁world": 11, "▁.": 12}


def fake_tokenizer(max_positions=256):
    return tr.IT2Tokenizer(SRC_VOCAB, TGT_VOCAB, FakeSpm(), max_positions)


def test_tokenizer_encode_tags_unk_and_eos():
    tok = fake_tokenizer()
    assert tok.encode("eng_Latn hin_Deva hello there world") == [4, 5, 6, 3, 7, 2]


def test_tokenizer_truncation_keeps_eos_and_left_pads():
    tok = fake_tokenizer(max_positions=4)
    ids, truncated = tok.batch(["eng_Latn hin_Deva hello world hello", "eng_Latn hin_Deva hello"])
    assert ids == [[4, 5, 6, 2], [4, 5, 6, 2]] and truncated == [True, False]
    padded, mask = tok.pad_left([[4, 5, 6, 2], [4, 2]])
    assert padded == [[4, 5, 6, 2], [1, 1, 4, 2]] and mask == [[1, 1, 1, 1], [0, 0, 1, 1]]


def test_tokenizer_decode_skips_specials_and_cleans_up():
    tok = fake_tokenizer()
    assert tok.decode([2, 10, 11, 12, 2, 1, 1]) == "hello world."


def test_tokenizer_rejects_missing_language_tag():
    with pytest.raises(ValueError, match="ben_Beng"):
        fake_tokenizer().check_tags(["eng_Latn", "ben_Beng"])


# ---------------------------------------------------------------- IndicProcessor loading


def test_indic_processor_loads_and_round_trips_placeholders():
    proc = tr.load_indic_processor_class()(inference=True)
    pre = proc.preprocess_batch(["see https://example.com now"], src_lang="eng_Latn", tgt_lang="hin_Deva")
    assert pre[0].startswith("eng_Latn hin_Deva ") and "example.com" not in pre[0]
    post = proc.postprocess_batch([pre[0].split(" ", 2)[2]], lang="eng_Latn")
    assert "https://example.com" in post[0]


# ---------------------------------------------------------------- Translator with a fake model


class FakeModel:
    """SYNTHETIC stand-in: every row 'translates' to 'hello world'; can raise OOM once."""

    dtype = torch.float32

    def __init__(self, oom_once=False):
        self.calls, self.oom_once = [], oom_once

    def generate(self, input_ids, attention_mask, **kwargs):
        self.calls.append(input_ids.shape[0])
        if self.oom_once:
            self.oom_once = False
            raise RuntimeError("CUDA out of memory. Tried to allocate 1 GiB")
        return torch.tensor([[2, 10, 11, 2]] * input_ids.shape[0])


def fake_translator(model):
    cfg = tr.load_translate_config(CONFIG)
    return tr.Translator(direction="en-indic", spec=cfg.models["en-indic"], cfg=cfg, model=model,
                         tokenizer=fake_tokenizer(), device="cpu")


def test_translator_blank_order_dedup_and_oom_retry():
    model = FakeModel(oom_once=True)
    t = fake_translator(model)
    texts = ["hello world", "", "hello", "hello world", "   "]
    out = t.translate_detailed(texts, "en", "hi", batch_size=4)
    assert [r.text for r in out] == ["hello world", "", "hello world", "hello world", ""]
    assert [r.n_segments for r in out] == [1, 0, 1, 1, 0]
    assert model.calls == [2, 2] and t.stats["oom_retries"] == 1  # 2 unique segments; retried at bs=2
    assert t.translate([], "en", "hi") == []


def test_translator_rejects_wrong_direction():
    with pytest.raises(ValueError, match="indic-en"):
        fake_translator(FakeModel()).translate(["x"], "hi", "en")


def test_hit_max_length_flag():
    class Runaway(FakeModel):
        def generate(self, input_ids, attention_mask, **kwargs):
            return torch.tensor([[2] + [10] * (kwargs["max_length"] - 1)] * input_ids.shape[0])

    out = fake_translator(Runaway()).translate_detailed(["hello"], "en", "hi")
    assert out[0].hit_max_length


# ---------------------------------------------------------------- real model (slow)


@pytest.mark.slow
def test_real_models_smoke():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    en_hi = tr.load_translator("en-indic")
    out = en_hi.translate_detailed(["Climate change is a serious concern.", ""], "en", "hi")
    assert out[1].text == "" and detect_script(out[0].text) == "devanagari" and not out[0].hit_max_length
    bn = en_hi.translate(["Global warming is a hoax."], "eng_Latn", "ben_Beng")
    assert detect_script(bn[0]) == "bengali"
    hi_en = tr.load_translator("indic-en")
    back = hi_en.translate(["जलवायु परिवर्तन एक गंभीर समस्या है।"], "hi", "en")
    assert detect_script(back[0]) == "latin" and "climate" in back[0].lower()
