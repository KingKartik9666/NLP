"""stance.llm.verbalizer with a tiny in-process tokenizer and stubs. SYNTHETIC fixtures only."""

from __future__ import annotations

import pytest
from _tiny_llm import HYBRID_TEMPLATE, INSTRUCT_TEMPLATE, make_tokenizer

from stance.llm.prompt import build_messages, render_prompt
from stance.llm.verbalizer import answer_token_ids, build_verbalizer, parse_answer, resolve_token_id

LABELS = ("FAVOUR", "AGAINST", "NONE")


@pytest.fixture(scope="module", params=[HYBRID_TEMPLATE, INSTRUCT_TEMPLATE], ids=["hybrid", "instruct"])
def tok(request):
    return make_tokenizer(request.param)


def _ids(tok, text: str) -> list[int]:
    return tok(text, add_special_tokens=False)["input_ids"]


def test_answer_ids_are_the_tokens_after_the_generation_prompt(tok) -> None:
    v = build_verbalizer(tok)
    context = render_prompt(tok, build_messages("any comment", "claim"))
    for lab in LABELS:
        full = _ids(tok, context + lab)
        assert tuple(full[len(_ids(tok, context)):]) == v.answer_ids[lab]
    # after a newline the answer starts with no leading space, as with Qwen's real template
    assert v.answer_ids["FAVOUR"] == tuple(_ids(tok, "FAVOUR"))
    assert v.answer_ids["FAVOUR"] != tuple(_ids(tok, " FAVOUR"))


def test_first_ids_distinct_and_in_label_order(tok) -> None:
    v = build_verbalizer(tok, labels=("NONE", "FAVOUR", "AGAINST"))
    assert v.labels == ("NONE", "FAVOUR", "AGAINST")
    assert v.first_ids == [v.answer_ids[lab][0] for lab in v.labels]
    assert len(set(v.first_ids)) == 3


def test_target_is_answer_plus_end_of_turn(tok) -> None:
    v = build_verbalizer(tok, eot_token="<|im_end|>")
    assert v.eot_id == tok.convert_tokens_to_ids("<|im_end|>")
    assert v.target_ids("AGAINST") == [*v.answer_ids["AGAINST"], v.eot_id]
    assert v.max_answer_len == max(len(x) for x in v.answer_ids.values())


def test_eot_defaults_to_eos(tok) -> None:
    assert build_verbalizer(tok).eot_id == tok.eos_token_id


def test_shared_first_token_raises(tok) -> None:
    answers = {"FAVOUR": "NONE", "AGAINST": "NONE NONE", "NONE": "AGAINST"}  # same first token
    with pytest.raises(ValueError, match="distinct"):
        build_verbalizer(tok, answers)


def test_labels_must_match_answers(tok) -> None:
    with pytest.raises(ValueError, match="differ"):
        build_verbalizer(tok, labels=("FAVOUR", "AGAINST"))


def test_unknown_eot_token_raises(tok) -> None:
    with pytest.raises(ValueError, match="vocabulary"):
        resolve_token_id(tok, "<|not_a_token|>")


class _StubTok:
    """Tokenizer stub whose answer merges with the end of the context."""

    table = {"ctx": [1, 2], "ctxANS": [1, 3], "ctxOK": [1, 2, 4]}

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": self.table[text]}


def test_boundary_merge_is_rejected() -> None:
    assert answer_token_ids(_StubTok(), "OK", "ctx") == (4,)
    with pytest.raises(ValueError, match="clean continuation"):
        answer_token_ids(_StubTok(), "ANS", "ctx")


@pytest.mark.parametrize("text,label", [
    ("FAVOUR", "FAVOUR"), (" against.", "AGAINST"), ("**NONE**", "NONE"), ('"Favour"\n', "FAVOUR"),
    ("<think>maybe FAVOUR</think>\n\nAGAINST", "AGAINST"), ("NONE - the comment is about cricket", "NONE"),
    ("FAVOR", None), ("I think FAVOUR", None), ("", None), ("123", None), (None, None),
])
def test_parse_answer_is_strict(text, label) -> None:
    assert parse_answer(text) == label


def test_parse_answer_uses_configured_words() -> None:
    answers = {"FAVOUR": "PRO", "AGAINST": "ANTI", "NONE": "NEUTRAL"}
    assert parse_answer("anti", answers) == "AGAINST" and parse_answer("FAVOUR", answers) is None
