"""stance.llm.prompt with a tiny in-process tokenizer. SYNTHETIC fixtures only."""

from __future__ import annotations

import pytest
from _tiny_llm import HYBRID_TEMPLATE, INSTRUCT_TEMPLATE, make_tokenizer

from stance.llm.prompt import (
    DEFAULT_ANSWERS, build_messages, fit_prompt, n_tokens, prompt_sha, render_prompt, system_text,
)

CLAIM = "Climate change and global warming is a serious concern."
HINDI = "जलवायु परिवर्तन एक गंभीर चिंता है"


@pytest.fixture(scope="module")
def hybrid():
    return make_tokenizer(HYBRID_TEMPLATE)


@pytest.fixture(scope="module")
def instruct():
    return make_tokenizer(INSTRUCT_TEMPLATE)


def test_system_states_claim_definitions_languages_and_one_word() -> None:
    text = system_text(CLAIM)
    assert f'"{CLAIM}"' in text
    lines = text.splitlines()
    for word in ("FAVOUR", "AGAINST", "NONE"):
        assert sum(line.startswith(f"{word}:") for line in lines) == 1  # one definition line each
    for lang in ("Hindi", "Bengali", "English", "code-mixed"):
        assert lang in text
    assert "exactly one word" in text


def test_answer_words_come_from_config() -> None:
    text = system_text(CLAIM, {"FAVOUR": "PRO", "AGAINST": "ANTI", "NONE": "NEUTRAL"})
    assert "PRO:" in text and "ANTI:" in text and "NEUTRAL:" in text and "FAVOUR" not in text


def test_messages_insert_comment_verbatim() -> None:
    comment = f"  {HINDI} 🌍 <url> FAVOUR?  "
    msgs = build_messages(comment, CLAIM)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[-1]["content"].endswith(comment)  # untouched: cleaning happens upstream


def test_few_shot_turns_precede_the_comment() -> None:
    shots = [("hoax", "AGAINST"), ("real crisis", "FAVOUR"), ("cricket", "NONE")]
    msgs = build_messages("target", CLAIM, shots)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user", "assistant", "user"]
    assert [m["content"] for m in msgs[2::2]] == ["AGAINST", "FAVOUR", "NONE"]
    assert msgs[1]["content"].endswith("hoax") and msgs[-1]["content"].endswith("target")


def test_render_disables_thinking_for_hybrid_models(hybrid, instruct) -> None:
    msgs = build_messages("x", CLAIM)
    assert render_prompt(hybrid, msgs).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert render_prompt(instruct, msgs).endswith("<|im_start|>assistant\n")


class _NoKwargsTokenizer:
    """Stub whose apply_chat_template rejects unknown keywords (as some older tokenizers do)."""

    def __init__(self) -> None:
        self.calls = 0

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        self.calls += 1
        return "|".join(m["content"] for m in messages) + ("<gen>" if add_generation_prompt else "")


def test_render_falls_back_when_enable_thinking_is_rejected() -> None:
    stub = _NoKwargsTokenizer()
    assert render_prompt(stub, [{"role": "user", "content": "hi"}]) == "hi<gen>"
    assert stub.calls == 1  # the call with enable_thinking failed at binding (TypeError), the retry ran


def test_fit_prompt_leaves_short_comments_alone(hybrid) -> None:
    prompt, cut = fit_prompt(hybrid, "warming is real", CLAIM, 1024)
    assert not cut and prompt == render_prompt(hybrid, build_messages("warming is real", CLAIM))


@pytest.mark.parametrize("reserve", [0, 5])
def test_fit_prompt_cuts_only_the_comment(hybrid, reserve: int) -> None:
    comment = " ".join([HINDI] * 40)
    shots = [("hoax", "AGAINST")]
    full = render_prompt(hybrid, build_messages(comment, CLAIM, shots))
    max_len = n_tokens(hybrid, full) - 60
    prompt, cut = fit_prompt(hybrid, comment, CLAIM, max_len, few_shot=shots, reserve=reserve)
    assert cut and n_tokens(hybrid, prompt) + reserve <= max_len
    assert system_text(CLAIM) in prompt and "hoax" in prompt  # instructions and examples kept whole
    kept = prompt.split("Comment: ")[-1].split("<|im_end|>")[0]
    assert kept and comment.startswith(kept)  # a prefix of the comment: cut from the end
    assert prompt.endswith("<think>\n\n</think>\n\n")


def test_fit_prompt_raises_when_instructions_do_not_fit(hybrid) -> None:
    with pytest.raises(ValueError, match="instructions alone"):
        fit_prompt(hybrid, "warming", CLAIM, 20)


def test_prompt_sha_is_stable_hex() -> None:
    assert prompt_sha() == prompt_sha() and len(prompt_sha()) == 12
    int(prompt_sha(), 16)
    assert set(DEFAULT_ANSWERS) == {"FAVOUR", "AGAINST", "NONE"}
