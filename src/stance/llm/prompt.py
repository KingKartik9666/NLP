"""Chat prompt for stance toward one claim: build the messages, render them, fit them into max_len.

The wording below is part of the method (like the label definitions), so it lives here and its
sha1 (`prompt_sha`) goes into every run's logged config: editing the text changes the config_id.
The claim and the answer words come from the config. Comments are inserted verbatim; the
processed CSVs are already cleaned by stance.normalize.clean_text upstream.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

from stance.labels import AGAINST, FAVOUR, NONE

DEFAULT_ANSWERS = {FAVOUR: "FAVOUR", AGAINST: "AGAINST", NONE: "NONE"}

# Kept short on purpose: at max_len_train the system text is a large share of every English row.
SYSTEM_TEMPLATE = (
    'Stance of a comment toward the claim: "{claim}"\n'
    "{favour}: agrees or supports.\n"
    "{against}: disagrees, denies or dismisses.\n"
    "{none}: neutral, unrelated or no clear stance.\n"
    "The comment may be Hindi, Bengali, English or code-mixed. Answer with exactly one word: {choices}."
)
USER_TEMPLATE = "Comment: {comment}"
REPLACEMENT_CHAR = "�"  # what a byte-level decode yields for a cut multi-byte character

FewShot = Sequence[tuple[str, str]]  # (comment text, answer word)


def prompt_sha() -> str:
    """sha1 (12 hex) of the prompt wording; logged so a wording change changes the config_id."""
    blob = (SYSTEM_TEMPLATE + "\x00" + USER_TEMPLATE).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:12]


def system_text(claim: str, answers: Mapping[str, str] = DEFAULT_ANSWERS) -> str:
    """System message with the claim verbatim and one definition line per label."""
    order = [answers[FAVOUR], answers[AGAINST], answers[NONE]]
    return SYSTEM_TEMPLATE.format(claim=claim, favour=order[0], against=order[1], none=order[2],
                                  choices=", ".join(order))


def build_messages(text: str, claim: str, few_shot: FewShot = (), *,
                   answers: Mapping[str, str] = DEFAULT_ANSWERS) -> list[dict]:
    """[system, (user, assistant) per few-shot example, user]; few_shot items are (text, answer word).

    Chat templates without a system role (Gemma 3) fold the system text into the first user turn
    themselves, so the same messages serve every backbone.
    """
    messages = [{"role": "system", "content": system_text(claim, answers)}]
    for shot_text, shot_answer in few_shot:
        messages.append({"role": "user", "content": USER_TEMPLATE.format(comment=shot_text)})
        messages.append({"role": "assistant", "content": shot_answer})
    messages.append({"role": "user", "content": USER_TEMPLATE.format(comment=text)})
    return messages


def render_prompt(tokenizer, messages: list[dict]) -> str:
    """Chat-template text ending with the assistant generation prompt (thinking disabled).

    `enable_thinking=False` makes hybrid models (Qwen3-1.7B, Qwen3-8B) emit an empty think block
    instead of reasoning; templates without that variable ignore it. A tokenizer whose
    apply_chat_template rejects the keyword (TypeError) is called again without it.
    """
    try:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
    except TypeError:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if not isinstance(text, str):
        raise TypeError(f"apply_chat_template returned {type(text).__name__}, expected str")
    return text


def n_tokens(tokenizer, text: str) -> int:
    """Token count of rendered text (the template already holds every special token)."""
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def fit_prompt(tokenizer, text: str, claim: str, max_len: int, *, few_shot: FewShot = (),
               answers: Mapping[str, str] = DEFAULT_ANSWERS, reserve: int = 0) -> tuple[str, bool]:
    """(rendered prompt, truncated?) with prompt tokens + `reserve` <= `max_len`.

    Only the COMMENT is cut, from its end, never the instructions or few-shot examples. The cut is
    re-checked after rendering (token merges at the boundary can shift counts) and repeats with a
    strictly shorter comment until it fits. Raises ValueError when even an empty comment does not fit.
    """
    prompt = render_prompt(tokenizer, build_messages(text, claim, few_shot, answers=answers))
    excess = n_tokens(tokenizer, prompt) + reserve - max_len
    if excess <= 0:
        return prompt, False
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    keep = len(ids)
    while excess > 0:
        if keep == 0:
            raise ValueError(f"instructions alone need more than max_len={max_len} tokens (reserve={reserve})")
        keep = max(0, keep - excess)
        comment = tokenizer.decode(ids[:keep], skip_special_tokens=False).rstrip(REPLACEMENT_CHAR).rstrip()
        prompt = render_prompt(tokenizer, build_messages(comment, claim, few_shot, answers=answers))
        excess = n_tokens(tokenizer, prompt) + reserve - max_len
    return prompt, True
