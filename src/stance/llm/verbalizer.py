"""Map labels to answer words and their token ids; parse free-text answers back to labels.

Answer tokens are computed IN CONTEXT: the tokens that tokenizing `context + answer` adds after
`context`'s own tokens, where `context` is the rendered generation prompt. That is exactly what the
model sees and what training supervises (after '<|im_start|>assistant\\n' Qwen's answer starts with
no leading space). Scoring reads only the FIRST answer token, so the first ids must be distinct.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from stance.llm.prompt import DEFAULT_ANSWERS, render_prompt

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FIRST_WORD = re.compile(r"[^\W\d_]+")  # a run of letters in any script
_PROBE_MESSAGES = [{"role": "user", "content": "."}]


@dataclass(frozen=True)
class Verbalizer:
    labels: tuple[str, ...]                 # label order of every score column
    answers: dict[str, str]                 # label -> answer word
    answer_ids: dict[str, tuple[int, ...]]  # label -> answer token ids in context
    eot_id: int                             # end-of-turn token supervised after the answer

    @property
    def first_ids(self) -> list[int]:
        """First answer token id per label, in `labels` order (the score columns)."""
        return [self.answer_ids[lab][0] for lab in self.labels]

    @property
    def max_answer_len(self) -> int:
        return max(len(ids) for ids in self.answer_ids.values())

    def target_ids(self, label: str) -> list[int]:
        """Supervised continuation for a training row: answer tokens + end-of-turn."""
        return [*self.answer_ids[label], self.eot_id]


def _ids(tokenizer, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def answer_token_ids(tokenizer, answer: str, context: str) -> tuple[int, ...]:
    """Tokens `answer` adds after `context`; ValueError if the boundary merges into the context."""
    ctx, full = _ids(tokenizer, context), _ids(tokenizer, context + answer)
    if full[:len(ctx)] != ctx or len(full) == len(ctx):
        raise ValueError(f"answer {answer!r} does not tokenize as a clean continuation of the prompt")
    return tuple(full[len(ctx):])


def resolve_token_id(tokenizer, token: str) -> int:
    """Id of a single special token such as '<|im_end|>'; ValueError if the vocabulary lacks it."""
    tid = tokenizer.convert_tokens_to_ids(token)
    unk = getattr(tokenizer, "unk_token_id", None)
    if tid is None or (unk is not None and tid == unk and token != tokenizer.unk_token):
        raise ValueError(f"token {token!r} is not in the tokenizer vocabulary")
    return int(tid)


def build_verbalizer(tokenizer, answers: Mapping[str, str] = DEFAULT_ANSWERS, *,
                     labels: Sequence[str] | None = None, eot_token: str | None = None,
                     context: str | None = None) -> Verbalizer:
    """Tokenize each answer as the chat template continues it; require distinct first token ids.

    `labels` fixes the score column order (default: `answers` order). `eot_token` defaults to the
    tokenizer's eos token. `context` defaults to the rendered generation prompt of a probe message.
    Raises ValueError when two answers share their first token (scores would be ambiguous).
    """
    labels = tuple(labels) if labels is not None else tuple(answers)
    if set(labels) != set(answers):
        raise ValueError(f"labels {list(labels)} and answers {sorted(answers)} differ")
    context = render_prompt(tokenizer, _PROBE_MESSAGES) if context is None else context
    answer_ids = {lab: answer_token_ids(tokenizer, answers[lab], context) for lab in labels}
    firsts = [ids[0] for ids in answer_ids.values()]
    if len(set(firsts)) != len(firsts):
        shown = {lab: ids[0] for lab, ids in answer_ids.items()}
        raise ValueError(f"answer words must start with distinct tokens, got first ids {shown}")
    eot = eot_token if eot_token is not None else tokenizer.eos_token
    if eot is None:
        raise ValueError("no eot_token given and the tokenizer has no eos_token")
    return Verbalizer(labels=labels, answers=dict(answers), answer_ids=answer_ids,
                      eot_id=resolve_token_id(tokenizer, eot))


def parse_answer(text: str | None, answers: Mapping[str, str] = DEFAULT_ANSWERS) -> str | None:
    """Label whose answer word is the first word of a generated reply, else None (strict).

    A leading <think>...</think> block, quotes, markdown and case are ignored; anything else (a
    sentence, a synonym such as 'FAVOR', an empty reply) is None so the caller can count it.
    """
    if not isinstance(text, str):
        return None
    match = _FIRST_WORD.search(_THINK_BLOCK.sub(" ", text))
    if match is None:
        return None
    word = match.group(0).upper()
    hits = [lab for lab, ans in answers.items() if ans.strip().upper() == word]
    return hits[0] if len(hits) == 1 else None
