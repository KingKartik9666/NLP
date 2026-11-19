"""Label scheme: canonicalisation and the two-stage (has-stance, then direction) mapping."""

from __future__ import annotations

from stance.config import Config

FAVOUR = "FAVOUR"
AGAINST = "AGAINST"
NONE = "NONE"
_SCHEME = (FAVOUR, AGAINST, NONE)


def canonical(label: str, cfg: Config) -> str:
    """Strip, upper-case and alias a raw label; raise ValueError if it is not in cfg.labels.

    Also raises ValueError if cfg.labels disagrees with this module's scheme, since
    to_stage1/to_stage2/decode hard-code FAVOUR/AGAINST/NONE.
    """
    if set(cfg.labels) != set(_SCHEME):
        raise ValueError(
            f"config labels ({', '.join(cfg.labels)}) do not match the label scheme in "
            f"stance.labels ({', '.join(_SCHEME)}); rename them in the config or update both"
        )
    key = label.strip().upper() if isinstance(label, str) else ""
    if not key:
        raise ValueError(f"missing label (got {label!r}); allowed: {', '.join(cfg.labels)}")
    key = cfg.label_aliases.get(key, key)
    if key not in cfg.labels:
        raise ValueError(f"unknown label {label!r}; allowed: {', '.join(cfg.labels)}")
    return key


def _check(label: str) -> None:
    """Raise ValueError unless label is one of the three canonical names."""
    if label not in _SCHEME:
        raise ValueError(f"non-canonical label {label!r}; expected one of {', '.join(_SCHEME)}")


def to_stage1(label: str) -> int:
    """Stage 1 target: 1 if the canonical label carries a stance, 0 for NONE."""
    _check(label)
    return int(label != NONE)


def to_stage2(label: str) -> int | None:
    """Stage 2 target: 1 for FAVOUR, 0 for AGAINST, None for NONE (excluded from stage 2)."""
    _check(label)
    return None if label == NONE else int(label == FAVOUR)


def decode(has_stance: bool, favours: bool) -> str:
    """Combine the two stage decisions into a canonical label; favours is ignored without stance."""
    if not has_stance:
        return NONE
    return FAVOUR if favours else AGAINST
