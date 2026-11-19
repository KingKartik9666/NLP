"""Build data/interim/train_en.csv from the English training sources (GWSD + SemEval-2016 climate).

Run (from anywhere):
    k:\\NLP\\.venv\\Scripts\\python.exe -I -X utf8 k:\\NLP\\scripts\\prepare_train.py

Deterministic, no fitting, no randomness. Raw files under data/external/*/raw/ are only read
(the SemEval test-gold zip is read in memory, never extracted). Writes:
    data/interim/train_en.csv             the merged, deduplicated English training table
    data/interim/train_en_dedup_log.csv   every row removed by dedup, with the reason
    data/interim/train_en.README.md       every rule, with the counts computed by this run
    data/interim/train_en.stats.json      the same counts, machine-readable (read by eda_step1_2.py)
and prints the same counts as JSON on stdout.
"""
from __future__ import annotations

import collections
import importlib.util
import io
import json
import re
import zipfile
from pathlib import Path

import pandas as pd

from stance.config import load_config
from stance.labels import AGAINST, FAVOUR, NONE, canonical
from stance.normalize import normalize

ROOT = Path(__file__).resolve().parents[1]
GWSD_TSV = ROOT / "data" / "external" / "gwsd" / "raw" / "GWSD.tsv"
SEMEVAL_RAW = ROOT / "data" / "external" / "semeval2016_task6" / "raw"
SEMEVAL_TRAIN = SEMEVAL_RAW / "semeval2016-task6-trainingdata.txt"
SEMEVAL_GOLD_ZIP = SEMEVAL_RAW / "semeval2016-task6-testdata-gold.zip"
SEMEVAL_GOLD_MEMBER = "SemEval2016-Task6-subtaskA-testdata-gold.txt"
OUT_DIR = ROOT / "data" / "interim"
OUT_CSV = OUT_DIR / "train_en.csv"
OUT_LOG = OUT_DIR / "train_en_dedup_log.csv"
OUT_README = OUT_DIR / "train_en.README.md"
OUT_STATS = OUT_DIR / "train_en.stats.json"
CONFIG = ROOT / "configs" / "default.yaml"

CLIMATE_TARGET = "Climate Change is a Real Concern"
CLIMATE_TRAIN_IDS = (614, 1008)  # AISoMe 2026 site: SemEval training IDs 614-1008 (see SOURCE.md)
PROBS = ["agree", "neutral", "disagree"]
GWSD_MAP = {"agree": FAVOUR, "disagree": AGAINST, "neutral": NONE}
GWSD_VOTE_MAP = {"agrees": FAVOUR, "disagrees": AGAINST, "neutral": NONE}
SEMST = re.compile(r"#SemST\b", re.IGNORECASE)
TIE = "TIE"
# UTF-8 bytes mis-decoded as Latin-1/cp1252, e.g. "â\x80\x99" for a right quote (seen in GWSD).
MOJIBAKE = re.compile("ð[Ÿ\u009f]|â[€\u0080]|Ã|Â")
PAPER_URL = "https://aclanthology.org/2020.findings-emnlp.296.pdf"
PAPER_TABLE3 = {"neutral": 873, "agree": 777, "disagree": 400}  # Table 3, p. 3300 of PAPER_URL

COLUMNS = ["id", "text", "label", "lang", "source", "group",
           "label_argmax", "label_majority", "gwsd_heldout", "semeval_split",
           "gwsd_p_favour", "gwsd_p_against", "gwsd_p_none", "gwsd_round_batch", "raw_id"]


def _near_dup_key():
    """Reuse the letters-only near-duplicate key of ml_pipeline/01_eda.py (one definition only)."""
    spec = importlib.util.spec_from_file_location("eda01", ROOT / "ml_pipeline" / "01_eda.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.near_dup_key


def repair_mojibake(text: str) -> str:
    """Undo one round of UTF-8-read-as-Latin-1 (then cp1252); unchanged if that fails.

    Used ONLY to build dedup/group keys here. The `text` column keeps the mojibake: repairing it is
    a step-4 cleaning decision (after Gate A), applied identically to train and test.
    """
    if not MOJIBAKE.search(text):
        return text
    for enc in ("latin-1", "cp1252"):
        try:
            return text.encode(enc).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return text


# ------------------------------------------------------------------ GWSD
def _plurality(votes: list[str]) -> str:
    """Most frequent worker label; TIE when the top two counts are equal."""
    ranked = collections.Counter(votes).most_common()
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return TIE
    return GWSD_VOTE_MAP[ranked[0][0]]


def load_gwsd(stats: dict) -> pd.DataFrame:
    raw = pd.read_csv(GWSD_TSV, sep="\t", encoding="utf-8", dtype={"sent_id": str, "guid": str})
    stats["gwsd_raw_rows"] = len(raw)

    no_probs = raw[PROBS].isna().all(axis=1)
    screen_ids = raw["sent_id"].str.startswith("s")
    if not no_probs.equals(screen_ids):
        raise AssertionError("screening rows: 'no probabilities' and sent_id 's*' disagree")
    if raw.loc[~no_probs, PROBS].isna().any().any():
        raise AssertionError("some labelled GWSD rows have partial probabilities")
    stats["gwsd_screening_rows_dropped"] = int(no_probs.sum())
    stats["gwsd_screening_unique_sentences"] = int(raw.loc[no_probs, "sentence"].nunique())
    stats["gwsd_screening_round_batch_groups"] = int(raw.loc[no_probs, ["round", "batch"]].drop_duplicates().shape[0])
    df = raw.loc[~no_probs].reset_index(drop=True)
    if df["guid"].duplicated().any():
        raise AssertionError("GWSD guid not unique")

    probs = df[PROBS].astype(float)
    top = probs.max(axis=1)
    n_ties = int((probs.eq(top, axis=0).sum(axis=1) > 1).sum())
    if n_ties:
        raise AssertionError(f"{n_ties} GWSD rows have a tied argmax; the authors' rule is undefined there")
    raw_argmax = probs.idxmax(axis=1)
    counts = raw_argmax.value_counts().to_dict()
    if counts != PAPER_TABLE3:
        raise AssertionError(f"argmax counts {counts} differ from the paper's Table 3 {PAPER_TABLE3}")
    stats["gwsd_argmax_counts_match_paper_table3"] = PAPER_TABLE3
    label_argmax = raw_argmax.map(GWSD_MAP)

    workers = [c for c in df.columns if c.startswith("worker_")]
    votes = df[workers]
    n_votes = votes.notna().sum(axis=1)
    stats["gwsd_votes_per_row"] = {int(k): int(v) for k, v in n_votes.value_counts().items()}
    unknown = set(pd.unique(votes.to_numpy().ravel())) - set(GWSD_VOTE_MAP) - {None}
    unknown = {v for v in unknown if isinstance(v, str)}
    if unknown:
        raise AssertionError(f"unknown GWSD worker labels {unknown}")
    label_majority = votes.apply(lambda r: _plurality([v for v in r if isinstance(v, str)]), axis=1)
    strict = votes.apply(lambda r: collections.Counter(v for v in r if isinstance(v, str)).most_common(1)[0][1], axis=1) >= 5
    stats["gwsd_rows_with_strict_majority_5of8"] = int(strict.sum())
    stats["gwsd_argmax_equals_plurality"] = round(float((label_argmax == label_majority).mean()), 4)
    no_tie = label_majority != TIE
    stats["gwsd_argmax_equals_plurality_excl_ties"] = round(float((label_argmax[no_tie] == label_majority[no_tie]).mean()), 4)

    out = pd.DataFrame({
        "id": "gwsd:" + df["guid"],
        "text_raw": df["sentence"].astype(str),
        "label": label_argmax,
        "source": "gwsd",
        "label_argmax": label_argmax,
        "label_majority": label_majority,
        "gwsd_heldout": df["in_held_out_test"].astype(bool),
        "semeval_split": pd.NA,
        "gwsd_p_favour": probs["agree"].round(6),
        "gwsd_p_against": probs["disagree"].round(6),
        "gwsd_p_none": probs["neutral"].round(6),
        "gwsd_round_batch": df["round"].astype(str) + "_" + df["batch"].astype(str),
        "raw_id": df["guid"],
    })
    out["text"] = out["text_raw"].map(normalize)
    return out


# ------------------------------------------------------------------ SemEval-2016 Task 6
def _read_semeval(text: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text), sep="\t", dtype=str, keep_default_na=False, quoting=3)


def load_semeval(stats: dict, cfg) -> pd.DataFrame:
    train = _read_semeval(SEMEVAL_TRAIN.read_bytes().decode("cp1252"))  # not valid UTF-8 (SOURCE.md)
    ids = train["ID"].astype(int)
    lo, hi = CLIMATE_TRAIN_IDS
    in_range = ids.between(lo, hi)
    is_climate = train["Target"] == CLIMATE_TARGET
    if not in_range.equals(is_climate):
        raise AssertionError("SemEval climate rows are not exactly IDs 614-1008")
    train = train.loc[in_range].assign(semeval_split="train")

    with zipfile.ZipFile(SEMEVAL_GOLD_ZIP) as z:
        gold = _read_semeval(z.read(SEMEVAL_GOLD_MEMBER).decode("utf-8"))
    gold = gold.loc[gold["Target"] == CLIMATE_TARGET].assign(semeval_split="test")
    both = pd.concat([train, gold], ignore_index=True)
    if both["ID"].duplicated().any():
        raise AssertionError("SemEval train/test IDs collide")
    stats["semeval_rows_raw"] = {"train": int(len(train)), "test": int(len(gold))}

    label = both["Stance"].map(lambda v: canonical(v, cfg))
    stats["semeval_semst_tags_stripped"] = int(both["Tweet"].str.count(SEMST.pattern, flags=re.IGNORECASE).sum())
    out = pd.DataFrame({
        "id": "semeval:" + both["ID"],
        "text_raw": both["Tweet"],
        "label": label,
        "source": "semeval2016",
        "label_argmax": pd.NA,
        "label_majority": pd.NA,
        "gwsd_heldout": False,
        "semeval_split": both["semeval_split"],
        "gwsd_p_favour": float("nan"),
        "gwsd_p_against": float("nan"),
        "gwsd_p_none": float("nan"),
        "gwsd_round_batch": pd.NA,
        "raw_id": both["ID"],
    })
    out["text"] = out["text_raw"].map(lambda t: normalize(SEMST.sub(" ", t)))
    return out


# ------------------------------------------------------------------ dedup
def dedup(df: pd.DataFrame, stats: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exact and normalized-text dedup within and across sources.

    Key = normalize(text).casefold() (whitespace already collapsed by normalize). Groups whose
    copies all share one label keep the first row in file order (GWSD, then SemEval train, then
    SemEval test) and OR-merge the held-out/test flags; groups with conflicting labels are dropped
    entirely. A removed row is "exact" if its raw text equals the kept row's raw text.
    """
    df = df.reset_index(drop=True)
    plain = df["text"].str.casefold()
    repaired = df["text"].map(repair_mojibake)
    stats["mojibake_rows"] = {s: int(df.loc[df["source"] == s, "text"].str.contains(MOJIBAKE).sum())
                              for s in df["source"].unique()}
    stats["mojibake_rows_repairable_for_keys"] = int((repaired != df["text"]).sum())
    key = repaired.str.casefold()
    log_rows, drop = [], set()
    counts = collections.Counter()
    for _, idx in df.groupby(key, sort=False).groups.items():
        if len(idx) < 2:
            continue
        rows = df.loc[idx]
        within = "within" if rows["source"].nunique() == 1 else "across"
        if rows["label"].nunique() > 1:
            counts[f"conflict_groups_{within}"] += 1
            for i, r in rows.iterrows():
                drop.add(i)
                counts[f"conflict_rows_{within}"] += 1
                log_rows.append({"removed_id": r["id"], "kept_id": "", "reason": "conflicting_labels",
                                 "scope": within, "label_removed": r["label"],
                                 "labels_in_group": "|".join(sorted(rows["label"].unique()))})
            continue
        keep = idx[0]
        if rows["gwsd_heldout"].any():
            counts["dup_groups_touching_gwsd_heldout"] += 1
            df.loc[keep, "gwsd_heldout"] = True
        if (rows["semeval_split"] == "test").any():
            if (rows["semeval_split"] == "train").any():
                counts["dup_groups_semeval_train_and_test"] += 1
            df.loc[keep, "semeval_split"] = "test"
        for i in idx[1:]:
            if df.at[i, "text_raw"] == df.at[keep, "text_raw"]:
                kind = "exact"
            elif plain[i] == plain[keep]:
                kind = "normalized"
            else:
                kind = "normalized_after_mojibake_repair"
            counts[f"{kind}_removed_{within}"] += 1
            counts[f"{kind}_removed_{df.at[i, 'source']}"] += 1
            drop.add(i)
            log_rows.append({"removed_id": df.at[i, "id"], "kept_id": df.at[keep, "id"], "reason": kind,
                             "scope": within, "label_removed": df.at[i, "label"],
                             "labels_in_group": df.at[keep, "label"]})
    stats["dedup"] = dict(sorted(counts.items()))
    stats["dedup"]["rows_removed_total"] = len(drop)
    log = pd.DataFrame(log_rows, columns=["removed_id", "kept_id", "reason", "scope", "label_removed", "labels_in_group"])
    return df.drop(index=sorted(drop)).reset_index(drop=True), log


def assign_groups(df: pd.DataFrame, stats: dict) -> pd.Series:
    """group = near-duplicate cluster over both sources (letters-only key of 01_eda.near_dup_key).

    Neither source ships an article/outlet/author id (GWSD.tsv columns are round, batch, sent_id,
    guid; the outlet used in the paper is not released). So rows that still match after dropping
    punctuation, digits, emoji and url/user placeholders share a group; every other row is its own
    group. A rows with an empty key also gets its own group. The value is a short id string.
    """
    near_dup_key = _near_dup_key()
    keys = df["text"].map(repair_mojibake).map(near_dup_key)
    keys = keys.where(keys != "", "__row__" + df["id"])
    codes, _ = pd.factorize(keys)  # order of first appearance, deterministic
    group = pd.Series([f"g{c:05d}" for c in codes], index=df.index)
    sizes = group.map(group.value_counts())
    stats["groups"] = {"n_groups": int(group.nunique()), "rows_in_multi_row_groups": int((sizes > 1).sum()),
                       "multi_row_groups": int(group[sizes > 1].nunique())}
    conflict = df.loc[sizes > 1].groupby(group[sizes > 1])["label"].nunique()
    stats["groups"]["multi_row_groups_with_conflicting_labels"] = int((conflict > 1).sum())
    multi = df.loc[sizes > 1]
    straddle = multi.groupby(group[sizes > 1])["gwsd_heldout"].nunique()
    stats["groups"]["multi_row_groups_straddling_gwsd_heldout"] = int((straddle > 1).sum())
    return group


# ------------------------------------------------------------------ README
def write_readme(stats: dict, train: pd.DataFrame) -> None:
    ct = pd.crosstab(train["subset"], train["label"]).reindex(columns=[FAVOUR, AGAINST, NONE], fill_value=0)
    ct.loc["total"] = ct.sum()
    ct["total"] = ct.sum(axis=1)
    table = "| subset | " + " | ".join(ct.columns) + " |\n|---|" + "---|" * len(ct.columns) + "\n"
    table += "\n".join(f"| {i} | " + " | ".join(f"{v:,}" for v in r) + " |" for i, r in ct.iterrows())
    maj = train.loc[train["source"] == "gwsd", "label_majority"].value_counts().to_dict()
    d = stats["dedup"]
    text = f"""# data/interim/train_en.csv

Generated by `scripts/prepare_train.py` (deterministic; no fitting, no randomness). Every number
below was computed by that run and is also printed by it. Raw files are only read.

## Columns

| column | meaning |
|---|---|
| `id` | `gwsd:<guid>` or `semeval:<ID>`; unique across sources |
| `text` | `stance.normalize.normalize(raw)`: NFC, URLs -> `<url>`, @handles -> `<user>`, `#` dropped, letter runs of 3+ cut to 2, whitespace collapsed. SemEval: `#SemST` removed first. |
| `label` | canonical `FAVOUR` / `AGAINST` / `NONE` (rules below) |
| `lang` | `en` for every row |
| `source` | `gwsd` or `semeval2016` |
| `group` | near-duplicate cluster id (rule below); use as `group_col` at the split |
| `label_argmax` | GWSD only: argmax of the authors' modelled probabilities (= `label` for GWSD) |
| `label_majority` | GWSD only: plurality of the 8 worker votes; `TIE` when the top two counts are equal |
| `gwsd_heldout` | GWSD's `in_held_out_test` flag (False for SemEval rows) |
| `semeval_split` | `train` (official training file) or `test` (official subtask-A test gold); empty for GWSD |
| `gwsd_p_favour/against/none` | GWSD modelled probabilities for agree / disagree / neutral; empty for SemEval |
| `gwsd_round_batch` | GWSD annotation round_batch (kept in case batch grouping is wanted) |
| `raw_id` | id in the raw file (GWSD guid / SemEval ID) |

**Target-derived columns, never features:** `label_argmax`, `label_majority`, `gwsd_p_*`.
They are kept only so the label choice is visible and soft labels stay possible.

## Counts (after dedup)

{table}

Subsets: `gwsd_train` = GWSD not held out; `gwsd_heldout` = GWSD's own 200-row held-out test
(minus dedup); `semeval_train` = official training IDs 614-1008; `semeval_test` = climate rows of
the official test gold. Total rows: **{len(train):,}**.

## Rules

### GWSD (`data/external/gwsd/raw/GWSD.tsv`)
1. **Screening rows dropped: {stats['gwsd_screening_rows_dropped']}** of {stats['gwsd_raw_rows']:,}.
   Identified as rows whose three probabilities (`agree`, `neutral`, `disagree`) are all empty;
   the script asserts this set equals the rows with `sent_id` starting with `s`. They are
   {stats['gwsd_screening_unique_sentences']} unique sentences repeated in {stats['gwsd_screening_round_batch_groups']} round/batch groups.
   The authors' README (local copy `data/external/gwsd/raw/README.md`, line 45) says "The first 5
   rows are the 5 screen sentences"; that undercounts them (they recur in every batch).
2. **Label = the authors' definition: argmax of the modelled probabilities.** Luo, Card & Jurafsky
   (2020), Findings of EMNLP, Section 3.4 "Aggregating annotations", p. 3300
   ({PAPER_URL}): "Based on this model, we assign the highest probability label to each OPINION,
   as summarized in Table 3." The Table 3 caption: "Distribution of labels in GWSD, as aggregated by
   our model when the label with highest inferred probability is selected." The script asserts no
   argmax ties and that the argmax counts on the 2,050 labelled rows equal Table 3 exactly
   ({json.dumps(stats['gwsd_argmax_counts_match_paper_table3'])}). Mapping: agree -> FAVOUR, disagree -> AGAINST, neutral -> NONE.
3. `label_majority` (visible alternative, not used): plurality of the 8 worker votes
   (agrees/disagrees/neutral), `TIE` if the top two counts are equal. On the kept GWSD rows:
   {json.dumps({k: int(v) for k, v in maj.items()})}. Argmax equals plurality on
   {stats['gwsd_argmax_equals_plurality']:.2%} of the 2,050 labelled rows (before dedup), counting every `TIE`
   as a mismatch ({stats['gwsd_argmax_equals_plurality_excl_ties']:.2%} on the non-TIE rows); only
   {stats['gwsd_rows_with_strict_majority_5of8']:,} rows have a strict majority (>= 5 of 8 votes).
4. `gwsd_heldout` = `in_held_out_test` unchanged. The paper (p. 3300) describes it as "a random test
   set of 200 annotated instances (stratified by label and political leaning of the source media
   outlet)". Held-out rows are KEPT in this table, flagged; any GWSD-as-English-dev use must exclude
   them from training.
5. Votes per labelled row: {stats['gwsd_votes_per_row']}.

### SemEval-2016 Task 6 (`data/external/semeval2016_task6/raw/`)
1. Training file decoded as cp1252 (not valid UTF-8), tab-separated, `quoting=QUOTE_NONE`.
   Climate target only: IDs 614-1008. The script asserts that this ID range equals the rows with
   target "{CLIMATE_TARGET}". Rows: {stats['semeval_rows_raw']['train']}.
2. Test gold: member `{SEMEVAL_GOLD_MEMBER}` read from the zip in memory (not extracted), climate
   target rows only: {stats['semeval_rows_raw']['test']}, flagged `semeval_split=test`. This is a public English
   benchmark, not the project's test set.
3. `#SemST` stripped before normalization ({stats['semeval_semst_tags_stripped']} occurrences); the
   organisers' readme (local copy `semeval2016-task6-trainingdata-readme.txt`, line 22) says
   annotators did not see it.
4. Labels FAVOR / AGAINST / NONE -> canonical via `stance.labels.canonical` with
   `configs/default.yaml` (alias FAVOR -> FAVOUR).

### Encoding damage (left in `text` on purpose)
{stats['mojibake_rows']} rows contain mojibake (UTF-8 bytes read as Latin-1/cp1252, e.g. `\\u00e2\\x80\\x99`
for a right quote). Repairing `text` is a step-4 cleaning decision (after Gate A) and is NOT done
here. The repair (`.encode('latin-1')` then `.decode('utf-8')`, cp1252 as fallback;
{stats['mojibake_rows_repairable_for_keys']} rows repairable) is used only inside the dedup and group keys, so damaged
and clean copies of one sentence are still caught.

### Dedup (within and across sources)
Key = `repair_mojibake(normalize(text)).casefold()`. Order of precedence: GWSD file order, then
SemEval train, then SemEval test.
- Groups whose copies share one label: keep the first, drop the rest. A dropped copy is "exact" if
  its raw text is identical to the kept row's, "normalized" if only `normalize(text).casefold()`
  matches, and "normalized_after_mojibake_repair" if the keys match only after the repair. Held-out/test flags are OR-merged
  into the kept row (dup groups touching a GWSD held-out row: {d.get('dup_groups_touching_gwsd_heldout', 0)};
  touching both SemEval train and test: {d.get('dup_groups_semeval_train_and_test', 0)}).
- Groups with conflicting labels: all copies dropped (no tie-break invents a label).
- Note: a "normalized" removal can be a masking collision rather than a true copy. Two different
  tweets whose only difference is the @handles become identical once handles are masked as `<user>`.
  Punctuation variants that `normalize` does not fold (e.g. curly vs straight apostrophe) are not
  removed here; they share a `group` (below).

| count | value |
|---|---|
""" + "\n".join(f"| {k} | {v} |" for k, v in d.items()) + f"""

Every removed row is listed in `data/interim/train_en_dedup_log.csv` with its reason.

### Group
Neither source releases an article, outlet or author id (GWSD.tsv has only round, batch, sent_id,
guid; the outlet used to stratify the paper's held-out set is not in the file). Fallback: `group`
is a near-duplicate cluster computed over both sources with the letters-only key of
`ml_pipeline/01_eda.py::near_dup_key` (NFKC, casefold, digits/punctuation/emoji/url/user
placeholders removed), applied to the mojibake-repaired text. Rows that still match after the dedup above share a group; all other rows
are singleton groups, so a group split here is close to a random split.
{json.dumps(stats['groups'])}
A group that straddles `gwsd_heldout` has a near-copy on each side of GWSD's own held-out split; if
that split is used as an English dev set, drop the non-held-out copies of such groups from training.

### Not done here
No translation, no resampling, no class weights, no split. Step 6 does the split.
"""
    OUT_README.write_text(text, encoding="utf-8")


def main() -> int:
    cfg = load_config(CONFIG)
    stats: dict = {}
    gwsd = load_gwsd(stats)
    semeval = load_semeval(stats, cfg)
    merged = pd.concat([gwsd, semeval], ignore_index=True)
    empty = merged["text"].str.strip() == ""
    if empty.any():
        raise AssertionError(f"{int(empty.sum())} rows are empty after normalization")
    stats["rows_before_dedup"] = {"gwsd": int((merged["source"] == "gwsd").sum()),
                                  "semeval2016": int((merged["source"] == "semeval2016").sum())}

    train, log = dedup(merged, stats)
    train["lang"] = "en"
    train["group"] = assign_groups(train, stats)
    train["subset"] = train["source"].map({"gwsd": "gwsd", "semeval2016": "semeval"})
    train.loc[train["source"] == "gwsd", "subset"] = train["gwsd_heldout"].map({True: "gwsd_heldout", False: "gwsd_train"})
    sem = train["source"] == "semeval2016"
    train.loc[sem, "subset"] = "semeval_" + train.loc[sem, "semeval_split"].astype(str)
    stats["rows_after_dedup"] = int(len(train))
    stats["counts_subset_x_label"] = {s: {k: int(v) for k, v in g["label"].value_counts().items()}
                                      for s, g in train.groupby("subset")}
    stats["counts_source_x_label"] = {s: {k: int(v) for k, v in g["label"].value_counts().items()}
                                      for s, g in train.groupby("source")}

    if train["id"].duplicated().any():
        raise AssertionError("duplicate ids in output")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train[COLUMNS].to_csv(OUT_CSV, index=False, encoding="utf-8")
    log.to_csv(OUT_LOG, index=False, encoding="utf-8")
    write_readme(stats, train)
    OUT_STATS.write_text(json.dumps(stats, indent=1, default=str), encoding="utf-8")
    print(json.dumps(stats, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
