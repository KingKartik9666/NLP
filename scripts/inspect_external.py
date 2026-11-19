"""Read-only inspection of data/external/<short>/ (row counts, labels, scripts, samples).

Run:
    k:\\NLP\\.venv\\Scripts\\python.exe -I k:\\NLP\\scripts\\inspect_external.py [short_name ...]

Nothing is written next to the data. Results are printed (UTF-8). xlsx files are parsed
with stdlib zipfile + ElementTree (openpyxl is not a project dependency); every sheet,
including hidden ones, and every column, including hidden ones, is reported.
"""
from __future__ import annotations

import collections
import io
import json
import re
import sys
import unicodedata
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

ROOT = Path(r"k:\NLP\data\external")
NS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "pr": "http://schemas.openxmlformats.org/package/2006/relationships",
}
URL_RE = re.compile(r"https?://\S+|www\.\S+")
HANDLE_RE = re.compile(r"@\w+")


def out(title: str, obj) -> None:
    print(f"\n### {title}")
    if isinstance(obj, str):
        print(obj)
    else:
        print(json.dumps(obj, indent=1, ensure_ascii=False, default=str))


def redact(s, n: int = 150) -> str:
    s = "" if s is None or (isinstance(s, float) and pd.isna(s)) else str(s)
    s = URL_RE.sub("[URL]", s)
    s = HANDLE_RE.sub("@[user]", s)
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n] + "…"


def script_of(text: str) -> str:
    """Dominant script among letters: deva / beng / latin / mixed / other / empty."""
    c = collections.Counter()
    for ch in str(text):
        if not ch.isalpha():
            continue
        cp = ord(ch)
        if 0x0900 <= cp <= 0x097F:
            c["deva"] += 1
        elif 0x0980 <= cp <= 0x09FF:
            c["beng"] += 1
        elif ch.isascii() or "LATIN" in unicodedata.name(ch, ""):
            c["latin"] += 1
        else:
            c["other"] += 1
    tot = sum(c.values())
    if tot == 0:
        return "no-letters"
    top, k = c.most_common(1)[0]
    return top if k / tot >= 0.8 else "mixed(" + "+".join(s for s, _ in c.most_common(2)) + ")"


# ------------------------------------------------------------------ xlsx (stdlib)


def _col_index(ref: str) -> int:
    letters = "".join(ch for ch in ref if ch.isalpha())
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch.upper()) - 64)
    return n - 1


def read_xlsx(path: Path) -> dict:
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        for n in names:
            if n.startswith("/") or ".." in n.split("/") or "\\" in n:
                raise ValueError(f"suspicious member {n!r}")
        shared = []
        if "xl/sharedStrings.xml" in names:
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", NS):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t")))
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rid2target = {r.get("Id"): r.get("Target") for r in rels.findall("pr:Relationship", NS)}
        sheets = []
        for s in wb.find("m:sheets", NS).findall("m:sheet", NS):
            rid = s.get(f"{{{NS['r']}}}id")
            target = rid2target[rid].lstrip("/")
            target = target if target.startswith("xl/") else "xl/" + target
            ws = ET.fromstring(z.read(target))
            hidden_cols = []
            cols = ws.find("m:cols", NS)
            if cols is not None:
                for c in cols.findall("m:col", NS):
                    if c.get("hidden") in ("1", "true"):
                        hidden_cols.append((c.get("min"), c.get("max")))
            rows, hidden_rows = [], 0
            for row in ws.find("m:sheetData", NS).findall("m:row", NS):
                if row.get("hidden") in ("1", "true"):
                    hidden_rows += 1
                vals = {}
                for c in row.findall("m:c", NS):
                    t = c.get("t")
                    v = c.find("m:v", NS)
                    if t == "s" and v is not None:
                        val = shared[int(v.text)]
                    elif t == "inlineStr":
                        val = "".join(x.text or "" for x in c.iter(f"{{{NS['m']}}}t"))
                    elif v is not None:
                        val = v.text
                    else:
                        val = None
                    vals[_col_index(c.get("r"))] = val
                rows.append(vals)
            width = max((max(r) + 1 for r in rows if r), default=0)
            grid = [[r.get(i) for i in range(width)] for r in rows]
            sheets.append({
                "name": s.get("name"),
                "state": s.get("state", "visible"),
                "target": target,
                "hidden_cols": hidden_cols,
                "hidden_rows": hidden_rows,
                "grid": grid,
            })
        return {"members": names, "sheets": sheets}


def xlsx_frame(sheet: dict) -> pd.DataFrame:
    grid = sheet["grid"]
    header = [str(h) if h is not None else f"col{i}" for i, h in enumerate(grid[0])]
    return pd.DataFrame(grid[1:], columns=header)


# ------------------------------------------------------------------ sources


def aisome2026_test() -> None:
    raw = ROOT / "aisome2026_test" / "raw"
    frames = {}
    for name in ("Hindi_500_test data.xlsx", "Bangla_500_test data.xlsx"):
        x = read_xlsx(raw / name)
        out(f"{name}: zip members", x["members"])
        for s in x["sheets"]:
            df = xlsx_frame(s)
            info = {
                "sheet": s["name"], "state": s["state"], "hidden_cols": s["hidden_cols"],
                "hidden_rows": s["hidden_rows"], "n_rows_excl_header": len(df),
                "columns": list(df.columns),
                "non_null_per_column": {c: int(df[c].notna().sum()) for c in df.columns},
            }
            out(f"{name} / sheet {s['name']}", info)
            frames[(name, s["name"])] = df
        df = xlsx_frame(x["sheets"][0])
        text_col = next(c for c in df.columns if c.strip().upper() == "COMMENT")
        id_col = next(c for c in df.columns if c.strip().upper() == "ID")
        t = df[text_col].fillna("").astype(str)
        blank = (t.str.strip() == "") & df[id_col].isna()
        first_blank = int(blank.values.argmax()) if blank.any() else None
        df = df[~blank].reset_index(drop=True)
        t = df[text_col].fillna("").astype(str)
        out(f"{name} stats", {
            "fully_blank_rows_dropped": int(blank.sum()),
            "blank_rows_all_trailing": bool(blank.any() and blank.iloc[first_blank:].all()),
            "rows_kept": len(df),
            "ids_unique": int(df[id_col].nunique()), "ids_null": int(df[id_col].isna().sum()),
            "ids_are_1_to_n": sorted(int(float(v)) for v in df[id_col]) == list(range(1, len(df) + 1)),
            "empty_comments": int((t.str.strip() == "").sum()),
            "duplicate_comments_exact": int(t.duplicated().sum()),
            "duplicate_comments_nfc_casefold_ws": int(t.map(lambda s: " ".join(unicodedata.normalize("NFC", s).casefold().split())).duplicated().sum()),
            "rows_with_ascii_digits": int(t.str.contains(r"[0-9]").sum()),
            "rows_with_native_digits": int(t.str.contains(r"[०-९০-৯]").sum()),
            "chars_min_median_max": [int(t.str.len().min()), float(t.str.len().median()), int(t.str.len().max())],
            "script_counts": dict(collections.Counter(t.map(script_of)).most_common()),
        })
        sample = df.sample(5, random_state=0)
        out(f"{name} sample (seed 0, redacted, 150 chars)",
            [{"ID": r[id_col], "COMMENT": redact(r[text_col])} for _, r in sample.iterrows()])
    h = xlsx_frame(read_xlsx(raw / "Hindi_500_test data.xlsx")["sheets"][0])
    b = xlsx_frame(read_xlsx(raw / "Bangla_500_test data.xlsx")["sheets"][0])
    hs = set(h["COMMENT"].dropna().astype(str))
    bs = set(b["COMMENT"].dropna().astype(str))
    out("cross-file exact comment overlap (hi ∩ bn)", len(hs & bs))
    out("manifest git blob check", json.loads((ROOT / "aisome2026_test" / "MANIFEST.json").read_text(encoding="utf-8"))["git_blob_check"])


def gwsd() -> None:
    p = ROOT / "gwsd" / "raw" / "GWSD.tsv"
    raw = p.read_bytes()
    try:
        raw.decode("utf-8")
        enc = "utf-8 (strict OK)"
    except UnicodeDecodeError as e:
        enc = f"utf-8 failed: {e}"
    df = pd.read_csv(p, sep="\t", encoding="utf-8", keep_default_na=True)
    out("GWSD encoding", enc)
    out("GWSD shape/columns", {"rows": len(df), "columns": list(df.columns)})
    probs = ["agree", "neutral", "disagree"]
    noprob = df[probs].isna().all(axis=1)
    out("rows without model probabilities (screening items)", int(noprob.sum()))
    out("unique sentences among no-probability rows", int(df.loc[noprob, "sentence"].nunique()))
    out("no-probability rows per round/batch (head)", df.loc[noprob].groupby(["round", "batch"]).size().describe().to_dict())
    out("duplicate sentences among rows WITH probabilities", int(df.loc[~noprob, "sentence"].duplicated().sum()))
    out("guid unique among rows with probabilities", int(df.loc[~noprob, "guid"].nunique()))
    lab = df.loc[~noprob, probs].astype(float).idxmax(axis=1)
    out("argmax label counts (rows with probabilities)", lab.value_counts().to_dict())
    maxp = df.loc[~noprob, probs].astype(float).max(axis=1)
    out("argmax prob quantiles", maxp.quantile([0, .25, .5, .75, 1]).round(3).to_dict())
    out("in_held_out_test counts", df["in_held_out_test"].value_counts(dropna=False).to_dict())
    out("argmax label x held_out", pd.crosstab(lab, df.loc[~noprob, "in_held_out_test"]).to_dict())
    workers = [c for c in df.columns if c.startswith("worker_")]
    votes = collections.Counter()
    for c in workers:
        votes.update(df[c].dropna().astype(str))
    out("raw worker vote values (all 8 columns pooled)", dict(votes.most_common()))
    # majority vote among non-null worker labels
    def maj(r):
        c = collections.Counter(v for v in r if isinstance(v, str))
        if not c:
            return None
        (top, k), *rest = c.most_common()
        return top if not rest or rest[0][1] < k else "tie"
    mv = df.loc[~noprob, workers].apply(maj, axis=1)
    out("worker majority vote counts (rows with probabilities)", mv.value_counts(dropna=False).to_dict())
    out("votes per row (rows with probabilities)", df.loc[~noprob, workers].notna().sum(axis=1).value_counts().to_dict())
    agree_rate = (mv.map({"agrees": "agree", "disagrees": "disagree", "neutral": "neutral"}) == lab).mean()
    out("share where worker majority == model argmax", round(float(agree_rate), 4))
    out("duplicate sentences", int(df["sentence"].duplicated().sum()))
    t = df["sentence"].astype(str)
    out("chars min/median/max", [int(t.str.len().min()), float(t.str.len().median()), int(t.str.len().max())])
    out("script counts", dict(collections.Counter(t.map(script_of))))
    s = df.loc[~noprob].sample(5, random_state=0)
    out("GWSD sample (seed 0)", [{"sentence": redact(r["sentence"]), "argmax": lab[i],
                                  "agree": round(float(r["agree"]), 3), "neutral": round(float(r["neutral"]), 3),
                                  "disagree": round(float(r["disagree"]), 3)} for i, r in s.iterrows()])


def _decode(b: bytes) -> tuple[str, str]:
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return b.decode(enc), enc
        except UnicodeDecodeError:
            continue
    raise AssertionError


def semeval2016_task6() -> None:
    raw = ROOT / "semeval2016_task6" / "raw"
    text, enc = _decode((raw / "semeval2016-task6-trainingdata.txt").read_bytes())
    out("training txt decoded with", enc)
    df = pd.read_csv(io.StringIO(text), sep="\t", dtype=str, keep_default_na=False, quoting=3)
    out("training columns / rows", {"columns": list(df.columns), "rows": len(df)})
    out("rows per target", df["Target"].value_counts().to_dict())
    df["ID_int"] = df["ID"].astype(int)
    clim = df[df["Target"] == "Climate Change is a Real Concern"]
    rng = df[(df["ID_int"] >= 614) & (df["ID_int"] <= 1008)]
    out("climate target check", {
        "climate_rows": len(clim), "id_min": int(clim["ID_int"].min()), "id_max": int(clim["ID_int"].max()),
        "rows_in_614_1008": len(rng),
        "targets_in_614_1008": rng["Target"].value_counts().to_dict(),
        "climate_rows_outside_range": int(((clim["ID_int"] < 614) | (clim["ID_int"] > 1008)).sum()),
    })
    out("climate stance counts (train)", clim["Stance"].value_counts().to_dict())
    out("climate duplicate tweets", int(clim["Tweet"].duplicated().sum()))
    s = clim.sample(5, random_state=0)
    out("climate train sample (seed 0, redacted)", [{"ID": r["ID"], "Stance": r["Stance"], "Tweet": redact(r["Tweet"])} for _, r in s.iterrows()])
    with zipfile.ZipFile(raw / "semeval2016-task6-testdata-gold.zip") as z:
        members = [(i.filename, i.file_size) for i in z.infolist()]
        out("test-gold zip members (not extracted)", members)
        for n, _ in members:
            if n.lower().endswith(".txt") and "subtaska" in n.lower().replace("_", "").replace("-", ""):
                t2, enc2 = _decode(z.read(n))
                g = pd.read_csv(io.StringIO(t2), sep="\t", dtype=str, keep_default_na=False, quoting=3)
                gc = g[g["Target"] == "Climate Change is a Real Concern"]
                out(f"{n}", {"decoded_with": enc2, "rows": len(g), "columns": list(g.columns),
                             "per_target": g["Target"].value_counts().to_dict(),
                             "climate_rows": len(gc), "climate_ids": [gc["ID"].astype(int).min(), gc["ID"].astype(int).max()],
                             "climate_stance": gc["Stance"].value_counts().to_dict()})
    globals()["_semeval_climate_train"] = clim
    globals()["_semeval_climate_test"] = gc


def tweeteval_stance_climate() -> None:
    raw = ROOT / "tweeteval_stance_climate" / "raw"
    mapping = dict(l.split("\t") for l in (raw / "mapping.txt").read_text(encoding="utf-8").strip().splitlines())
    out("mapping.txt", mapping)
    splits = {}
    for sp in ("train", "val", "test"):
        tx = (raw / f"{sp}_text.txt").read_text(encoding="utf-8").splitlines()
        lb = (raw / f"{sp}_labels.txt").read_text(encoding="utf-8").split()
        splits[sp] = (tx, lb)
        out(f"{sp}", {"text_lines": len(tx), "label_lines": len(lb),
                      "labels": dict(collections.Counter(mapping[x] for x in lb))})
    tx, lb = splits["train"]
    out("train sample (first 5 with each label, redacted)", [
        {"label": mapping[l], "text": redact(t)} for t, l in list(zip(tx, lb))[:5]])
    # overlap with official SemEval climate rows (normalise: lowercase, drop @mentions/#SemST/punct/space)
    def norm(s: str) -> str:
        s = s.lower().replace("#semst", "")
        s = re.sub(r"@\w+", "", s)
        return re.sub(r"[^a-z0-9]", "", s)
    if "_semeval_climate_train" in globals():
        tr = set(globals()["_semeval_climate_train"]["Tweet"].map(norm))
        te = set(globals()["_semeval_climate_test"]["Tweet"].map(norm))
        res = {}
        for sp, (t, _) in splits.items():
            n = [norm(x) for x in t]
            res[sp] = {"in_semeval_train": sum(x in tr for x in n), "in_semeval_test_gold": sum(x in te for x in n), "n": len(n)}
        out("overlap with official SemEval climate rows (normalised text)", res)


def dhoroni() -> None:
    ex = ROOT / "dhoroni" / "extracted"
    files = sorted(p.relative_to(ex).as_posix() for p in ex.rglob("*") if p.is_file())
    out("extracted file count", len(files))
    csvs = [f for f in files if f.lower().endswith(".csv")]
    out("csv files", csvs)
    df = pd.read_csv(ex / csvs[0], encoding="utf-8", keep_default_na=False, dtype=str)
    out("dataset.csv shape/columns", {"rows": len(df), "columns": list(df.columns)})
    out("Stance Detection counts", df["Stance Detection"].value_counts().to_dict())
    focus_cc = df["Focus"].str.strip().isin(["Climate Change", "Global Warming"])
    out("Stance within Focus in {Climate Change, Global Warming}", df.loc[focus_cc, "Stance Detection"].value_counts().to_dict())
    txts = {Path(f).name: ex / f for f in files if f.lower().endswith(".txt")}
    empty = [n for n, p in txts.items() if p.stat().st_size == 0]
    out("txt files / empty txt files", {"txt": len(txts), "empty": len(empty)})
    missing = [f for f in df["File"] if f not in txts]
    out("CSV File values missing from extracted txt", len(missing))
    out("labels of empty-text rows", df[df["File"].isin(empty)]["Stance Detection"].value_counts().to_dict())
    sample = df.sample(5, random_state=0)
    rows = []
    for _, r in sample.iterrows():
        body = txts[r["File"]].read_text(encoding="utf-8", errors="replace") if r["File"] in txts else ""
        rows.append({"File": r["File"], "Stance": r["Stance Detection"], "Focus": r["Focus"],
                     "Title": redact(r["Title"], 100), "text_head": redact(body, 150), "script": script_of(body)})
    out("Dhoroni sample (seed 0)", rows)
    scripts = collections.Counter(script_of(p.read_text(encoding="utf-8", errors="replace")[:2000]) for p in txts.values())
    out("script of first 2000 chars, all txt", dict(scripts))


def scrum9() -> None:
    p = ROOT / "scrum9" / "raw" / "SCRum9.csv"
    b = p.read_bytes()
    try:
        b.decode("utf-8"); enc = "utf-8 strict OK"
    except UnicodeDecodeError as e:
        enc = f"utf-8 failed {e}"
    out("encoding", enc)
    df = pd.read_csv(p, encoding="utf-8", dtype=str, keep_default_na=False)
    out("shape/columns", {"rows": len(df), "columns": list(df.columns)})
    out("first row (raw, redacted)", {c: redact(df.iloc[0][c], 120) for c in df.columns})
    lang_col = next((c for c in df.columns if "lang" in c.lower()), None)
    if lang_col:
        out("language counts", df[lang_col].value_counts().to_dict())
    globals()["_scrum"] = (df, lang_col)


def scrum9_labels() -> None:
    df, lang_col = globals()["_scrum"]
    label_cols = [c for c in df.columns if "choice" in c.lower() or "stance" in c.lower() or "label" in c.lower()]
    hi_fc = df.loc[df[lang_col] == "hi", "first_choice"].str.split("|")

    def maj(xs):
        c = collections.Counter(xs).most_common()
        return c[0][0] if len(c) == 1 or c[0][1] > c[1][1] else "tie"

    out("Hindi: annotators per row", hi_fc.map(len).value_counts().to_dict())
    out("Hindi: majority first_choice", hi_fc.map(maj).value_counts().to_dict())
    out("Hindi: unique source tweets", int(df.loc[df[lang_col] == "hi", "source_id"].nunique()))
    out("candidate label columns", label_cols)
    for c in label_cols:
        first = df[c].astype(str).str.split("|")
        out(f"{c}: n annotations per row", first.map(len).value_counts().to_dict())
        flat = collections.Counter(x.strip() for xs in first for x in xs)
        out(f"{c}: pooled values (top 20)", dict(flat.most_common(20)))
    if lang_col:
        hi = df[df[lang_col].str.lower().isin(["hi", "hindi"])]
        out("Hindi rows", len(hi))
        text_cols = [c for c in df.columns if "text" in c.lower() or "tweet" in c.lower()]
        out("Hindi text columns non-empty", {c: int((hi[c].str.strip() != "").sum()) for c in text_cols})
        for c in text_cols:
            out(f"Hindi script of {c}", dict(collections.Counter(hi[c].map(script_of))))
        out("Hindi sample (seed 0, redacted)", [{c: redact(r[c], 120) for c in df.columns} for _, r in hi.sample(min(5, len(hi)), random_state=0).iterrows()])
        globals()["_scrum_hi"] = hi


def stanceosaurus_hindi() -> None:
    raw = ROOT / "stanceosaurus_hindi" / "raw" / "hindi"
    stances, n_text, n_tweets, claims = collections.Counter(), 0, 0, set()
    per_source = collections.Counter()

    def walk(node):
        nonlocal n_text, n_tweets
        n_tweets += 1
        stances[node.get("stance", "")] += 1
        if str(node.get("text", "")).strip():
            n_text += 1
        for ch in node.get("children", []) or []:
            walk(ch)

    for p in sorted(raw.rglob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        for item in data:
            claims.add((item.get("source"), item.get("id")))
            per_source[item.get("source")] += 1
            walk(item["root_tweet"])
    out("Stanceosaurus hindi", {"json_files": len(list(raw.rglob('*.json'))), "claims": len(claims),
                                "root_threads_per_source": dict(per_source), "tweets_total": n_tweets,
                                "tweets_with_text": n_text, "stance_counts": dict(stances.most_common())})
    x = read_xlsx(raw / "Hindi Claims ID.xlsx")
    for s in x["sheets"]:
        df = xlsx_frame(s)
        out(f"Hindi Claims ID.xlsx / {s['name']} ({s['state']})", {"rows": len(df), "columns": list(df.columns)})
        col = next((c for c in df.columns if "claim" in c.lower()), df.columns[-1])
        kw = re.compile(r"जलवायु|ग्लोबल वार्मिंग|तापमान|गर्मी|प्रदूषण|climate|global warming|temperature|heat|"
                        r"pollution|carbon|emission|weather|flood|glacier", re.I)
        hit_mask = df.astype(str).apply(lambda s: s.str.contains(kw)).any(axis=1)
        out("rows matching climate keywords in ANY column (Hindi claim + English translation)",
            [redact(v, 150) for v in df.loc[hit_mask, col]])
        out("claims sample (first 5)", [redact(v, 150) for v in df[col].head(5)])


ORDER = ["aisome2026_test", "gwsd", "semeval2016_task6", "tweeteval_stance_climate", "dhoroni", "scrum9", "scrum9_labels", "stanceosaurus_hindi"]


def main(argv):
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200)
    for name in argv or ORDER:
        print(f"\n================ {name}")
        globals()[name]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
