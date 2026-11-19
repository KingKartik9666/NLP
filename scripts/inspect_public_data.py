"""Inspect the real contents of three public datasets considered for the Indic climate-stance project.

Reproduces every number in docs/research/2026-11-17-public-data-inspection.md.

Datasets
  1. ciol-research/Dhoroni (HF) + Zenodo record 13695110 + arXiv 2410.17225
  2. cardiffnlp/tweet_eval, config stance_climate
  3. coild-aikosh/Climate (gated on the Hub; inspected anonymously, metadata only)

Rules followed here
  * Standard library (urllib, zipfile, zlib, json, re) + pandas only. No model code, no training.
  * Nothing is written to disk. Everything goes to stdout; redirect it if you want a log.
  * Minimal download: dataset.csv (~0.5 MB) is read into memory because label counts need every row;
    the two zip archives are NOT downloaded, only their central directories are read with HTTP Range
    requests. coild-aikosh/Climate is gated, so only anonymous Hub API metadata is read (no token used).

Run:  k:\\NLP\\.venv\\Scripts\\python.exe -I k:\\NLP\\scripts\\inspect_public_data.py
"""
from __future__ import annotations

import html
import io
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from typing import Any

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

UA = {"User-Agent": "dataset-inspection-script/0.1 (stdlib urllib)"}
DS = "https://datasets-server.huggingface.co"
HUB = "https://huggingface.co"
TIMEOUT = 90

BYTES_FETCHED = {"total": 0}


# --------------------------------------------------------------------------- http helpers
def _open(url: str, headers: dict[str, str] | None = None):
    req = urllib.request.Request(url, headers={**UA, **(headers or {})})
    return urllib.request.urlopen(req, timeout=TIMEOUT)


def get_bytes(url: str, headers: dict[str, str] | None = None) -> tuple[int, bytes]:
    """Return (status, body). HTTP errors are returned, not raised, so gated/401 answers are reported."""
    try:
        with _open(url, headers) as r:
            body = r.read()
            BYTES_FETCHED["total"] += len(body)
            return r.status, body
    except urllib.error.HTTPError as e:
        body = e.read()
        BYTES_FETCHED["total"] += len(body)
        return e.code, body


def get_json(url: str) -> tuple[int, Any]:
    status, body = get_bytes(url)
    try:
        return status, json.loads(body.decode("utf-8"))
    except json.JSONDecodeError:
        return status, {"_raw": body.decode("utf-8", "replace")[:500]}


def get_text(url: str) -> tuple[int, str]:
    status, body = get_bytes(url)
    return status, body.decode("utf-8", "replace")


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file using HTTP Range requests.

    zipfile.ZipFile only needs seek/tell/read; with this object it reads the end-of-central-directory
    record and the central directory (about 246 KB for the Dhoroni archives) instead of the whole archive.
    The 1-byte size probe in __init__ is not counted in `requests`, `bytes_read` or BYTES_FETCHED.
    """

    def __init__(self, url: str) -> None:
        super().__init__()
        self.url = url
        self.pos = 0
        self.requests = 0
        self.bytes_read = 0
        with _open(url, {"Range": "bytes=0-0"}) as r:
            if r.status != 206:
                raise RuntimeError(f"server ignored Range for {url} (status {r.status})")
            content_range = r.headers["Content-Range"]  # "bytes 0-0/<size>"
            r.read()
        self.size = int(content_range.rsplit("/", 1)[1])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if n is None or n < 0 else min(self.size - 1, self.pos + n - 1)
        with _open(self.url, {"Range": f"bytes={self.pos}-{end}"}) as r:
            data = r.read()
        self.requests += 1
        self.bytes_read += len(data)
        BYTES_FETCHED["total"] += len(data)
        self.pos += len(data)
        return data

    def readinto(self, b) -> int:  # type: ignore[override]
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def section(title: str) -> None:
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def show(key: str, value: Any) -> None:
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False)
    print(f"{key}: {value}")


def strip_html(page: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", page)))


# --------------------------------------------------------------------------- 1. Dhoroni
def inspect_dhoroni() -> None:
    repo = "ciol-research/Dhoroni"
    q = urllib.parse.quote(repo, safe="")
    section("1. ciol-research/Dhoroni")

    # Hub metadata + licence on the card
    _, meta = get_json(f"{HUB}/api/datasets/{repo}")
    show("hub.url", f"{HUB}/datasets/{repo}")
    show("hub.sha", meta.get("sha"))
    show("hub.gated", meta.get("gated"))
    show("hub.cardData.license", meta.get("cardData", {}).get("license"))
    show("hub.cardData.language", meta.get("cardData", {}).get("language"))
    _, tree = get_json(f"{HUB}/api/datasets/{repo}/tree/main")
    show("hub.files", {f["path"]: f["size"] for f in tree if f["type"] == "file"})

    # Dataset viewer (what /splits, /first-rows, /size, /statistics actually expose)
    _, splits = get_json(f"{DS}/splits?dataset={q}")
    show("viewer.splits", [(s["config"], s["split"]) for s in splits.get("splits", [])])
    _, info = get_json(f"{DS}/info?dataset={q}")
    cfg = info["dataset_info"]["default"]
    show("viewer.builder_name", cfg["builder_name"])
    show("viewer.source_files", list(cfg.get("download_checksums", {}).keys()))
    _, fr = get_json(f"{DS}/first-rows?dataset={q}&config=default&split=train")
    show("viewer.first_rows.features", [f["name"] for f in fr["features"]])
    _, size = get_json(f"{DS}/size?dataset={q}")
    show("viewer.size.num_rows", size["size"]["dataset"]["num_rows"])
    show("viewer.size.num_columns", size["size"]["configs"][0]["num_columns"])
    _, st = get_json(f"{DS}/statistics?dataset={q}&config=default&split=train")
    for col in st["statistics"]:
        cs = col["column_statistics"]
        show(f"viewer.statistics[{col['column_name']}]",
             {k: cs[k] for k in ("min", "max", "mean", "median", "std") if k in cs})

    # dataset.csv: the actual annotation table (viewer does not expose it). Needed in full for counts.
    csv_url = f"{HUB}/datasets/{repo}/resolve/main/dataset.csv"
    status, raw_csv = get_bytes(csv_url)
    show("csv.url", csv_url)
    show("csv.http_status", status)
    show("csv.bytes", len(raw_csv))
    csv_crc = zlib.crc32(raw_csv) & 0xFFFFFFFF
    show("csv.crc32", f"{csv_crc:08x}")
    df = pd.read_csv(io.BytesIO(raw_csv), encoding="utf-8")  # skip_blank_lines=True by default
    show("csv.columns", list(df.columns))
    show("csv.rows", len(df))
    show("csv.nan_per_column", {c: int(n) for c, n in df.isna().sum().items()})
    # pandas reads the literal string "N/A" as NaN by default; re-read raw strings to tell them apart
    raw = pd.read_csv(io.BytesIO(raw_csv), encoding="utf-8", keep_default_na=False, dtype=str)
    show("csv.raw_string_counts['N/A' | '' ] per column",
         {c: {"N/A": int((raw[c] == "N/A").sum()), "empty": int((raw[c].str.strip() == "").sum())}
          for c in raw.columns if ((raw[c] == "N/A") | (raw[c].str.strip() == "")).any()})
    show("csv.duplicate_File_values", int(df["File"].duplicated().sum()))
    show("csv.duplicate_Title_values", int(df["Title"].duplicated().sum()))
    stance_cols = [c for c in df.columns if "stance" in c.lower()]
    show("csv.columns_containing_'stance'", stance_cols)
    for c in df.columns:
        if c in ("dates", "Title", "File"):
            continue
        vc = df[c].value_counts(dropna=False)
        show(f"csv.value_counts[{c}] (n_unique={df[c].nunique(dropna=False)})",
             {str(k): int(v) for k, v in vc.head(25).items()})

    stance = "Stance Detection"
    # Crosstab stance x focus: does "Positive" mean "climate change is a serious concern"?
    focus_top = df["Focus"].value_counts().head(12).index
    ct = pd.crosstab(df["Focus"].where(df["Focus"].isin(focus_top), "(other)"), df[stance], dropna=False)
    print("csv.crosstab[Focus (top 12 + other) x Stance Detection]:")
    print(ct.to_string())
    climate_mask = df["Focus"].astype(str).str.contains(r"climate|global warming", case=False, regex=True)
    show("csv.rows_with_Focus_matching_climate|global_warming", int(climate_mask.sum()))
    show("csv.stance_counts_within_climate_focus",
         {str(k): int(v) for k, v in df.loc[climate_mask, stance].value_counts(dropna=False).items()})

    # Article-length proxy from the CSV titles only (texts live in the zip; viewer stats above cover them)
    show("csv.title_len_chars.median", float(df["Title"].astype(str).str.len().median()))

    # Example rows (titles + labels only, for illustration; third-party, MIT)
    ex = df.groupby(stance, dropna=False).head(1)
    ex = pd.concat([ex, df.drop(ex.index).head(5 - len(ex))]) if len(ex) < 5 else ex.head(5)
    print("csv.examples (third-party, MIT, source dataset.csv):")
    for _, r in ex[["File", "Title", stance, "Focus", "Location"]].iterrows():
        print("  ", json.dumps(r.to_dict(), ensure_ascii=False))

    # Zip archives: central directory only
    hf_zip_url = f"{HUB}/datasets/{repo}/resolve/main/dataset_files.zip"
    zen_zip_url = "https://zenodo.org/api/records/13695110/files/Dhoroni.zip/content"
    csv_files = set(df["File"].astype(str))
    for label, url in (("hf_zip", hf_zip_url), ("zenodo_zip", zen_zip_url)):
        rf = HttpRangeFile(url)
        with zipfile.ZipFile(rf) as zf:
            infos = zf.infolist()
            names = [i.filename for i in infos]
            txt = [n for n in names if n.lower().endswith(".txt")]
            csvs = [i for i in infos if i.filename.lower().endswith(".csv")]
            dirs = sorted({n.rsplit("/", 1)[0] for n in names if "/" in n})
            base_txt = {n.rsplit("/", 1)[-1] for n in txt}
            show(f"{label}.url", url)
            show(f"{label}.archive_bytes", rf.size)
            show(f"{label}.entries", len(names))
            show(f"{label}.txt_entries", len(txt))
            show(f"{label}.other_entries", [n for n in names if not n.lower().endswith(".txt")][:20])
            show(f"{label}.directories", dirs[:10])
            txt_sizes = pd.Series([i.file_size for i in infos if i.filename.lower().endswith(".txt")])
            show(f"{label}.txt_zero_byte_files", int((txt_sizes == 0).sum()))
            empty = {i.filename.rsplit("/", 1)[-1] for i in infos
                     if i.filename.lower().endswith(".txt") and i.file_size == 0}
            show(f"{label}.zero_byte_files_stance_labels",
                 {str(k): int(v) for k, v in df.loc[df["File"].isin(empty), stance].value_counts().items()})
            show(f"{label}.txt_uncompressed_bytes_per_file",
                 {"min": int(txt_sizes.min()), "median": float(txt_sizes.median()), "max": int(txt_sizes.max())})
            show(f"{label}.csv_File_values_missing_from_zip", len(csv_files - base_txt))
            show(f"{label}.zip_txt_not_in_csv", len(base_txt - csv_files))
            for ci in csvs:
                show(f"{label}.member[{ci.filename}]",
                     {"uncompressed_bytes": ci.file_size, "crc32": f"{ci.CRC:08x}",
                      "crc_equals_hf_dataset_csv": ci.CRC == csv_crc})
            show(f"{label}.range_requests", rf.requests)
            show(f"{label}.range_bytes_read", rf.bytes_read)

    # Zenodo record metadata + licence
    _, zen = get_json("https://zenodo.org/api/records/13695110")
    show("zenodo.url", "https://zenodo.org/api/records/13695110")
    show("zenodo.title", zen["metadata"]["title"])
    show("zenodo.license", zen["metadata"].get("license"))
    show("zenodo.access_right", zen["metadata"].get("access_right"))
    show("zenodo.publication_date", zen["metadata"].get("publication_date"))
    show("zenodo.files", [(f["key"], f["size"], f["checksum"]) for f in zen["files"]])

    # arXiv: paper licence (the paper, not the data) and the paper's own stance counts
    _, abs_page = get_text("https://arxiv.org/abs/2410.17225")
    m = re.search(r'href="(https?://creativecommons\.org/licenses/[^"]+|[^"]*nonexclusive[^"]*)"', abs_page)
    show("arxiv.abs.paper_license_link", m.group(1) if m else "not found")
    status, page = get_text("https://arxiv.org/html/2410.17225")
    show("arxiv.html.status", status)
    txt = strip_html(page)
    m = re.search(r"(majority being positive \((?P<pos>[\d,]+)\) and neutral \((?P<neu>[\d,]+)\).{0,80}?"
                  r"Negative stances accounted for (?P<neg>[\d,]+) instances, while (?P<prob>[\d,]+) were "
                  r"identified as problematic)", txt)
    if m:
        paper = {k: int(m.group(k).replace(",", "")) for k in ("pos", "neu", "neg", "prob")}
        show("arxiv.paper_stance_counts", paper)
        show("arxiv.paper_stance_total", sum(paper.values()))
    else:
        show("arxiv.paper_stance_counts", "pattern not found")
    m = re.search(r"Stance detection in this context refers to[^.]+\.", txt)
    show("arxiv.stance_definition", m.group(0) if m else "not found")
    m = re.search(r"Data related to this work is publicly available.{0,200}?MIT license\.", txt)
    show("arxiv.data_availability", m.group(0) if m else "not found")
    show("arxiv.mentions_kappa_or_inter_annotator", bool(re.search(r"kappa|inter-annotator|inter annotator", txt, re.I)))
    m = re.search(r"Each sample was independently annotated[^.]+\.[^.]+\.", txt)
    show("arxiv.annotation_procedure", m.group(0) if m else "not found")


# --------------------------------------------------------------------------- 2. tweet_eval stance_climate
def inspect_tweet_eval() -> None:
    repo, config = "cardiffnlp/tweet_eval", "stance_climate"
    q = urllib.parse.quote(repo, safe="")
    section("2. cardiffnlp/tweet_eval / stance_climate")
    _, meta = get_json(f"{HUB}/api/datasets/{repo}")
    show("hub.url", f"{HUB}/datasets/{repo}")
    show("hub.sha", meta.get("sha"))
    show("hub.gated", meta.get("gated"))
    show("hub.cardData.license", meta.get("cardData", {}).get("license"))
    show("hub.cardData.language", meta.get("cardData", {}).get("language"))

    _, info = get_json(f"{DS}/info?dataset={q}&config={config}")
    feats = info["dataset_info"]["features"]
    names = feats["label"]["names"]
    show("viewer.features", list(feats.keys()))
    show("viewer.label_id_to_name", dict(enumerate(names)))
    _, size = get_json(f"{DS}/size?dataset={q}&config={config}")
    show("viewer.size.rows_per_split", {s["split"]: s["num_rows"] for s in size["size"]["splits"]})
    show("viewer.size.total_rows", size["size"]["config"]["num_rows"])
    totals: dict[str, int] = {n: 0 for n in names}
    for split in ("train", "validation", "test"):
        _, st = get_json(f"{DS}/statistics?dataset={q}&config={config}&split={split}")
        for col in st["statistics"]:
            cs = col["column_statistics"]
            if col["column_name"] == "label":
                freq = cs["frequencies"]
                for k, v in freq.items():
                    totals[k] += v
                show(f"viewer.statistics[{split}].label",
                     {"n": st["num_examples"], "frequencies": freq, "no_label_count": cs.get("no_label_count")})
            else:
                show(f"viewer.statistics[{split}].text_chars",
                     {k: cs[k] for k in ("min", "max", "mean", "median")})
    show("viewer.label_totals_all_splits", totals)

    _, fr = get_json(f"{DS}/first-rows?dataset={q}&config={config}&split=train")
    rows = [r["row"] for r in fr["rows"]]
    show("viewer.first_rows.n", len(rows))
    show("viewer.first_rows.containing_#SemST", sum("#SemST" in r["text"] for r in rows))
    show("viewer.first_rows.label_counts", {names[k]: sum(r["label"] == k for r in rows) for k in range(len(names))})
    picked: list[dict] = []
    for lid in range(len(names)):
        picked += [r for r in rows if r["label"] == lid][:1]
    picked += [r for r in rows if r not in picked][: 5 - len(picked)]
    print("viewer.examples (third-party tweets, licence unknown per card, source /first-rows train):")
    for r in picked[:5]:
        print("  ", json.dumps({"label": names[r["label"]], "text": r["text"]}, ensure_ascii=False))

    # Licence / terms text actually present in the README
    status, readme = get_text(f"{HUB}/datasets/{repo}/raw/main/README.md")
    show("readme.status", status)
    m = re.search(r"#+\s*Licensing Information\s*\n(.*?)(?=\n#+\s)", readme, re.S)
    lic_block = [ln.strip() for ln in (m.group(1) if m else "").splitlines() if ln.strip()]
    show("readme.licensing_information_section", lic_block if lic_block else "section not found")
    semeval_lines = [ln.strip() for ln in readme.splitlines()
                     if re.search(r"SemEval-2016|mohammad", ln, re.I)]
    show("readme.lines_linking_stance_to_semeval2016", semeval_lines[:10])

    # SemEval-2016 Task 6 target wording (source of the stance data)
    status, page = get_text("https://alt.qcri.org/semeval2016/task6/")
    show("semeval2016_task6.status", status)
    t = strip_html(page) if status == 200 else ""
    m = re.search(r"Climate Change is a Real Concern", t, re.I)
    show("semeval2016_task6.target_string_found", m.group(0) if m else "not found")


# --------------------------------------------------------------------------- 3. coild-aikosh/Climate
def inspect_coild() -> None:
    repo = "coild-aikosh/Climate"
    q = urllib.parse.quote(repo, safe="")
    section("3. coild-aikosh/Climate (anonymous, no token)")
    _, meta = get_json(f"{HUB}/api/datasets/{repo}")
    card = meta.get("cardData", {})
    show("hub.url", f"{HUB}/datasets/{repo}")
    show("hub.sha", meta.get("sha"))
    show("hub.gated", meta.get("gated"))
    show("hub.lastModified", meta.get("lastModified"))
    show("hub.cardData.license", card.get("license"))
    show("hub.cardData.language", card.get("language"))
    show("hub.cardData.task_categories", card.get("task_categories"))
    show("hub.size_category_tag", [t for t in meta.get("tags", []) if t.startswith("size_categories")])
    show("hub.description_snippet", (meta.get("description") or "").strip()[:600])
    _, tree = get_json(f"{HUB}/api/datasets/{repo}/tree/main?recursive=true")
    files = {f["path"]: f["size"] for f in tree if f["type"] == "file"}
    show("hub.files_bytes", files)
    txt_bytes = {p: s for p, s in files.items() if p.endswith(".txt")}
    show("hub.txt_files", len(txt_bytes))
    show("hub.txt_total_bytes", sum(txt_bytes.values()))
    status, body = get_json(f"{DS}/splits?dataset={q}")
    show("viewer.splits.status", status)
    show("viewer.splits.body", body)
    status, body = get_text(f"{HUB}/datasets/{repo}/raw/main/README.md")
    show("readme.status", status)
    show("readme.body_head", body[:200])
    first_txt = next(iter(txt_bytes), None)
    if first_txt:
        status, body = get_bytes(f"{HUB}/datasets/{repo}/resolve/main/{urllib.parse.quote(first_txt)}",
                                 {"Range": "bytes=0-199"})
        show(f"file_probe[{first_txt}].status", status)
        show(f"file_probe[{first_txt}].body_head", body[:200].decode("utf-8", "replace") if status >= 400 else
             f"<{len(body)} bytes, content not printed>")


def main() -> None:
    inspect_dhoroni()
    inspect_tweet_eval()
    inspect_coild()
    section("network")
    show("total_bytes_received", BYTES_FETCHED["total"])


if __name__ == "__main__":
    main()
