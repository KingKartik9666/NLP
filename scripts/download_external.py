"""Download external candidate datasets into data/external/<short_name>/raw/.

Run (isolated mode, from anywhere):
    k:\\NLP\\.venv\\Scripts\\python.exe -I k:\\NLP\\scripts\\download_external.py [short_name ...]

Rules this script follows:
- stdlib only (urllib); one function per source; idempotent (an existing file is
  not downloaded again, only re-hashed);
- each file is written to <name>.part, its size is checked against Content-Length,
  and only then renamed into place;
- sha256 (and size) of every raw file goes to data/external/<short>/MANIFEST.json;
- nothing inside a downloaded file is ever executed. The only archive that is
  unpacked (Dhoroni.zip) is checked member by member against path traversal and
  extracted to data/external/dhoroni/extracted/, never into raw/.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(r"k:\NLP\data\external")
UA = {"User-Agent": "dataset-catalogue-script/0.1 (research use)"}
TIMEOUT = 120
MAX_TOTAL_BYTES = 2 * 1024**3  # hard budget across all sources (2 GB)
_downloaded_bytes = 0


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _safe_relpath(rel: str) -> PurePosixPath:
    """Reject absolute paths, drive letters, backslashes and '..' components."""
    p = PurePosixPath(rel)
    if (
        not rel
        or rel.startswith("/")
        or "\\" in rel
        or ":" in rel
        or any(part in ("..", "") for part in p.parts)
        or p.is_absolute()
    ):
        raise ValueError(f"unsafe relative path: {rel!r}")
    return p


def _fetch(url: str, dest: Path) -> None:
    """Download url to dest atomically; skip if dest already exists."""
    global _downloaded_bytes
    if dest.exists():
        print(f"  exists, skip: {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        expected = r.headers.get("Content-Length")
        n = 0
        with part.open("wb") as f:
            while True:
                chunk = r.read(1 << 16)
                if not chunk:
                    break
                n += len(chunk)
                _downloaded_bytes += len(chunk)
                if _downloaded_bytes > MAX_TOTAL_BYTES:
                    raise RuntimeError("2 GB download budget exceeded")
                f.write(chunk)
    if expected is not None and int(expected) != n:
        part.unlink()
        raise IOError(f"size mismatch for {url}: got {n}, Content-Length {expected}")
    os.replace(part, dest)
    print(f"  downloaded {n:,} B -> {dest.name}")


def _manifest(short: str, files: dict[str, str], extra: dict | None = None) -> None:
    """files: relative path under raw/ -> source URL."""
    base = ROOT / short
    raw = base / "raw"
    entries = []
    for rel, url in sorted(files.items()):
        p = raw / Path(*PurePosixPath(rel).parts)
        entries.append(
            {
                "file": "raw/" + rel,
                "url": url,
                "bytes": p.stat().st_size,
                "sha256": _sha256(p),
                "git_blob_sha1": _git_blob_sha1(p),
            }
        )
    doc = {
        "source": short,
        "manifest_written_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "files": entries,
    }
    if extra:
        doc.update(extra)
    (base / "MANIFEST.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  manifest: {len(entries)} files")


def _get_json(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=TIMEOUT) as r:
        return json.load(r)


def _download_all(short: str, files: dict[str, str]) -> Path:
    raw = ROOT / short / "raw"
    for rel, url in files.items():
        _fetch(url, raw / Path(*_safe_relpath(rel).parts))
    return raw


# --------------------------------------------------------------------------- sources


def aisome2026_test() -> None:
    """Organiser-posted AISoMe 2026 test inputs (treysarkar/AISOME-FIRE-2026)."""
    base = "https://raw.githubusercontent.com/treysarkar/AISOME-FIRE-2026/main/"
    names = ["Hindi_500_test data.xlsx", "Bangla_500_test data.xlsx"]
    files = {n: base + urllib.parse.quote(n) for n in names}
    _download_all("aisome2026_test", files)
    expected_blob = {  # from GitHub tree API, same in Chandra-Prashant/cross-lingual-stance-detection
        "Hindi_500_test data.xlsx": "8204551fd4b28202fc9385dbd95ef363c18c7fc5",
        "Bangla_500_test data.xlsx": "cda20ce9d77fb3f8ef75e5e1f51038249dfb6b6c",
    }
    check = {}
    for n, sha in expected_blob.items():
        got = _git_blob_sha1(ROOT / "aisome2026_test" / "raw" / n)
        check[n] = {"expected_git_blob_sha1": sha, "match": got == sha}
    _manifest("aisome2026_test", files, {"git_blob_check": check})


def gwsd() -> None:
    """GWSD (Luo, Card & Jurafsky 2020): the dataset TSV and the README only, no code."""
    base = "https://raw.githubusercontent.com/yiweiluo/GWStance/master/"
    files = {"GWSD.tsv": base + "GWSD.tsv", "README.md": base + "README.md"}
    _download_all("gwsd", files)
    _manifest("gwsd", files)


def semeval2016_task6() -> None:
    """Official SemEval-2016 Task 6 files from the task site."""
    base = "https://alt.qcri.org/semeval2016/task6/data/uploads/"
    names = [
        "semeval2016-task6-trainingdata.txt",
        "semeval2016-task6-trainingdata-readme.txt",
        "semeval2016-task6-testdata-gold.zip",
    ]
    files = {n: base + n for n in names}
    _download_all("semeval2016_task6", files)
    _manifest("semeval2016_task6", files, {"note": "testdata-gold.zip is read in memory only, never extracted"})


def tweeteval_stance_climate() -> None:
    """TweetEval re-split of the SemEval-2016 climate target (cardiffnlp/tweeteval GitHub)."""
    base = "https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/"
    files = {}
    for split in ("train", "val", "test"):
        for kind in ("text", "labels"):
            n = f"{split}_{kind}.txt"
            files[n] = base + "datasets/stance/climate/" + n
    files["mapping.txt"] = base + "datasets/stance/mapping.txt"
    files["README.md"] = base + "README.md"
    _download_all("tweeteval_stance_climate", files)
    _manifest("tweeteval_stance_climate", files)


def dhoroni() -> None:
    """Dhoroni (Wasi et al. 2024), Zenodo record 13695110, MIT."""
    url = "https://zenodo.org/records/13695110/files/Dhoroni.zip?download=1"
    files = {"Dhoroni.zip": url}
    raw = _download_all("dhoroni", files)
    zpath = raw / "Dhoroni.zip"
    md5 = _md5(zpath)
    expected_md5 = "d1a3a79fb3aebb3789e2615928e59348"
    if md5 != expected_md5:
        raise IOError(f"Dhoroni.zip md5 {md5} != Zenodo {expected_md5}")
    out = ROOT / "dhoroni" / "extracted"
    out_resolved = out.resolve()
    n_members = 0
    with zipfile.ZipFile(zpath) as z:
        infos = z.infolist()
        for info in infos:  # validate every name before writing anything
            rel = _safe_relpath(info.filename.rstrip("/")) if info.filename.rstrip("/") else None
            if rel is None:
                raise ValueError(f"empty member name in zip: {info.filename!r}")
            target = (out / Path(*rel.parts)).resolve()
            if out_resolved not in target.parents and target != out_resolved:
                raise ValueError(f"member escapes target dir: {info.filename!r}")
        if not (out / ".extracted_ok").exists():
            for info in infos:
                rel = _safe_relpath(info.filename.rstrip("/"))
                target = out / Path(*rel.parts)
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, target.open("wb") as dst:
                    dst.write(src.read())
                n_members += 1
            (out / ".extracted_ok").write_text("ok", encoding="utf-8")
            print(f"  extracted {n_members} files -> {out}")
        else:
            print("  already extracted, skip")
    _manifest("dhoroni", files, {"zip_md5": md5, "zip_md5_expected_zenodo": expected_md5,
                                 "zip_members": len(infos)})


def scrum9() -> None:
    """SCRum-9 (Li et al. 2025), Zenodo record 18167949, CC BY 4.0."""
    url = "https://zenodo.org/records/18167949/files/SCRum9.csv?download=1"
    files = {"SCRum9.csv": url}
    _download_all("scrum9", files)
    _manifest("scrum9", files)


def stanceosaurus_hindi() -> None:
    """Stanceosaurus hindi/ folder only (label JSONs + claims xlsx). No .py files fetched."""
    tree = _get_json("https://api.github.com/repos/JonathanQZheng/Stanceosaurus/git/trees/main?recursive=1")
    if tree.get("truncated"):
        raise RuntimeError("GitHub tree listing truncated")
    base = "https://raw.githubusercontent.com/JonathanQZheng/Stanceosaurus/main/"
    files = {}
    for item in tree["tree"]:
        p = item["path"]
        if item["type"] == "blob" and (p.startswith("hindi/") or p == "README.md"):
            if p.lower().endswith((".py", ".sh", ".ipynb", ".exe", ".bat")):
                continue
            _safe_relpath(p)
            files[p] = base + urllib.parse.quote(p)
    _download_all("stanceosaurus_hindi", files)
    _manifest("stanceosaurus_hindi", files)


SOURCES = {
    f.__name__: f
    for f in (aisome2026_test, gwsd, semeval2016_task6, tweeteval_stance_climate, dhoroni, scrum9, stanceosaurus_hindi)
}


def main(argv: list[str]) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    wanted = argv or list(SOURCES)
    for name in wanted:
        print(f"[{name}]")
        SOURCES[name]()
    print(f"bytes downloaded this run: {_downloaded_bytes:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
