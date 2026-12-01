"""Build dist/cloud_bundle_<YYYYMMDD>.zip for the Colab runner (colab/train_qlora_colab.py).

    python -X utf8 scripts/make_cloud_bundle.py                    # code, configs, train/dev splits
    python -X utf8 scripts/make_cloud_bundle.py --with-dhoroni     # + data/processed/dev_dhoroni_bn.csv
    python -X utf8 scripts/make_cloud_bundle.py --with-synthetic   # + data/synthetic/synth_{hi,bn}.csv

The zip holds ONLY: src/stance/**/*.py (no __pycache__), configs/default.yaml, configs/llm/*.yaml,
data/processed/{train,train_hi,train_bn,dev,dev_hi,dev_bn}.csv, the optional files above,
colab/train_qlora_colab.py, and MANIFEST.json (sha256 + size per file, git commit and the bundled
files that differ from it, a summary of each LLM config: model, revision, dtype, synthetic files).
The Dhoroni slice is bundled only with --with-dhoroni. A synthetic TRAIN-only file is bundled with
--with-synthetic (both) or whenever a bundled config lists it in synthetic_files (e.g.
configs/llm/qwen3_8b_qlora_en_hi_bn_synth.yaml), so every bundled config can run; a config naming
any other file there is refused (only data/synthetic/synth_{hi,bn}.csv are allowed).

Every path is checked twice BEFORE anything is written, and one refusal aborts the build:
  1. the Colab runner's check_file (its allowlist and its holdout / held-out / test* / test_inputs /
     AISoMe / gold refusals; the runner repeats the same check on Colab before extracting);
  2. the Kaggle runner's rules (kaggle/train_qlora_kaggle.py): its forbidden words and 'test' file-name
     prefix for every file, and its full allowlist (check_file) for every file both runners share.
The finished zip is then extracted to a temporary directory with the runner's own extract_bundle
(entry checks + sha256 against the manifest) before it is moved into place.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
COLAB_RUNNER = "colab/train_qlora_colab.py"
KAGGLE_RUNNER = "kaggle/train_qlora_kaggle.py"
PACKAGE_DIR = "src/stance"
BASE_CONFIG = "configs/default.yaml"
LLM_CONFIG_DIR = "configs/llm"
CORE_DATA = tuple(f"data/processed/{name}.csv" for name in ("train", "train_hi", "train_bn", "dev", "dev_hi", "dev_bn"))
DHORONI = "data/processed/dev_dhoroni_bn.csv"
SYNTHETIC = ("data/synthetic/synth_hi.csv", "data/synthetic/synth_bn.csv")
COLAB_ONLY_PREFIXES = ("colab/", "data/synthetic/")  # not part of the Kaggle upload layout
CONFIG_SUMMARY_KEYS = ("kind", "model_name", "revision", "compute_dtype", "eval_dhoroni", "synthetic_files")
DEFAULT_OUT_DIR = "dist"


@lru_cache(maxsize=None)
def _load(rel: str):
    path = ROOT / rel
    spec = importlib.util.spec_from_file_location(f"bundle_rules_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def colab_rules():
    return _load(COLAB_RUNNER)


def kaggle_rules():
    return _load(KAGGLE_RUNNER)


def check_bundle_file(rel: str) -> None:
    """PermissionError unless `rel` passes the Colab runner's check AND the Kaggle runner's rules."""
    colab, kaggle = colab_rules(), kaggle_rules()
    colab.check_file(rel)
    lowered = rel.lower()
    if any(word in lowered for word in kaggle.FORBIDDEN_IN_PATH) or \
            lowered.rsplit("/", 1)[-1].startswith(kaggle.FORBIDDEN_NAME_PREFIX):
        raise PermissionError(f"{rel}: refused by the Kaggle runner's holdout/test/AISoMe rules")
    if not rel.startswith(COLAB_ONLY_PREFIXES):
        kaggle.check_file(rel)


def _config_synthetic(root: Path, rel: str) -> list[str]:
    """The synthetic_files a config YAML lists, as POSIX paths ([] if none)."""
    raw = yaml.safe_load((Path(root) / rel).read_text(encoding="utf-8")) or {}
    listed = raw.get("synthetic_files") or []
    if not isinstance(listed, list):
        raise ValueError(f"{rel}: synthetic_files must be a list, got {listed!r}")
    return [str(p).replace("\\", "/").removeprefix("./") for p in listed]


def synthetic_named(root: Path, config_rels: list[str]) -> dict[str, list[str]]:
    """{synthetic file: [bundled configs that list it]}; PermissionError for a file not in SYNTHETIC."""
    named: dict[str, list[str]] = {}
    for rel in config_rels:
        for path in _config_synthetic(root, rel):
            if path not in SYNTHETIC:
                raise PermissionError(f"{rel} lists synthetic file {path}; only {list(SYNTHETIC)} may be bundled")
            named.setdefault(path, []).append(rel)
    return named


def collect(root: Path, *, with_dhoroni: bool, with_synthetic: bool) -> list[str]:
    """Bundle paths (POSIX, relative to `root`); every one exists, is a regular file and passes check_bundle_file.

    Synthetic files: all of SYNTHETIC with `with_synthetic`, else those a bundled config lists.
    """
    root = Path(root)
    package = root / PACKAGE_DIR
    if not (package / "__init__.py").is_file():
        raise SystemExit(f"{package} is not the stance package")
    rels = [p.relative_to(root).as_posix() for p in sorted(package.rglob("*.py"))
            if "__pycache__" not in p.relative_to(root).parts]
    rels.append(BASE_CONFIG)
    configs = [p.relative_to(root).as_posix() for p in sorted((root / LLM_CONFIG_DIR).glob("*.yaml"))]
    for rel in configs:  # judge the config's own path before reading it
        check_bundle_file(rel)
    rels += configs
    rels += list(CORE_DATA)
    if with_dhoroni:
        rels.append(DHORONI)
    named = synthetic_named(root, configs)
    rels += [path for path in SYNTHETIC if with_synthetic or path in named]
    rels.append(COLAB_RUNNER)
    for rel in rels:
        check_bundle_file(rel)
        path = root / rel
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"{rel}: missing or not a regular file under {root}")
    return rels


def git_state(root: Path, rels: list[str]) -> tuple[str | None, list[str], list[str]]:
    """(HEAD commit or None outside a git work tree, bundled files that differ from HEAD, gitignored bundled files)."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True,
                              encoding="utf-8").stdout

    try:
        top = Path(git("rev-parse", "--show-toplevel").strip())
        if top.resolve() != Path(root).resolve():
            return None, [], []
        commit = git("rev-parse", "HEAD").strip()
        status = git("status", "--porcelain", "--untracked-files=all", "--ignored", "--", *rels)
    except (OSError, subprocess.CalledProcessError):
        return None, [], []
    dirty, ignored = [], []
    for line in status.splitlines():
        if len(line) > 3:
            (ignored if line.startswith("!!") else dirty).append(line[3:].strip().strip('"'))
    return commit, sorted(dirty), sorted(ignored)


def config_summaries(root: Path, rels: list[str]) -> dict[str, dict]:
    out = {}
    for rel in rels:
        if rel.startswith(LLM_CONFIG_DIR + "/"):
            raw = yaml.safe_load((Path(root) / rel).read_text(encoding="utf-8")) or {}
            out[rel] = {key: raw.get(key) for key in CONFIG_SUMMARY_KEYS if key in raw}
    return out


def build_manifest(root: Path, rels: list[str], options: dict) -> dict:
    colab = colab_rules()
    commit, dirty, ignored = git_state(root, rels)
    return {
        "format": colab.MANIFEST_FORMAT,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty_files": dirty,      # bundled files with uncommitted changes (pinned only by sha256 below)
        "git_ignored_files": ignored,  # bundled files git does not track (pinned only by sha256 below)
        "options": options,
        "synthetic_named_by_configs": synthetic_named(root, [r for r in rels if r.startswith(LLM_CONFIG_DIR + "/")]),
        "llm_configs": config_summaries(root, rels),
        "files": {rel: {"sha256": colab.sha256_file(Path(root) / rel), "bytes": (Path(root) / rel).stat().st_size}
                  for rel in rels},
    }


def warnings_for(manifest: dict, *, with_dhoroni: bool, with_synthetic: bool) -> list[str]:
    out = []
    for rel, summary in manifest["llm_configs"].items():
        if summary.get("eval_dhoroni") and not with_dhoroni:
            out.append(f"{rel} scores the Dhoroni slice: without --with-dhoroni the runner skips it (warning on Colab)")
        absent = [p for p in summary.get("synthetic_files") or [] if str(p).replace("\\", "/") not in manifest["files"]]
        if absent:
            out.append(f"{rel} trains on {absent}, which are not bundled: the runner refuses this config")
    return out


def write_bundle(root: Path, rels: list[str], manifest: dict, out: Path) -> None:
    """Write the zip to a temporary file, verify it with the runner's extract_bundle, then move it to `out`."""
    colab = colab_rules()
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".cloud_bundle_", suffix=".zip", dir=out.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for rel in rels:
                zf.write(Path(root) / rel, arcname=rel)
            zf.writestr(colab.MANIFEST_NAME, json.dumps(manifest, indent=2))
        with tempfile.TemporaryDirectory() as scratch:
            colab.extract_bundle(tmp, Path(scratch) / "bundle")
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--with-dhoroni", action="store_true", help=f"also bundle {DHORONI} (reporting slice)")
    p.add_argument("--with-synthetic", action="store_true", help="also bundle data/synthetic/synth_{hi,bn}.csv")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="output folder (relative to --root)")
    p.add_argument("--name", help="zip file name (default cloud_bundle_<YYYYMMDD>.zip)")
    p.add_argument("--overwrite", action="store_true", help="replace an existing zip of the same name")
    p.add_argument("--root", default=str(ROOT), help="project root to bundle (tests use a temporary copy)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(args.root).resolve()
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else root / args.out_dir
    out = out_dir / (args.name or f"cloud_bundle_{date.today():%Y%m%d}.zip")
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists: pass --overwrite or --name")
    options = {"with_dhoroni": args.with_dhoroni, "with_synthetic": args.with_synthetic}
    rels = collect(root, with_dhoroni=args.with_dhoroni, with_synthetic=args.with_synthetic)
    manifest = build_manifest(root, rels, options)
    write_bundle(root, rels, manifest, out)
    if out_dir == root / DEFAULT_OUT_DIR and not (out_dir / ".gitignore").exists():
        (out_dir / ".gitignore").write_text("# cloud bundles hold gitignored train data: never commit them\n*\n",
                                            encoding="utf-8")

    width = max(len(rel) for rel in rels)
    print(f"bundle {out}")
    print(f"size {out.stat().st_size:,} bytes ({out.stat().st_size / 2**20:.2f} MiB), sha256 "
          f"{colab_rules().sha256_file(out)}")
    print(f"git {manifest['git_commit']}; bundled files differing from it: {len(manifest['git_dirty_files'])}; "
          f"gitignored bundled files: {len(manifest['git_ignored_files'])}")
    print(f"{len(rels)} files (+ {colab_rules().MANIFEST_NAME}):")
    for rel in rels:
        print(f"  {rel:<{width}}  {manifest['files'][rel]['bytes']:>10,}  {manifest['files'][rel]['sha256'][:12]}")
    for rel, summary in manifest["llm_configs"].items():
        print(f"config {rel}: {summary.get('model_name')} @ {summary.get('revision')} ({summary.get('compute_dtype')})")
    for path, configs in manifest["synthetic_named_by_configs"].items():
        print(f"synthetic TRAIN-only file {path} (bundled: {path in manifest['files']}) is listed by {configs}")
    for warning in warnings_for(manifest, with_dhoroni=args.with_dhoroni, with_synthetic=args.with_synthetic):
        print(f"WARNING {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
