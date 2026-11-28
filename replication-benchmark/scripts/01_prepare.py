"""Step 1: download and verify every input of the QC-SMOTE replication.

What it prepares:
  1. The QC-SMOTE code at the commit pinned in config/sources.json. Every file is
     checked against its git blob hash, so the contents are exactly that commit.
  2. 29 KEEL datasets from the official KEEL repository, checked with SHA-256.
  3. Pima from OpenML (data_id=37), as in the official code, kept in a local
     cache and checked with SHA-256 of the loaded X and y arrays.

Usage (from the replication-benchmark folder):
  python -P scripts/01_prepare.py           download (if missing) and verify
  python -P scripts/01_prepare.py --check   verify only, no internet

--record was used once by the author of this replication to fill empty checksums
in config/sources.json. Do not use it when replicating.
"""
import argparse
import hashlib
import io
import json
import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config" / "sources.json"
VENDOR = ROOT / "vendor"
REPO_DIR = VENDOR / "QC-SMOTE"
KEEL_DIR = VENDOR / "keel_data"          # where the official code looks: <repo>/../keel_data
DOWNLOADS = VENDOR / "downloads"
SKLEARN_DATA = VENDOR / "sklearn_data"
HEADERS = {"User-Agent": "qcsmote-replication/1.0 (python-urllib)"}
IGNORED = {"__pycache__"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def fail(message: str) -> None:
    raise SystemExit("FAILED: " + message)


def download(url: str, target: Path, offline: bool) -> bytes:
    if target.exists():
        return target.read_bytes()
    if offline:
        fail(f"{target} is missing. Run without --check to download it.")
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            return data
        except Exception as e:  # dropped connection, busy server
            if attempt == 3:
                fail(f"cannot download {url}: {e}")
            time.sleep(3 * (attempt + 1))
    raise AssertionError


def match(label: str, actual: str, holder: dict, key: str, record: bool, required: bool = True) -> None:
    expected = holder.get(key)
    if not expected:
        if record:
            holder[key] = actual
            return
        fail(f"{label}: checksum '{key}' is not recorded in config/sources.json")
    if actual != expected:
        if required:
            fail(f"{label}: checksum '{key}' does not match\n  recorded {expected}\n  got      {actual}")
        print(f"  WARNING {label}: '{key}' differs from the record (the dataset file itself is checked separately)")


def safe_extract(zf: zipfile.ZipFile, member: zipfile.ZipInfo, rel: str, target_root: Path) -> None:
    p = PurePosixPath(rel)
    if p.is_absolute() or ".." in p.parts or not rel:
        fail(f"unsafe path inside zip: {member.filename}")
    out = target_root.joinpath(*p.parts)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(zf.read(member))


def prepare_repo(cfg: dict, offline: bool) -> None:
    rp = cfg["repo"]
    print(f"[1/3] QC-SMOTE code, commit {rp['commit'][:12]}")
    if not REPO_DIR.exists():
        data = download(rp["zip_url"], DOWNLOADS / f"QC-SMOTE-{rp['commit']}.zip", offline)
        zf = zipfile.ZipFile(io.BytesIO(data))
        for m in zf.infolist():
            if m.is_dir():
                continue
            parts = m.filename.split("/", 1)
            if len(parts) != 2:
                fail(f"unexpected zip layout: {m.filename}")
            safe_extract(zf, m, parts[1], REPO_DIR)
    verify_repo(rp)


def verify_repo(rp: dict) -> None:
    found = {}
    for f in REPO_DIR.rglob("*"):
        if f.is_file() and not (IGNORED & set(f.relative_to(REPO_DIR).parts)):
            found[f.relative_to(REPO_DIR).as_posix()] = git_blob_sha1(f.read_bytes())
    expected = rp["files"]
    extra = sorted(set(found) - set(expected))
    missing = sorted(set(expected) - set(found))
    changed = sorted(k for k in expected if k in found and found[k] != expected[k])
    if extra or missing or changed:
        fail("vendor/QC-SMOTE does not match the pinned commit\n"
             f"  extra files: {extra}\n  missing files: {missing}\n  changed files: {changed}\n"
             "  Delete vendor/QC-SMOTE and run step 1 again.")
    print(f"  OK: {len(expected)} files identical to the commit")


def prepare_keel(cfg: dict, offline: bool, record: bool) -> None:
    datasets = cfg["keel"]["datasets"]
    print(f"[2/3] {len(datasets)} KEEL datasets")
    KEEL_DIR.mkdir(parents=True, exist_ok=True)
    for d in datasets:
        zip_path = DOWNLOADS / "keel" / PurePosixPath(d["url"]).name
        dat_path = KEEL_DIR / f"{d['name']}.dat"
        if offline and dat_path.exists() and not zip_path.exists():
            dat = dat_path.read_bytes()
        else:
            data = download(d["url"], zip_path, offline)
            match(d["name"], sha256(data), d, "sha256_zip", record, required=False)
            zf = zipfile.ZipFile(io.BytesIO(data))
            candidates = [m for m in zf.infolist()
                          if not m.is_dir() and PurePosixPath(m.filename).name == f"{d['keel_name']}.dat"]
            if len(candidates) != 1:
                fail(f"{d['name']}: {d['keel_name']}.dat is not in {zip_path.name} exactly once")
            dat = zf.read(candidates[0])
            dat_path.write_bytes(dat)
        match(d["name"], sha256(dat), d, "sha256_dat", record)
    expected_names = {f"{d['name']}.dat" for d in datasets}
    extra = sorted(p.name for p in KEEL_DIR.iterdir() if p.name not in expected_names)
    if extra:
        fail(f"unexpected files in vendor/keel_data: {extra}")
    print(f"  OK: {len(datasets)} .dat files match")


def prepare_pima(cfg: dict, record: bool) -> None:
    import numpy as np
    os.environ["SCIKIT_LEARN_DATA"] = str(SKLEARN_DATA)
    from sklearn.datasets import fetch_openml

    pm = cfg["pima"]
    print(f"[3/3] Pima from OpenML (data_id={pm['openml_data_id']})")
    d = fetch_openml(data_id=pm["openml_data_id"], as_frame=False, data_home=str(SKLEARN_DATA))
    X = np.ascontiguousarray(np.asarray(d.data, dtype=np.float64))
    y = np.asarray(d.target).astype(str)
    if not pm.get("X_shape"):
        if record:
            pm["X_shape"] = list(X.shape)
        else:
            fail("pima: X_shape is not recorded")
    if list(X.shape) != pm["X_shape"]:
        fail(f"pima: X shape {list(X.shape)} differs from the record {pm['X_shape']}")
    match("pima X", sha256(X.tobytes()), pm, "sha256_X", record)
    match("pima y", sha256("\n".join(y).encode("utf-8")), pm, "sha256_y", record)
    classes = {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}
    print(f"  OK: X {X.shape}, classes {classes}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="verify only, do not download")
    ap.add_argument("--record", action="store_true", help="fill empty checksums (author only)")
    a = ap.parse_args()

    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    prepare_repo(cfg, a.check)
    prepare_keel(cfg, a.check, a.record)
    prepare_pima(cfg, a.record)
    if a.record:
        CONFIG.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("Checksums written to config/sources.json")
    print("ALL INPUTS PRESENT AND VERIFIED")


if __name__ == "__main__":
    sys.exit(main())
