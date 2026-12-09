"""
Multi-connection HTTP Range downloader for Foldseek prebuilt PDB100 database
from Steinegger Lab's AWS S3 bucket (bypassing blocked *.workers.dev in mainland China).
Supports resume per chunk, extracts `pdb*` DB files cleanly via `foldseek mvdb`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import shutil
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

PDB100_URL = "https://steineggerlab.s3.amazonaws.com/foldseek/pdb100.tar.gz"
VERSION_URL = "https://steineggerlab.s3.amazonaws.com/foldseek/pdb100.version"


def _head_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=20) as resp:
        return int(resp.headers["Content-Length"])


def _download_chunk(url: str, chunk_path: Path, start: int, end: int) -> int:
    expected = end - start + 1
    if chunk_path.exists() and chunk_path.stat().st_size == expected:
        return expected

    for attempt in range(8):
        cur_len = chunk_path.stat().st_size if chunk_path.exists() else 0
        if cur_len > expected:
            chunk_path.unlink(missing_ok=True)
            cur_len = 0
        if cur_len == expected:
            return expected

        r_start = start + cur_len
        req = urllib.request.Request(url, headers={"Range": f"bytes={r_start}-{end}"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                mode = "ab" if cur_len > 0 and resp.status == 206 else "wb"
                with chunk_path.open(mode) as fh:
                    while True:
                        buf = resp.read(256 * 1024)
                        if not buf:
                            break
                        fh.write(buf)
            if chunk_path.stat().st_size == expected:
                return expected
        except Exception as e:
            if attempt == 7:
                raise RuntimeError(f"Chunk {chunk_path.name} failed after retries: {e}") from e
            time.sleep(min(2 ** attempt, 15))
    return chunk_path.stat().st_size


def main():
    parser = argparse.ArgumentParser(description="Fast multi-range S3 downloader for Foldseek PDB100 DB")
    parser.add_argument("--db_dir", type=Path, default=Path("data/foldseek_db"))
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--chunk_mb", type=int, default=32)
    args = parser.parse_args()

    db_dir = args.db_dir.resolve()
    foldseek_bin = db_dir / "bin/foldseek"
    tmp_dir = db_dir / "tmp_pdb_fast"
    chunks_dir = tmp_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    tar_path = tmp_dir / "pdb100.tar.gz"

    if (db_dir / "pdb.dbtype").exists():
        print(f"[Foldseek PDB] Already installed at {db_dir / 'pdb'}")
        return

    total_size = _head_size(PDB100_URL)
    chunk_size = args.chunk_mb * 1024 * 1024
    tasks: list[tuple[int, Path, int, int]] = []
    pos = 0
    idx = 0
    while pos < total_size:
        end = min(total_size - 1, pos + chunk_size - 1)
        tasks.append((idx, chunks_dir / f"part_{idx:04d}.bin", pos, end))
        pos = end + 1
        idx += 1

    print(
        f"[Foldseek PDB] Total={total_size / (1024**3):.2f} GiB | chunks={len(tasks)} | workers={args.workers}",
        flush=True,
    )
    t0 = time.perf_counter()
    done_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_download_chunk, PDB100_URL, cp, s, e): (i, e - s + 1) for i, cp, s, e in tasks}
        for k, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            b = fut.result()
            done_bytes += b
            if k % 8 == 0 or k == len(tasks):
                dt = max(time.perf_counter() - t0, 0.1)
                mbps = done_bytes / (1024 * 1024) / dt
                print(f"  [Chunks {k}/{len(tasks)}] {done_bytes / (1024**3):.2f} GiB | avg={mbps:.2f} MiB/s", flush=True)

    print("[Foldseek PDB] Concatenating archive...", flush=True)
    with tar_path.open("wb") as out_f:
        for _, cp, _, _ in tasks:
            with cp.open("rb") as in_f:
                shutil.copyfileobj(in_f, out_f, length=4 * 1024 * 1024)

    assert tar_path.stat().st_size == total_size, f"Size mismatch: {tar_path.stat().st_size} != {total_size}"
    print("[Foldseek PDB] Extracting archive...", flush=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(tmp_dir)

    for suf in ("", "_ss", "_h", "_ca"):
        src = tmp_dir / f"pdb{suf}"
        if (tmp_dir / f"pdb{suf}.dbtype").exists():
            subprocess.run([str(foldseek_bin), "mvdb", str(src), str(db_dir / f"pdb{suf}")], check=True)
    for suf in (".source", "_mapping", "_taxonomy", ".lookup"):
        src = tmp_dir / f"pdb{suf}"
        if src.exists():
            shutil.move(str(src), str(db_dir / f"pdb{suf}"))

    try:
        urllib.request.urlretrieve(VERSION_URL, str(db_dir / "pdb.version"))
    except Exception:
        (db_dir / "pdb.version").write_text("pdb100-s3\n", encoding="utf-8")

    shutil.rmtree(tmp_dir, ignore_errors=True)
    old_tmp = db_dir / "tmp_pdb"
    if old_tmp.exists():
        shutil.rmtree(old_tmp, ignore_errors=True)
    print(f"[Foldseek PDB READY] -> {db_dir / 'pdb'}", flush=True)


if __name__ == "__main__":
    main()
