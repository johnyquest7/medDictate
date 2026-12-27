#!/usr/bin/env python3
"""Download and SHA-256-verify Google MedASR model assets for MedDictate.

Zero Hugging Face login required: downloads directly from the MedDictate
GitHub Release (`models-v1`) with automatic fallback to the public mirror
(`Johnyquest7/medasr-meddictate`), verifies every file's SHA-256 checksum,
and stores them under `models/medasr/` for 100% offline use thereafter.

Usage:
    python tools/download_models.py --profile onnx-cpu
    python tools/download_models.py --profile cuda
    python tools/download_models.py --profile mlx
    python tools/download_models.py --profile mps
"""
import argparse
import gzip
import hashlib
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DEST = APP_DIR / "models" / "medasr"

MODEL_SOURCES = [
    "https://github.com/johnyquest7/medDictate/releases/download/models-v1",
    "https://huggingface.co/Johnyquest7/medasr-meddictate/resolve/main",
]

# Pinned SHA-256 checksums for models-v1 assets (verified on every download)
ASSETS = {
    "medasr-common-v1.zip": {
        "size": 1254160,
        "sha256": "f3daff5915fa72074b8a02acbde368f197ca41d617687a9e57dcee8f92248700",
    },
    "medasr_fp32.onnx": {
        "size": 421712446,
        "sha256": "5c0e2798dc957cf2c20de397bf3149741125549971908511cbeee73bc48cce04",
    },
    "model.safetensors": {
        "size": 421172424,
        "sha256": "03f61725f0c799624a4408e79ba3b0b3f43e9b54e994b1ba23949ae7b5a4a698",
    },
    "lm_6.kenlm.gz": {
        "size": 434857287,
        "sha256": "d500d6a8ac3dfba3e4d1c6cd21c08c826dad8b67fedf3d963a5e6a836f2f647e",
    },
}

EXTRACTED = {
    "lm_6.kenlm": {
        "size": 704341068,
        "sha256": "e559df5485675c47f3191f81dd6314160dc4e743f2f6a09dd455d5ac97e928f2",
    },
}

COMMON_SENTINEL_FILES = (
    "config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "spiece.model",
    "test_audio.wav",
    "Notice",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _matches(path: Path, expected_size: int, expected_sha256: str) -> bool:
    if not path.is_file():
        return False
    if path.stat().st_size != expected_size:
        return False
    return _sha256_file(path) == expected_sha256


def _fmt_mb(n: int) -> str:
    return f"{n / 1_000_000:.1f} MB"


def _download_with_verify(filename: str, dest_path: Path, sources: list[str], retries: int = 3):
    meta = ASSETS[filename]
    expected_size = meta["size"]
    expected_sha = meta["sha256"]

    if _matches(dest_path, expected_size, expected_sha):
        print(f"    [ok] {filename} already present and verified ({_fmt_mb(expected_size)})", flush=True)
        return dest_path

    part_path = dest_path.with_name(dest_path.name + ".part")
    last_err = None

    for base_url in sources:
        url = f"{base_url.rstrip('/')}/{filename}"
        for attempt in range(1, retries + 1):
            try:
                if part_path.exists():
                    part_path.unlink()
                req = urllib.request.Request(url, headers={"User-Agent": "MedDictate-Installer/1.2"})
                print(f"    Downloading {filename} ({_fmt_mb(expected_size)}) from {base_url}...", flush=True)
                t0 = time.perf_counter()
                h = hashlib.sha256()
                got = 0
                last_print = 0.0
                with urllib.request.urlopen(req, timeout=60) as resp, open(part_path, "wb") as out:
                    total = int(resp.headers.get("Content-Length") or expected_size)
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        out.write(chunk)
                        h.update(chunk)
                        got += len(chunk)
                        now = time.perf_counter()
                        if now - last_print >= 0.4 or got >= total:
                            pct = min(100.0, (got / total * 100.0) if total else 0.0)
                            rate = (got / 1_000_000) / max(0.05, now - t0)
                            sys.stdout.write(
                                f"\r      {got / 1_000_000:6.1f} / {total / 1_000_000:6.1f} MB "
                                f"({pct:5.1f}%)  {rate:5.1f} MB/s   "
                            )
                            sys.stdout.flush()
                            last_print = now
                sys.stdout.write("\n")
                sys.stdout.flush()

                digest = h.hexdigest()
                if digest != expected_sha:
                    part_path.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"SHA-256 mismatch for {filename}: got {digest[:12]}..., expected {expected_sha[:12]}..."
                    )
                part_path.replace(dest_path)
                print(f"    [verified] {filename} (SHA-256 ok)", flush=True)
                return dest_path
            except Exception as e:  # noqa: BLE001
                last_err = e
                part_path.unlink(missing_ok=True)
                sys.stdout.write("\n")
                print(
                    f"    [retry {attempt}/{retries}] {filename} failed from {base_url}: {e}",
                    file=sys.stderr,
                    flush=True,
                )
                if attempt < retries:
                    time.sleep(min(6, attempt * 2))

    raise RuntimeError(f"Failed to download {filename} from all sources: {last_err}")


def ensure_models(profile: str, dest: Path = DEFAULT_DEST, include_lm: bool = True,
                  sources: list[str] | None = None):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    srcs = list(sources or MODEL_SOURCES)
    env_url = os.environ.get("MEDDICTATE_MODELS_URL", "").strip()
    if env_url:
        srcs.insert(0, env_url)

    # 1. Common tokenizer, feature extractor configs, sample clip, and HAI-DEF Notice
    if all((dest / f).is_file() for f in COMMON_SENTINEL_FILES):
        print("    [ok] Tokenizer, configs, and HAI-DEF Notice already present.", flush=True)
    else:
        zip_path = dest / "medasr-common-v1.zip"
        _download_with_verify("medasr-common-v1.zip", zip_path, srcs)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dest)
        zip_path.unlink(missing_ok=True)
        print("    [ok] Extracted tokenizer, configs, and Notice.", flush=True)

    # 2. Backend-specific weights: CPU ONNX vs safetensors (CUDA / MLX / MPS / PyTorch CPU)
    prof = (profile or "onnx-cpu").strip().lower()
    if prof == "onnx-cpu":
        _download_with_verify("medasr_fp32.onnx", dest / "medasr_fp32.onnx", srcs)
    else:
        _download_with_verify("model.safetensors", dest / "model.safetensors", srcs)

    # 3. 6-gram medical KenLM language model (compressed transfer -> raw .kenlm)
    if include_lm:
        lm_path = dest / "lm_6.kenlm"
        lm_meta = EXTRACTED["lm_6.kenlm"]
        if _matches(lm_path, lm_meta["size"], lm_meta["sha256"]):
            print(f"    [ok] lm_6.kenlm already present and verified ({_fmt_mb(lm_meta['size'])})", flush=True)
        else:
            gz_path = dest / "lm_6.kenlm.gz"
            _download_with_verify("lm_6.kenlm.gz", gz_path, srcs)
            print("    Decompressing lm_6.kenlm (~3-5s)...", flush=True)
            lm_tmp = dest / "lm_6.kenlm.part"
            t0 = time.perf_counter()
            h = hashlib.sha256()
            with gzip.open(gz_path, "rb") as fi, open(lm_tmp, "wb") as fo:
                while True:
                    chunk = fi.read(1 << 20)
                    if not chunk:
                        break
                    fo.write(chunk)
                    h.update(chunk)
            if h.hexdigest() != lm_meta["sha256"]:
                lm_tmp.unlink(missing_ok=True)
                raise RuntimeError("Decompressed lm_6.kenlm SHA-256 verification failed")
            lm_tmp.replace(lm_path)
            gz_path.unlink(missing_ok=True)
            print(
                f"    [verified] lm_6.kenlm ready ({_fmt_mb(lm_meta['size'])}, "
                f"{time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    return dest


def main():
    p = argparse.ArgumentParser(description="Download verified Google MedASR assets for MedDictate.")
    p.add_argument(
        "--profile",
        default="onnx-cpu",
        choices=("onnx-cpu", "cuda", "mlx", "mps", "cpu"),
        help="Hardware backend profile (onnx-cpu downloads pre-exported medasr_fp32.onnx; others download model.safetensors)",
    )
    p.add_argument("--dest", default=str(DEFAULT_DEST), help="Destination model directory (default: models/medasr)")
    p.add_argument("--no-lm", action="store_true", help="Skip downloading the 6-gram KenLM language model")
    args = p.parse_args()
    ensure_models(args.profile, dest=Path(args.dest), include_lm=not args.no_lm)


if __name__ == "__main__":
    main()
