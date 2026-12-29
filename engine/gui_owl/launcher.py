"""One-command zero-PyTorch launcher for GUI-Owl Local (downloads & SHA-256 verifies GGUF + pointer head)."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

HF_REPO = "L4rp7/gui-owl-1.5-4b-local-gguf"
HF_BASE = f"https://huggingface.co/{HF_REPO}/resolve/main"
UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"

ARTIFACTS: Dict[str, str] = {
    "gui-owl-1.5-4b-pqbawsc-q4km.gguf": "2c57700ef0b9f905eb83f333d3ed7c4f04ea881ee35fb52af1e8e49509133cfa",
    "mmproj-q8_0.gguf": "35e7ca883d0bf0d59b8977ed309ce1b66df898b8c88da73ff8cf71b180446e40",
    "best_pointer_head.npz": "12bdfa09363a58a9283902e1560dd8f02937856d4bfd948536a805c44580adba",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_artifacts(cache_dir: Path, dry_run: bool = False) -> Dict[str, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for fname, expected in ARTIFACTS.items():
        dst = cache_dir / fname
        paths[fname] = dst
        if dry_run:
            continue
        if dst.exists() and sha256_file(dst) == expected:
            continue
        url = f"{HF_BASE}/{fname}"
        tmp = dst.with_suffix(dst.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=120) as r, tmp.open("wb") as out:
            shutil.copyfileobj(r, out)
        got = sha256_file(tmp)
        if got != expected:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 mismatch for {fname}: got {got}, expected {expected}")
        tmp.replace(dst)
    return paths


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="One-command launcher for gui-owl-local")
    ap.add_argument("--cache-dir", default=os.path.expanduser("~/.cache/gui-owl-local"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--llama-url", default="http://127.0.0.1:8080")
    ap.add_argument("--delta-gate", type=float, default=3.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    paths = ensure_artifacts(Path(args.cache_dir), dry_run=args.dry_run)
    cmd = [
        sys.executable, "-m", "engine.gui_owl.server",
        "--host", args.host,
        "--port", str(args.port),
        "--llama-url", args.llama_url,
        "--pointer-npz", str(paths["best_pointer_head.npz"]),
        "--delta-gate", str(args.delta_gate),
    ]
    if args.dry_run:
        print("DRY_RUN_CMD:", " ".join(cmd))
        return 0
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
