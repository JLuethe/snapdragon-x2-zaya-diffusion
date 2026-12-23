"""Fetch a pinned public checkpoint and verify all shard sizes and SHA-256 hashes."""
import concurrent.futures
import hashlib
from pathlib import Path
import time
import urllib.request

from huggingface_hub import HfApi

REPO = "Zyphra/ZAYA1.5-8B-Diffusion"
REV = "78515d407392a24f39c3791254ec3e149de85153"
ROOT = Path("models/source")


def verify(path, entry):
    if path.stat().st_size != entry.size:
        raise ValueError(f"Incomplete file {path}")
    if entry.lfs:
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != entry.lfs.sha256:
            raise ValueError(f"Hash mismatch for {path}")
    elif entry.rfilename.endswith(".safetensors"):
        raise ValueError(f"No SHA-256 for {path}")


def fetch(entry):
    name = entry.rfilename
    dest = ROOT / name
    part = dest.with_suffix(dest.suffix + ".part")
    url = f"https://huggingface.co/{REPO}/resolve/{REV}/{name}"
    if dest.exists():
        verify(dest, entry)
        return
    for attempt in range(4):
        offset = part.stat().st_size if part.exists() and part.stat().st_size < entry.size else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as r:
                append = offset and r.status == 206
                if append and not r.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("Unexpected range")
                with part.open("ab" if append else "wb") as out:
                    while chunk := r.read(1024**2):
                        out.write(chunk)
            verify(part, entry)
            part.rename(dest)
            print(name, flush=True)
            return
        except OSError:
            if attempt == 3:
                raise
            time.sleep(3)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    files = HfApi().model_info(REPO, revision=REV, files_metadata=True).siblings
    entries = [f for f in files if "/" not in f.rfilename and
               f.rfilename.endswith((".safetensors", ".json", ".jinja"))]
    if sum(f.rfilename.endswith(".safetensors") for f in entries) != 42:
        raise ValueError("Expected 41 base shards plus draft heads")
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, entries))
