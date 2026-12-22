"""Fetch missing Google Robot camera overlays and verify the benchmark files."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import tempfile
import time
from urllib.request import urlopen

UPSTREAM = (
    "https://raw.githubusercontent.com/simpler-env/ManiSkill2_real2sim/"
    "ef7a4d4fdf4b69f2c2154db5b15b9ac8dfe10682/data/real_inpainting/"
)
MANIFEST = Path(__file__).with_name("overlays.sha256")


def ensure_file(directory, name, digest):
    target = directory / name
    if target.is_file():
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected contents in {target}. Check your simulator assets.")
        return
    for attempt in range(3):
        try:
            with urlopen(UPSTREAM + name, timeout=30) as response:
                data = response.read(2 * 1024 * 1024)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected download for {name}")
            break
        except (OSError, ValueError) as error:
            if attempt == 2:
                raise RuntimeError(f"Cannot fetch {UPSTREAM}{name}. Copy it to {target} and retry.") from error
            time.sleep(2 ** attempt)
    with tempfile.TemporaryDirectory(dir=directory) as work:
        tmp = Path(work) / name
        tmp.write_bytes(data)
        tmp.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset_dir", type=Path, help="Root of the ManiSkill2_real2sim data directory")
    root = parser.parse_args().asset_dir
    dest = root / "real_inpainting"
    dest.mkdir(parents=True, exist_ok=True)
    entries = [line.split() for line in MANIFEST.read_text().splitlines() if line]
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(ensure_file, dest, name, digest) for digest, name in entries]
        for job in jobs:
            job.result()
    print(f"Verified {len(entries)} camera overlays in {dest}")


if __name__ == "__main__":
    main()
