#!/usr/bin/env python3
"""Download deterministic prefixes of the public WebVid CLIP vectors."""

import argparse
from pathlib import Path
import struct
import sys
from urllib.request import Request, urlopen

RECORD = "https://zenodo.org/records/11090378/files"
DIMENSION = 512


def fetch(name, total_rows, rows, destination):
    if not 1 <= rows <= total_rows:
        raise ValueError(f"{name} holds {total_rows} rows")
    size = 8 + rows * DIMENSION * 4
    total_size = 8 + total_rows * DIMENSION * 4
    request = Request(
        f"{RECORD}/{name}",
        headers={"Range": f"bytes=0-{size - 1}", "Accept-Encoding": "identity"},
    )
    partial = destination.with_suffix(".partial")
    try:
        with urlopen(request, timeout=120) as response:
            expected = f"bytes 0-{size - 1}/{total_size}"
            if response.status == 206 and response.headers.get("Content-Range") != expected:
                raise ValueError(f"Unexpected byte range for {name}")
            if response.status not in (200, 206):
                raise ValueError(f"Unexpected HTTP status for {name}")
            if response.read(8) != struct.pack("<II", total_rows, DIMENSION):
                raise ValueError(f"Invalid vector header for {name}")
            with partial.open("xb") as file:
                file.write(struct.pack("<II", rows, DIMENSION))
                remaining = size - 8
                while remaining:
                    block = response.read(min(remaining, 4 * 1024 * 1024))
                    if not block:
                        raise IOError(f"Download ended early for {name}")
                    file.write(block)
                    remaining -= len(block)
        partial.rename(destination)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    print(f"{destination}  {rows:,} rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-rows", type=int, default=8192)
    parser.add_argument("--history-rows", type=int, default=512)
    parser.add_argument("--query-rows", type=int, default=128)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    files = [
        ("clip.webvid.base.2.5M.fbin", 2_505_000, args.base_rows, "base.fbin"),
        ("webvid.query.train.2.5M.fbin", 2_500_000, args.history_rows, "history.fbin"),
        ("webvid.query.10k.fbin", 10_000, args.query_rows, "queries.fbin"),
    ]
    for name, total, rows, filename in files:
        fetch(name, total, rows, args.output / filename)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f"WebVid download: {error}")
