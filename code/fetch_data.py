import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

REVISION = "8625e87e5ec693ccba0a00931016df5e8884cab7"
SOURCE = f"https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/{REVISION}/raw/review_categories/Appliances.jsonl"
EXPECTED_SIZE = 929451412
EXPECTED_SHA = "d9dd03aa9be0c8e6fea66d8ce99a7e5b359e272d6323186c1aa80f6d36af1dab"


def verify(path):
    if path.stat().st_size != EXPECTED_SIZE:
        raise RuntimeError(f"Incomplete download: {path.stat().st_size:,} of {EXPECTED_SIZE:,} bytes")
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != EXPECTED_SHA:
            raise RuntimeError(f"SHA-256 mismatch: {path}")


def fetch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        part = path.with_suffix(path.suffix + ".part")
        offset = part.stat().st_size if part.exists() else 0
        if offset < EXPECTED_SIZE:
            request = Request(SOURCE, headers={"Range": f"bytes={offset}-"} if offset else {})
            with urlopen(request, timeout=75) as response:
                if offset and (response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-")):
                    raise RuntimeError("Source declined a ranged request; preserve the partial file and use a fresh target")
                with part.open("ab" if offset else "xb") as output:
                    previous = offset // (64 * 2**20)
                    for chunk in iter(lambda: response.read(2**20), b""):
                        output.write(chunk)
                        offset += len(chunk)
                        checkpoint = offset // (64 * 2**20)
                        if checkpoint > previous:
                            print(f"Downloaded {offset:,} bytes", flush=True)
                            previous = checkpoint
        verify(part)
        part.rename(path)
    else:
        verify(path)
    with path.open(encoding="utf-8") as source:
        review = json.loads(source.readline())
    print(f"Verified {path} ({EXPECTED_SIZE:,} bytes); timestamp fields: "
          f"{ {key: review[key] for key in ('timestamp', 'sort_timestamp') if key in review} }")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and verify the pinned Appliances corpus")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("data") / "raw" / "Appliances.jsonl")
    fetch(parser.parse_args().out)
