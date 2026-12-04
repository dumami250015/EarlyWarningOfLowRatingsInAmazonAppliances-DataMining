"""Populate a local wheel cache for the pinned Windows Python 3.11 environment."""
import concurrent.futures
import hashlib
import json
import sys
from pathlib import Path
from urllib.request import urlopen

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

PINS = {
    "python-weka-wrapper3": "0.3.3", "JPype1": "1.6.0", "numpy": "1.26.4",
    "scipy": "1.14.1", "pandas": "2.2.3", "catboost": "1.2.10", "xgboost": "3.2.0",
    "scikit-learn": "1.7.2", "joblib": "1.5.2", "threadpoolctl": "3.6.0",
    "matplotlib": "3.10.8", "contourpy": "1.3.3", "cycler": "0.12.1", "fonttools": "4.60.1",
    "kiwisolver": "1.4.9", "packaging": "24.2", "pillow": "11.3.0", "pyparsing": "3.2.5",
    "python-dateutil": "2.9.0.post0", "six": "1.17.0", "pytz": "2025.2", "tzdata": "2025.2",
    "graphviz": "0.21", "plotly": "6.3.1", "narwhals": "2.7.0", "reportlab": "4.4.3",
    "charset-normalizer": "3.4.3", "pypdf": "6.11.0", "wheel": "0.45.1",
    "setuptools": "80.9.0", "pip": "25.2", "configurable-objects": "0.0.1",
    "simple-data-flow": "0.0.1", "simple-range": "0.0.3",
}
TAGS = {tag: rank for rank, tag in enumerate(sys_tags())}


def download(directory, name, version):
    with urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=40) as response:
        meta = json.load(response)
    candidates = []
    for artifact in meta["urls"]:
        filename = artifact["filename"]
        if filename.endswith(".whl"):
            rank = min((TAGS.get(tag, 99999) for tag in parse_wheel_filename(filename)[-1]), default=99999)
            if rank < 99999:
                candidates.append((rank, artifact))
        elif artifact["packagetype"] == "sdist":
            candidates.append((99999, artifact))
    if not candidates:
        raise RuntimeError(f"No compatible wheel for {name} {version}")
    artifact = min(candidates, key=lambda item: item[0])[1]
    destination = directory / artifact["filename"]
    if not destination.exists():
        partial = destination.with_suffix(destination.suffix + ".part")
        digest = hashlib.sha256()
        with urlopen(artifact["url"], timeout=75) as response, partial.open("wb") as output:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                output.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != artifact["digests"]["sha256"]:
            raise RuntimeError(f"PyPI checksum mismatch: {destination.name}")
        partial.rename(destination)
    print(destination.name, flush=True)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    directory.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(download, directory, name, version) for name, version in PINS.items()]
        for future in concurrent.futures.as_completed(futures):
            future.result()
