"""Fetch only the pinned GSM8K training split. Existing files are never replaced."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
URL = f"https://raw.githubusercontent.com/openai/grade-school-math/{REVISION}/grade_school_math/data/train.jsonl"
EXPECTED = "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"
DESTINATION = Path(".data/gsm8k/train.jsonl")


def main():
    if DESTINATION.is_file():
        data = DESTINATION.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            data = response.read()
    if sha256(data).hexdigest() != EXPECTED:
        raise SystemExit(f"SHA-256 mismatch for {DESTINATION}. No files changed.")
    if not DESTINATION.exists():
        DESTINATION.parent.mkdir(exist_ok=True, parents=True)
        with DESTINATION.open("xb") as stream:
            stream.write(data)
    print(f"Verified {len(data.splitlines())} rows in {DESTINATION} ({REVISION})")


if __name__ == "__main__":
    main()
