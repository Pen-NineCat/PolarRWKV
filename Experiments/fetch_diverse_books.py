"""Reacquire only the audited training editions into LocalData."""
import hashlib
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT.parent/"LocalData/PolarRWKV/l12-diverse-books-v1"
LIST = ROOT/"Docs/Results/L12_diverse_books.tsv"
URL = "https://gutenberg.pglaf.org/cache/epub/{0}/pg{0}.txt"


def fetch():
    RAW.mkdir(exist_ok=True,parents=True)
    for row in LIST.read_text(encoding="utf8").splitlines()[1:]:
        i,author,title,digest = row.split("\t")
        path = RAW/f"pg{i}.txt"
        if path.exists():
            raw = path.read_bytes()
        else:
            with urllib.request.urlopen(URL.format(int(i)),timeout=90) as response:
                raw = response.read(8_000_000)
            time.sleep(2)
        if hashlib.sha256(raw).hexdigest()!=digest:
            raise ValueError(f"Edition mismatch {i} {author} {title}")
        if not path.exists():
            path.write_bytes(raw)


if __name__=="__main__":
    fetch()
