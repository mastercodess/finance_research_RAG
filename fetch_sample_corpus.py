"""Download a small open-access sample corpus from arXiv.

The full research corpus (200+ papers) is intentionally NOT committed to this
repository — most papers are copyrighted by their publishers. This script pulls
a handful of open-access arXiv papers so you can run the pipeline end to end
right after cloning.

For real use, drop your own PDFs/HTML into top-level category folders
(e.g. risk_management/, portfolio_management/) and run `python -m rag ingest`;
the folder name becomes each paper's category.

Usage:
    python fetch_sample_corpus.py
"""
import sys
import urllib.request
from pathlib import Path

# A few open-access arXiv papers. Edit this list freely.
SAMPLE_PAPER_IDS = [
    "2403.12161",
    "2412.13311",
    "2306.01660",
    "2401.05430",
    "2501.09911",
    "2504.06279",
]

DEST = Path(__file__).resolve().parent / "sample_corpus"
ARXIV_PDF_URL = "https://arxiv.org/pdf/{arxiv_id}"


def fetch(arxiv_id: str, dest: Path) -> bool:
    out = dest / f"{arxiv_id}.pdf"
    if out.exists():
        print(f"  already have {out.name}")
        return True
    url = ARXIV_PDF_URL.format(arxiv_id=arxiv_id)
    req = urllib.request.Request(url, headers={"User-Agent": "finance-research-rag/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        out.write_bytes(data)
        print(f"  downloaded {out.name} ({len(data) // 1024} KB)")
        return True
    except Exception as e:  # network / availability — keep going with the rest
        print(f"  WARN: failed to fetch {arxiv_id} — {e}")
        return False


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    print(f"Fetching {len(SAMPLE_PAPER_IDS)} sample papers into {DEST.name}/ ...")
    ok = sum(fetch(pid, DEST) for pid in SAMPLE_PAPER_IDS)
    print(f"\nDone. {ok}/{len(SAMPLE_PAPER_IDS)} papers ready in {DEST.name}/.")
    if ok == 0:
        print("Nothing fetched — check your network connection or arXiv availability.")
        sys.exit(1)
    print("Next: python -m rag ingest")


if __name__ == "__main__":
    main()
