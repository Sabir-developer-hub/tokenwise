"""Download the WikiText-2 test split (raw), the usual text for measuring perplexity.

    python python/get_wikitext.py            # -> evals/data/wikitext2-test.txt

WikiText is CC BY-SA 3.0 (Merity et al., 2016); it is downloaded, not stored in this repo.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "evals" / "data" / "wikitext2-test.txt"


def main() -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet",
                           repo_type="dataset")
    text = "".join(pq.read_table(path).column("text").to_pylist())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"{OUT}: {len(text):,} characters")


if __name__ == "__main__":
    main()
