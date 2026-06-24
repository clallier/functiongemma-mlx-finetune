"""Dataset loaders for all supported sources.

Each loader reads raw data from disk, delegates to the appropriate scraper
(which handles transformation and source tagging), and returns a `Dataset`.
Loaders have no tagging or mutation logic of their own.
"""

import json
from pathlib import Path

from datasets import Dataset

from src.data.scraper import GlaiveScraper, HermesScraper, MobileScraper


def load_glaive_ds() -> Dataset:
    """Loads and scrapes the Glaive dataset from local Arrow cache.

    1. High-level role:
       Reads the Glaive Arrow file, runs GlaiveScraper (which stamps
       source='glaive' on every row), and returns the resulting Dataset.

    2. Arguments:
       None.

    3. Return types:
       Dataset: Canonical Glaive rows with source, tools, messages.

    4. Potential errors:
       FileNotFoundError: If the Arrow file does not exist.

    5. Examples on how to use it:
       >>> ds = load_glaive_rows()
    """
    ds = Dataset.from_file("data/tmp/glaive/train/data-00000-of-00001.arrow")
    print("Scraping Glaive...")
    scraped = GlaiveScraper().scrape(ds)
    print(f"-> Parsed {len(scraped)} Glaive rows.")
    return scraped


def load_hermes_ds() -> Dataset:
    """Loads and scrapes the Hermes dataset from local Arrow cache.

    1. High-level role:
       Reads the Hermes Arrow file, runs HermesScraper (which stamps
       source='hermes' on every row), and returns the resulting Dataset.

    2. Arguments:
       None.

    3. Return types:
       Dataset: Canonical Hermes rows with source, tools, messages.

    4. Potential errors:
       FileNotFoundError: If the Arrow file does not exist.

    5. Examples on how to use it:
       >>> ds = load_hermes_rows()
    """
    ds = Dataset.from_file("data/tmp/hermes/train/data-00000-of-00001.arrow")
    print("Scraping Hermes...")
    scraped = HermesScraper().scrape(ds)
    print(f"-> Parsed {len(scraped)} Hermes rows.")
    return scraped


def load_mobile_actions_ds() -> Dataset:
    """Loads and scrapes the mobile-actions dataset from local Arrow cache.

    1. High-level role:
       Reads the mobile-actions Arrow file, runs MobileScraper (which stamps
       source='mobile_actions' on every row), and returns the resulting Dataset.

    2. Arguments:
       None.

    3. Return types:
       Dataset: Canonical mobile-actions rows with source, tools, messages.

    4. Potential errors:
       FileNotFoundError: If the Arrow file does not exist.

    5. Examples on how to use it:
       >>> ds = load_mobile_rows()
    """
    ds = Dataset.from_file("data/tmp/mobile_actions/train/data-00000-of-00001.arrow")
    print("Parsing mobile-actions...")
    scraped = MobileScraper().scrape(ds)
    print(f"-> Parsed {len(scraped)} mobile-actions rows.")
    return scraped


def load_synthetic_ds(path: Path) -> Dataset:
    """Reads synthetic rows from a JSONL file and returns them as a Dataset.

    1. High-level role:
       Reads each line of the JSONL file produced by generate_synthetic.py.
       Rows already carry source='synthetic' from generate_single_row, so no
       tagging is performed here.  Returns an empty Dataset if the file does
       not exist.

    2. Arguments:
       path (Path): Path to the synthetic JSONL file.

    3. Return types:
       Dataset: Synthetic rows with source, tools, messages.

    4. Potential errors:
       None (missing file returns empty Dataset).

    5. Examples on how to use it:
       >>> ds = load_synthetic_rows(Path("data/synthetic.jsonl"))
    """
    if not path.exists():
        return Dataset.from_list([])
    rows = []
    print(f"Integrating synthetic dataset from {path}...")
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    print(f"-> Integrated {len(rows)} synthetic rows.")
    return Dataset.from_list(rows)
