"""Base scraper logic for dataset processing.

Defines `BaseScraper` class containing standard normalization and mapping helper methods.
"""

import random
import re
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Any, Optional

from datasets import Dataset

from src.data.row_builder import build_structured_row
from src.data.schema import FUNCTION_KIND_MAP, PARAM_MAP


class BaseScraper(ABC):
    """Shared mapping and row-building logic for all dataset scrapers.

    1. High-level role:
       Provides the canonical function-name mapping, parameter-name mapping,
       timestamp generation, and row assembly used by every concrete scraper subclass.
       Each concrete subclass must declare a SOURCE class constant identifying its
       dataset origin (e.g. 'glaive', 'hermes', 'mobile_actions').

    2. Arguments:
       None (stateless).

    3. Return types:
       An instance of BaseScraper.

    4. Potential errors:
       None.

    5. Examples on how to use it:
       Scrapers inherit from this class; it is not instantiated directly.
    """

    SOURCE: str

    def scrape(self, ds: Dataset) -> Dataset:
        """Iterates over a dataset and returns the parsed canonical Dataset.

        1. High-level role:
           Loops through raw dataset records, applies the concrete transform row method,
           and constructs a canonical structured Dataset using from_list.

        2. Arguments:
           ds (Dataset): Raw source dataset.

        3. Return types:
           Dataset: Canonical structured dataset.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> scraper = GlaiveScraper()
           >>> scraped_ds = scraper.scrape(dataset)
        """
        results = []
        for raw in ds:
            results.extend(self._transform_row(raw))
        return Dataset.from_list(results)

    @abstractmethod
    def _transform_row(self, row: Any) -> list[dict]:
        """Parses one raw source row into one or more canonical structured rows.

        1. High-level role:
           Abstract entry-point for row transform logic implemented by subclasses.

        2. Arguments:
           row (Any): Raw row from the source dataset.

        3. Return types:
           list[dict]: Canonical structured rows (empty if skipped).

        4. Potential errors:
           None.

        5. Examples on how to use it:
           Subclass overrides this method.
        """

    def _normalize_fn_name(self, name: str) -> str:
        """Converts camelCase/PascalCase to snake_case and cleans characters.

        1. High-level role:
           Helper to sanitize and standardize function names to matching snake_case formats.

        2. Arguments:
           name (str): Original function name.

        3. Return types:
           str: Normalized snake_case function name.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> scraper._normalize_fn_name("sendEmail")
           'send_email'
        """
        s1 = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", name)
        snake = re.sub("([a-z0-9])([A-Z])", r"\1_\2", s1).lower()
        return re.sub(r"[^a-z0-9_]", "", snake).strip("_")

    def _map_function(self, fn_name: str) -> Optional[tuple[str, str]]:
        """Maps a raw function name (normalized) to (canonical_verb, kind).

        1. High-level role:
           Consults schema configurations to find core verb mappings and kind keys.

        2. Arguments:
           fn_name (str): The raw function name from the source dataset.

        3. Return types:
           Optional[tuple[str, str]]: (verb, kind) or None if not mappable.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> scraper._map_function("send_email")
           ('send', 'email')
        """
        norm_name = self._normalize_fn_name(fn_name)
        mapping = FUNCTION_KIND_MAP.get(norm_name)
        if mapping:
            return mapping

        if "stock" in norm_name:
            return "search", "stock_prices"
        if (
            "calc" in norm_name
            or "math" in norm_name
            or "arithmetic" in norm_name
            or "calculate" in norm_name
            or "compute" in norm_name
        ):
            return "start", "calc"

        return None

    def _map_args(self, raw_args: dict) -> dict:
        """Maps raw argument keys to canonical parameter names.

        1. High-level role:
           Transforms argument dictionaries, filtering out None entries.

        2. Arguments:
           raw_args (dict): Raw argument dict.

        3. Return types:
           dict: Mapped argument dict.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> scraper._map_args({"email_address": "test@test.com"})
        """
        return {PARAM_MAP[k]: v for k, v in raw_args.items() if k in PARAM_MAP and v is not None}

    # ruff: noqa S311
    def _generate_timestamp(self) -> tuple[str, str]:
        """Generates a random realistic ISO datetime and weekday name.

        1. High-level role:
           Produces realistic mock date and time information.

        2. Arguments:
           None.

        3. Return types:
           tuple[str, str]: (iso_datetime_string, weekday_name)

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> dt, day = scraper._generate_timestamp()
        """
        start = datetime(2024, 1, 1)
        delta = timedelta(
            days=random.randint(0, 1000),
            seconds=random.randint(0, 86400),
        )
        dt = start + delta
        return dt.strftime("%Y-%m-%dT%H:%M:%S"), dt.strftime("%A")

    def _build_canonical_row(self, fn_name: str, query: str, raw_args: dict) -> Optional[dict]:
        """Maps a source function call to a complete canonical structured row.

        1. High-level role:
           Assembles final standardized fine-tuning records.

        2. Arguments:
           fn_name (str): Raw function name.
           query (str): User natural query.
           raw_args (dict): Argument mappings.

        3. Return types:
           Optional[dict]: Clean row representation or None.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> row = scraper._build_canonical_row(name, query, args)
        """
        mapping = self._map_function(fn_name)
        if not mapping:
            return None
        verb, kind = mapping
        mapped_args = self._map_args(raw_args)
        dt, day = self._generate_timestamp()
        calls = [{"verb": verb, "kind": kind, "mapped_args": mapped_args}]
        return build_structured_row(self.SOURCE, calls, query, day, dt)
