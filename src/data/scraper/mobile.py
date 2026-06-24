"""Mobile-actions dataset scraper implementation.

Provides the `MobileScraper` class to extract single-turn samples from the
mobile-actions dataset, normalizing function names and parameters to the
canonical 5-verb schema.
"""

import re
from typing import Any

from src.data.row_builder import build_structured_row
from src.data.schema import CANONICAL_PARAMS, FUNCTION_KIND_MAP, PARAM_MAP
from src.data.scraper.base import BaseScraper


class MobileScraper(BaseScraper):
    """Extracts and normalizes rows from the mobile-actions dataset.

    1. High-level role:
       Reads multi-turn mobile-actions conversations, extracts developer
       datetime metadata, maps raw function names to canonical verbs, maps
       raw parameters to canonical names, and returns structured rows matching
       the 5-verb schema.  Rows that cannot be mapped are silently skipped.

    2. Arguments:
       None.

    3. Return types:
       An instance of MobileScraper.

    4. Potential errors:
       None raised directly; unparseable rows are dropped.

    5. Examples on how to use it:
       >>> scraper = MobileScraper()
       >>> dataset = scraper.scrape(raw_dataset)
    """

    SOURCE = "mobile_actions"

    _DT_PATTERN = re.compile(
        r"Current date and time given in YYYY-MM-DDTHH:MM:SS format: (.*?)\n"
        r"Day of week is (.*?)\n"
    )

    def _extract_dt_day(self, dev_content: str) -> tuple[str, str]:
        """Extracts ISO datetime and day-of-week from the developer message.

        1. High-level role:
           Parses the structured datetime block embedded in mobile-actions
           developer prompts and returns the two components needed for the
           canonical datetime message.

        2. Arguments:
           dev_content (str): Raw text of the developer role message.

        3. Return types:
           tuple[str, str]: (iso_datetime, day_of_week).

        4. Potential errors:
           ValueError: If the expected datetime pattern is not found.

        5. Examples on how to use it:
           >>> dt, day = scraper._extract_dt_day(dev_msg["content"])
        """
        match = self._DT_PATTERN.search(dev_content)
        if not match:
            raise ValueError("Could not parse datetime from developer message")
        return match.group(1), match.group(2)

    def _map_mobile_args(self, raw_args: dict) -> dict:
        """Maps raw mobile-action argument names to canonical parameter names.

        1. High-level role:
           Filters out None values, applies PARAM_MAP renaming, and retains
           only keys present in CANONICAL_PARAMS.

        2. Arguments:
           raw_args (dict): Original argument name/value pairs from the dataset.

        3. Return types:
           dict: Mapped canonical argument dict (values stringified).

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> scraper._map_mobile_args({"email_address": "a@b.com"})
        """
        mapped = {}
        for k, v in raw_args.items():
            if v is not None:
                canon_k = PARAM_MAP.get(k, k)
                if canon_k in CANONICAL_PARAMS:
                    mapped[canon_k] = str(v)
        return mapped

    def _build_calls(self, ast_msg: dict) -> list[dict]:
        """Extracts and maps all tool calls from an assistant message.

        1. High-level role:
           Iterates tool_calls, maps function names via FUNCTION_KIND_MAP,
           and assembles the calls list expected by build_structured_row.

        2. Arguments:
           ast_msg (dict): The assistant role message containing tool_calls.

        3. Return types:
           list[dict]: Each entry has 'verb', 'kind', and 'mapped_args'.

        4. Potential errors:
           ValueError: If no tool calls found or a function name is unmapped.

        5. Examples on how to use it:
           >>> calls = scraper._build_calls(assistant_msg)
        """
        if not ast_msg.get("tool_calls"):
            raise ValueError("No assistant tool call found")
        calls = []
        for tool_call in ast_msg["tool_calls"]:
            fn_call = tool_call["function"]
            mapping = FUNCTION_KIND_MAP.get(fn_call.get("name", ""))
            if not mapping:
                raise ValueError(f"Unmapped function name: {fn_call.get('name')}")
            verb, kind = mapping
            mapped_args = self._map_mobile_args(fn_call.get("arguments", {}))
            calls.append({"verb": verb, "kind": kind, "mapped_args": mapped_args})
        return calls

    def _transform_row(self, row: Any) -> list[dict]:
        """Converts one mobile-actions row into a canonical structured row.

        1. High-level role:
           Extracts developer datetime, user query, and assistant tool calls,
           then delegates to build_structured_row. Returns an empty list if
           any step fails so the row is silently skipped.

        2. Arguments:
           row (Any): Raw mobile-actions dataset record.

        3. Return types:
           list[dict]: A single-element list with the structured row, or [].

        4. Potential errors:
           None raised; exceptions are caught and the row is dropped.

        5. Examples on how to use it:
           >>> scraper._transform_row(raw_row)
        """
        try:
            messages = row.get("messages", [])
            dev_msg = next((m for m in messages if m.get("role") == "developer"), {})
            dt_str, day_str = self._extract_dt_day(dev_msg.get("content", ""))
            user_msg = next((m for m in messages if m.get("role") == "user"), {})
            ast_msg = next((m for m in messages if m.get("role") == "assistant"), {})
            calls = self._build_calls(ast_msg)
            return [
                build_structured_row(
                    self.SOURCE, calls, user_msg.get("content", ""), day_str, dt_str
                )
            ]
        except Exception:
            return []
