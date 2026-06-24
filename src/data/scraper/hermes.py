"""Hermes dataset scraper implementation.

Provides the `HermesScraper` class to extract single-turn samples from Hermes.
"""

import json
import re
from typing import Any

from src.data.scraper.base import BaseScraper


class HermesScraper(BaseScraper):
    """Extracts and splits canonical rows from NousResearch/hermes-function-calling-v1.

    1. High-level role:
       Extracts `<tool_call>` strings from NousResearch conversational turns,
       decodes parameters, and aligns arguments to the standardized system schema.

    2. Arguments:
       None.

    3. Return types:
       An instance of HermesScraper.

    4. Potential errors:
       None.

    5. Examples on how to use it:
       >>> scraper = HermesScraper()
    """

    SOURCE = "hermes"

    def _parse_and_map_hermes_turn(
        self,
        turn_value: str,
        user_query: str,
    ) -> dict | None:
        """Parses a single Hermes assistant turn and builds a canonical row.

        1. High-level role:
           Decodes assistant turn blocks inside tool tags and produces mapped rows.

        2. Arguments:
           turn_value (str): Assistant turn message string.
           user_query (str): Query context text.

        3. Return types:
           Optional[dict]: Clean row representation or None.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> row = scraper._parse_and_map_hermes_turn(value, query)
        """
        tc_match = re.search(
            r"<tool_call>\s*(.*?)\s*</tool_call>",
            turn_value,
            re.DOTALL,
        )
        if not tc_match:
            return None
        try:
            tc = json.loads(tc_match.group(1).strip())
            return self._build_canonical_row(
                tc["name"],
                user_query,
                tc.get("arguments", {}),
            )
        except Exception:
            return None

    def _transform_row(self, row: Any) -> list[dict]:
        """Converts one hermes row to structured rows.

        1. High-level role:
           Splits multi-turn conversation lists into standalone user/assistant turns.

        2. Arguments:
           row (Any): Hermes dataset record.

        3. Return types:
           list[dict]: Canonical list of structured rows.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> scraper._transform_row(row)
        """
        convs = row.get("conversations", [])
        if len(convs) < 3 or convs[0].get("from") != "system":
            return []

        results = []
        user_query = None

        for turn in convs[1:]:
            role = turn.get("from", "")
            value = turn.get("value", "")
            if role == "human":
                user_query = value.strip()
            elif role == "gpt" and "<tool_call>" in value and user_query:
                canon = self._parse_and_map_hermes_turn(value, user_query)
                if canon:
                    results.append(canon)
        return results
