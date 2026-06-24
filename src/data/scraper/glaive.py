"""Glaive dataset scraper implementation.

Provides the `GlaiveScraper` class to extract single-turn samples from Glaive.
"""

import json
import re
from typing import Any

from src.data.scraper.base import BaseScraper


class GlaiveScraper(BaseScraper):
    """Extracts and splits canonical rows from glaiveai/glaive-function-calling-v2.

    1. High-level role:
       Scans conversation strings in Glaive format, extracts `<functioncall>` triggers,
       and aligns arguments to the standardized system schema.

    2. Arguments:
       None.

    3. Return types:
       An instance of GlaiveScraper.

    4. Potential errors:
       None.

    5. Examples on how to use it:
       >>> scraper = GlaiveScraper()
    """

    SOURCE = "glaive"

    def _parse_and_map_glaive_turn(
        self,
        turn_content: str,
        user_query: str,
    ) -> dict | None:
        """Parses a single Glaive assistant turn and builds a canonical row.

        1. High-level role:
           Helper to decode target JSON content and assemble standard rows.

        2. Arguments:
           turn_content (str): The raw text content of the assistant turn.
           user_query (str): The corresponding preceding user query.

        3. Return types:
           Optional[dict]: The canonical structured row, or None if mapping fails.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> row = scraper._parse_and_map_glaive_turn(content, query)
        """
        call_match = re.search(
            r"<functioncall>\s*(.*?)(?:\s*<\|endoftext\|>|$)",
            turn_content,
            re.DOTALL,
        )
        if not call_match:
            return None
        try:
            fc = json.loads(call_match.group(1).strip())
            args = fc.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            return self._build_canonical_row(fc["name"], user_query, args)
        except Exception:
            return None

    def _transform_row(self, row: Any) -> list[dict]:
        """Converts one glaive row to structured rows.

        1. High-level role:
           Splits conversation loops into user queries and matching tool call answers.

        2. Arguments:
           row (Any): Raw glaive row.

        3. Return types:
           list[dict]: Converted list of canonical structured rows.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> scraper._transform_row(row)
        """
        system = row.get("system", "")
        chat = row.get("chat", "")
        if "Use them if required -" not in system or "<functioncall>" not in chat:
            return []

        turns = re.split(r"\b(USER|ASSISTANT):\s*", chat)
        user_query = None
        results = []

        for i in range(1, len(turns), 2):
            role = turns[i]
            content = turns[i + 1].strip() if i + 1 < len(turns) else ""

            if role == "USER":
                user_query = content.split("\n")[0].strip()
            elif role == "ASSISTANT" and "<functioncall>" in content and user_query:
                canon = self._parse_and_map_glaive_turn(content, user_query)
                if canon:
                    results.append(canon)
        return results
