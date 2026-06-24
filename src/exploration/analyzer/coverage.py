"""Coverage auditing tools for function maps.

Provides auditing facilities to match dataset entries against canonical schema maps.
"""

import json
import re
import traceback
from collections import Counter
from typing import Any

from datasets import Dataset

from src.data.scraper import BaseScraper


class CoverageScraper(BaseScraper):
    """Subclass of BaseScraper to enable access to normalization functions.

    1. High-level role:
       Exposes underlying normalization methods for audit comparisons.

    2. Arguments:
       None.

    3. Return types:
       An instance of CoverageScraper.

    4. Potential errors:
       None.

    5. Examples on how to use it:
       >>> scraper = CoverageScraper()
    """

    def _transform_row(self, row: dict[str, Any]) -> list[dict[str, Any]]:
        """Stub transform row.

        1. High-level role:
           Unused placeholder required by the abstract interface of BaseScraper.

        2. Arguments:
           row (dict): Input dataset row.

        3. Return types:
           list[dict[str, Any]]: List of parsed rows.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> scraper._transform_row(row)
        """
        return []


class CoverageAuditor:
    """Audits the mapping of function calls against the FUNCTION_KIND_MAP.

    1. High-level role:
       Normalizes function names from raw datasets to verify if they map to
       canonical function verb keys.

    2. Arguments:
       None.

    3. Return types:
       An instance of CoverageAuditor.

    4. Potential errors:
       None.

    5. Examples on how to use it:
       >>> auditor = CoverageAuditor()
    """

    def __init__(self) -> None:
        """Initializes the scraper for name normalization.

        1. High-level role:
           Creates a helper CoverageScraper instance.

        2. Arguments:
           None.

        3. Return types:
           None.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> auditor = CoverageAuditor()
        """
        self.scraper = CoverageScraper()

    def audit_glaive(self, ds: Dataset, called_fns: Counter) -> None:
        """Tally normalized functions in Glaive single-turn rows.

        1. High-level role:
           Processes Glaive records to register matching canonical names.

        2. Arguments:
           ds (Dataset): Glaive dataset.
           called_fns (Counter): Counter mapping function names to frequencies.

        3. Return types:
           None.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> auditor.audit_glaive(ds, called_fns)
        """
        for row in ds:
            self._audit_glaive_row(row, called_fns)

    def audit_hermes(self, ds: Dataset, called_fns: Counter) -> None:
        """Tally normalized functions in Hermes single-turn rows.

        1. High-level role:
           Processes Hermes records to register matching canonical names.

        2. Arguments:
           ds (Dataset): Hermes dataset.
           called_fns (Counter): Counter mapping function names to frequencies.

        3. Return types:
           None.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> auditor.audit_hermes(ds, called_fns)
        """
        for row in ds:
            self._audit_hermes_row(row, called_fns)

    def audit_summary(
        self, called_fns: Counter
    ) -> tuple[int, int, float, list[dict[str, Any]], list[dict[str, Any]]]:
        """Summarizes coverage audit results.

        1. High-level role:
           Calculates mapping rates and creates groups of mapped/unmapped functions.

        2. Arguments:
           called_fns (Counter): Frequencies of called function names.

        3. Return types:
           tuple[int, int, float, list, list]: (total, mapped, hit_rate, mapped_list, unmapped_list)

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> summary = auditor.audit_summary(called_fns)
        """
        total = sum(called_fns.values())
        mapped = 0
        mapped_list = []
        unmapped_list = []
        for k, v in called_fns.most_common():
            mapped_kind = self.scraper._map_function(k)
            if mapped_kind is not None:
                mapped += v
                mapped_list.append({
                    "Function Name": k,
                    "Call Count": v,
                    "Mapped Kind": str(mapped_kind),
                })
            else:
                unmapped_list.append({"Function Name": k, "Call Count": v})
        hit_rate = (mapped / total * 100) if total > 0 else 0.0
        return total, mapped, hit_rate, mapped_list, unmapped_list

    def _audit_glaive_row(self, row: Any, called_fns: Counter) -> None:
        """Audits a single Glaive row.

        1. High-level role:
           Helper to clean and normalize Glaive function names.

        2. Arguments:
           row (Any): Glaive row dict.
           called_fns (Counter): Stats collector.

        3. Return types:
           None.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> auditor._audit_glaive_row(row, called_fns)
        """
        system, chat = row.get("system", ""), row.get("chat", "")
        if "Use them if required - " not in system or "<functioncall>" not in chat:
            return
        if len(re.findall(r"\bUSER:", chat)) > 1:
            return
        m = re.search(r"ASSISTANT:\s*<functioncall>\s*(.*?)(?:\s*<\|endoftext\|>|$)", chat)
        if not m:
            return
        try:
            fc = json.loads(m.group(1).strip())
            name = self.scraper._normalize_fn_name(fc.get("name", ""))
            called_fns[name] += 1
        except Exception:
            print(f"Error parsing Glaive row: {row}, m:{m}. Exception: {traceback.format_exc()}")

    def _audit_hermes_row(self, row: Any, called_fns: Counter) -> None:
        """Audits a single Hermes row.

        1. High-level role:
           Helper to audit individual NousResearch/hermes conversations.

        2. Arguments:
           row (Any): Hermes row dict.
           called_fns (Counter): Stats collector.

        3. Return types:
           None.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> auditor._audit_hermes_row(row, called_fns)
        """
        convs = row.get("conversations", [])
        if not convs or convs[0].get("from") != "system":
            return
        if sum(1 for c in convs if c.get("from") == "human") > 1:
            return
        for turn in convs[1:]:
            if turn.get("from") == "gpt" and "<tool_call>" in turn.get("value", ""):
                tc_m = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", turn["value"], re.DOTALL)
                if tc_m:
                    self._parse_hermes_tool_call(tc_m.group(1), called_fns)
                break

    def _parse_hermes_tool_call(self, text: str, called_fns: Counter) -> None:
        """Parses the Hermes tool call JSON text.

        1. High-level role:
           Decodes JSON and normalizes the resulting function name.

        2. Arguments:
           text (str): Tool call JSON string.
           called_fns (Counter): Stats collector.

        3. Return types:
           None.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> auditor._parse_hermes_tool_call(text, called_fns)
        """
        try:
            tc = json.loads(text.strip())
            name = self.scraper._normalize_fn_name(tc.get("name", ""))
            called_fns[name] += 1
        except Exception:
            print(f"Error parsing Hermes tool call: {text}. Exception: {traceback.format_exc()}")
