"""Scouting tools to locate function call candidates.

Provides the `CandidateFinder` class to rank top function calls from datasets.
"""

import json
import re
from collections import Counter, defaultdict
from typing import Any

from datasets import Dataset


class CandidateFinder:
    """Scans and ranks top function call candidates from glaive/hermes.

    1. High-level role:
       Provides analytics to identify candidate external functions by call frequency,
       describing parameters and showing potential parameter-set overlap.

    2. Arguments:
       None.

    3. Return types:
       An instance of CandidateFinder.

    4. Potential errors:
       None.

    5. Examples on how to use it:
       >>> finder = CandidateFinder()
    """

    def __init__(self) -> None:
        """Initializes parameters frequency counters and metadata maps.

        1. High-level role:
           Creates default collectors for counts, parameter lists, and descriptions.

        2. Arguments:
           None.

        3. Return types:
           None.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> finder = CandidateFinder()
        """
        self.fn_counts: Counter = Counter()
        self.fn_params: dict[str, set[str]] = defaultdict(set)
        self.fn_descriptions: dict[str, str] = {}

    def scan_glaive(self, ds: Dataset) -> None:
        """Scans glaive rows and registers function metadata.

        1. High-level role:
           Walks Glaive records, feeding them to internal row scanning processor.

        2. Arguments:
           ds (Dataset): The loaded glaive dataset.

        3. Return types:
           None.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> finder.scan_glaive(ds)
        """
        for row in ds:
            self._process_glaive_row(row)

    def scan_hermes(self, ds: Dataset) -> None:
        """Scans hermes rows and registers function metadata.

        1. High-level role:
           Walks NousResearch/hermes dataset, registering tool usage.

        2. Arguments:
           ds (Dataset): The loaded hermes dataset.

        3. Return types:
           None.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> finder.scan_hermes(ds)
        """
        for row in ds:
            self._process_hermes_row(row)

    def get_ranked_candidates(
        self, top_n: int, existing_params: frozenset[str]
    ) -> list[dict[str, Any]]:
        """Compiles and returns a list of candidate dicts ranked by count.

        1. High-level role:
           Performs sorting and computes new parameters that do not exist yet.

        2. Arguments:
           top_n (int): Top N elements to return.
           existing_params (frozenset): Set of existing parameters.

        3. Return types:
           list[dict[str, Any]]: List of candidate dictionary entries.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> finder.get_ranked_candidates(10, frozenset(["location"]))
        """
        top_list = []
        for fn, count in self.fn_counts.most_common(top_n):
            params = self.fn_params[fn]
            new_params = params - existing_params
            desc = self.fn_descriptions.get(fn, "")
            top_list.append({
                "Function": fn,
                "Call Count": count,
                "Total Params": len(params),
                "New Params Count": len(new_params),
                "New Parameters": ", ".join(sorted(new_params)),
                "Description": desc,
            })
        return top_list

    def _update_stats(self, called: str, tools: list[dict[str, Any]]) -> None:
        """Updates internal function metadata dictionaries.

        1. High-level role:
           Stores statistics and description details for the specified function.

        2. Arguments:
           called (str): Name of the called function.
           tools (list): List of tool schemas.

        3. Return types:
           None.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> finder._update_stats("get_weather", tools)
        """
        for t in tools:
            fn = t.get("function", t)
            if fn.get("name") == called:
                self.fn_params[called].update(fn.get("parameters", {}).get("properties", {}).keys())
                self.fn_descriptions[called] = fn.get("description", "")[:80]
                break
        self.fn_counts[called] += 1

    def _process_glaive_row(self, row: Any) -> None:
        """Processes a single Glaive row.

        1. High-level role:
           Helper to extract and update called function details from Glaive's text format.

        2. Arguments:
           row (Any): Glaive row dict.

        3. Return types:
           None.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> finder._process_glaive_row(row)
        """
        system, chat = row.get("system", ""), row.get("chat", "")
        if "Use them if required - " not in system or "<functioncall>" not in chat:
            return
        try:
            tools = json.loads(system.split("Use them if required - ", 1)[1].strip())
            tools = tools if isinstance(tools, list) else [tools]
            m = re.search(r"ASSISTANT:\s*<functioncall>\s*(.*?)(?:\s*<\|endoftext\|>|$)", chat)
            if m:
                fc = json.loads(m.group(1).strip())
                called = fc.get("name", "")
                if called:
                    self._update_stats(called, tools)
        except Exception:
            return

    def _process_hermes_row(self, row: Any) -> None:
        """Processes a single Hermes row.

        1. High-level role:
           Helper to extract called function details from NousResearch/hermes message format.

        2. Arguments:
           row (Any): Hermes row dict.

        3. Return types:
           None.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> finder._process_hermes_row(row)
        """
        convs = row.get("conversations", [])
        if not convs or convs[0].get("from") != "system":
            return
        m = re.search(r"<tools>\s*(\[.*?\])\s*</tools>", convs[0].get("value", ""), re.DOTALL)
        if not m:
            return
        try:
            tools = json.loads(m.group(1))
            self._process_hermes_turns(convs[1:], tools)
        except Exception:
            return

    def _process_hermes_turns(
        self, convs: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> None:
        """Processes conversational turns sequentially for Hermes.

        1. High-level role:
           Iterates through conversation history looking for assistant tool call turns.

        2. Arguments:
           convs (list): Conversation turns.
           tools (list): Tools list.

        3. Return types:
           None.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> finder._process_hermes_turns(convs, tools)
        """
        for turn in convs:
            if turn.get("from") == "gpt" and "<tool_call>" in turn.get("value", ""):
                tc_m = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", turn["value"], re.DOTALL)
                if tc_m:
                    tc = json.loads(tc_m.group(1).strip())
                    called = tc.get("name", "")
                    self._update_stats(called, tools)
                    break
