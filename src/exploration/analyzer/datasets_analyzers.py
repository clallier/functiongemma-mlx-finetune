"""Exploration analyzers for individual datasets.

Contains specialized scanners for mobile_actions, glaive, and hermes schemas.
"""

import json
import re
from typing import Any

from datasets import Dataset

from src.exploration.analyzer.dataset_stats import DatasetStats


class MobileActionsAnalyzer:
    """Analyzes the mobile-actions dataset.

    1. High-level role:
       Scans the custom mobile-actions schemas, counts turns, parameter keys,
       and tool definitions.

    2. Arguments:
       None.

    3. Return types:
       An instance of MobileActionsAnalyzer.

    4. Potential errors:
       None.

    5. Examples on how to use it:
       >>> analyzer = MobileActionsAnalyzer()
    """

    def analyze(self, ds: Dataset) -> DatasetStats:
        """Performs analytical scan on mobile-actions.

        1. High-level role:
           Loops over all records and processes each to collect aggregate stats.

        2. Arguments:
           ds (Dataset): The dataset slice to scan.

        3. Return types:
           DatasetStats: Computed statistics.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> stats = analyzer.analyze(ds)
        """
        stats = DatasetStats(columns=ds.column_names, total_rows=len(ds))
        for row in ds:
            self._parse_row(row, stats)
        return stats

    def _parse_row(self, row: Any, stats: DatasetStats) -> None:
        """Parses a single mobile-actions row to update stats.

        1. High-level role:
           Helper that parses JSON tools list and calculates conversational turn frequencies.

        2. Arguments:
           row (Any): Raw dataset row.
           stats (DatasetStats): Stats collector context.

        3. Return types:
           None.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> analyzer._parse_row(row, stats)
        """
        tools = row.get("tools", [])
        if isinstance(tools, str):
            try:
                tools = json.loads(tools)
            except Exception:
                tools = []
        stats.tools_per_row[len(tools)] += 1
        user_turns = sum(1 for m in row.get("messages", []) if m.get("role") == "user")
        stats.turns_dist[user_turns] += 1
        for tool in tools:
            fn = tool.get("function", tool)
            stats.unique_fns.add(fn.get("name", ""))
            stats.unique_params.update(fn.get("parameters", {}).get("properties", {}).keys())


class GlaiveAnalyzer:
    """Analyzes the Glaive function-calling dataset.

    1. High-level role:
       Parses and scans system tool definitions and assistant turns inside Glaive format.

    2. Arguments:
       None.

    3. Return types:
       An instance of GlaiveAnalyzer.

    4. Potential errors:
       None.

    5. Examples on how to use it:
       >>> analyzer = GlaiveAnalyzer()
    """

    def analyze(self, ds: Dataset) -> DatasetStats:
        """Performs analytical scan on Glaive.

        1. High-level role:
           Processes Glaive records to compute schema usage and turn details.

        2. Arguments:
           ds (Dataset): Glaive dataset slice.

        3. Return types:
           DatasetStats: Computed statistics.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> stats = analyzer.analyze(ds)
        """
        stats = DatasetStats(columns=ds.column_names, total_rows=len(ds))
        for row in ds:
            self._parse_row(row, stats)
        return stats

    def _parse_row(self, row: Any, stats: DatasetStats) -> None:
        """Parses a single Glaive row to update stats.

        1. High-level role:
           Helper to extract tools block from Glaive's system prompt and tally turns.

        2. Arguments:
           row (Any): Raw dataset row.
           stats (DatasetStats): Stats collector context.

        3. Return types:
           None.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> analyzer._parse_row(row, stats)
        """
        system, chat = row.get("system", ""), row.get("chat", "")
        if "Use them if required - " not in system:
            stats.malformed_rows += 1
            return
        try:
            tools = json.loads(system.split("Use them if required - ", 1)[1].strip())
            tools = tools if isinstance(tools, list) else [tools]
            for tool in tools:
                stats.unique_fns.add(tool.get("name", ""))
                stats.unique_params.update(tool.get("parameters", {}).get("properties", {}).keys())
            stats.turns_dist[len(re.findall(r"\bUSER:", chat))] += 1
        except Exception:
            stats.malformed_rows += 1


class HermesAnalyzer:
    """Analyzes the NousResearch/hermes dataset.

    1. High-level role:
       Extracts tool schemas inside `<tools>` tags and aggregates statistics.

    2. Arguments:
       None.

    3. Return types:
       An instance of HermesAnalyzer.

    4. Potential errors:
       None.

    5. Examples on how to use it:
       >>> analyzer = HermesAnalyzer()
    """

    def analyze(self, ds: Dataset) -> DatasetStats:
        """Performs analytical scan on Hermes.

        1. High-level role:
           Iterates over all Hermes records, triggering the specialized row parser.

        2. Arguments:
           ds (Dataset): Hermes dataset slice.

        3. Return types:
           DatasetStats: Computed statistics.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> stats = analyzer.analyze(ds)
        """
        stats = DatasetStats(columns=ds.column_names, total_rows=len(ds))
        for row in ds:
            self._parse_row(row, stats)
        return stats

    def _parse_row(self, row: Any, stats: DatasetStats) -> None:
        """Parses a single Hermes row to update stats.

        1. High-level role:
           Helper to locate `<tools>` block, count tool definitions, and count turns.

        2. Arguments:
           row (Any): Raw dataset row.
           stats (DatasetStats): Stats collector context.

        3. Return types:
           None.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> analyzer._parse_row(row, stats)
        """
        convs = row.get("conversations", [])
        if not convs or convs[0].get("from") != "system":
            stats.malformed_rows += 1
            return
        m = re.search(r"<tools>\s*(\[.*?\])\s*</tools>", convs[0].get("value", ""), re.DOTALL)
        if not m:
            stats.malformed_rows += 1
            return
        self._parse_hermes_tools_and_turns(m.group(1), convs, stats)

    def _parse_hermes_tools_and_turns(
        self, tools_str: str, convs: list[dict[str, Any]], stats: DatasetStats
    ) -> None:
        """Helper to parse hermes tool definitions and record turn frequencies.

        1. High-level role:
           Internally parses JSON tools list from a string.

        2. Arguments:
           tools_str (str): JSON string representing tool definitions.
           convs (list): List of conversation turn dicts.
           stats (DatasetStats): Stats tracker context.

        3. Return types:
           None.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> analyzer._parse_hermes_tools_and_turns(tools_str, convs, stats)
        """
        try:
            tools = json.loads(tools_str)
            for tool in tools:
                fn = tool.get("function", tool)
                stats.unique_fns.add(fn.get("name", ""))
                stats.unique_params.update(fn.get("parameters", {}).get("properties", {}).keys())
            stats.turns_dist[sum(1 for c in convs if c.get("from") == "human")] += 1
        except Exception:
            stats.malformed_rows += 1
