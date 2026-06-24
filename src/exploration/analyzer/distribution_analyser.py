"""Distribution analyzers for completions.

Provides `DistributionAnalyzer` to scan frequency profiles of verbs and parameters.
"""

import json
import re
import traceback
from collections import Counter
from pathlib import Path


class DistributionAnalyzer:
    """Analyzes distributions of verbs and active parameters in completion fields.

    1. High-level role:
       Reads custom target JSONL datasets, parses `call:verb{parameters}` target structures,
       and maps frequency profiles for verbs and active params.

    2. Arguments:
       project_root (Path): Path to the project root directory.

    3. Return types:
       An instance of DistributionAnalyzer.

    4. Potential errors:
       None.

    5. Examples on how to use it:
       >>> from pathlib import Path
       >>> analyzer = DistributionAnalyzer(Path("."))
    """

    def __init__(self, project_root: Path) -> None:
        """Initializes analyzer with project root path.

        1. High-level role:
           Stores project root directory path reference.

        2. Arguments:
           project_root (Path): Path to project root.

        3. Return types:
           None.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> analyzer = DistributionAnalyzer(Path("."))
        """
        self.project_root = project_root

    def analyze(self, filepath: Path) -> tuple[Counter, Counter, int]:
        """Reads the JSONL dataset and aggregates verb/parameter frequencies.

        1. High-level role:
           Loops through lines in JSONL, triggers extraction, and aggregates frequency counters.

        2. Arguments:
           filepath (Path): Path to JSONL dataset.

        3. Return types:
           tuple[Counter, Counter, int]: (verb_counts, param_counts, total_calls)

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> verb_c, param_c, total = analyzer.analyze(filepath)
        """
        verb_counts = Counter()
        param_counts = Counter()
        if not filepath.exists():
            return verb_counts, param_counts, 0

        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                self._process_line(line, verb_counts, param_counts)
        return verb_counts, param_counts, sum(verb_counts.values())

    def parse_call_details(self, completion: str) -> tuple[str, list[str]]:
        """Extracts called verb and active parameter keys from model completion.

        1. High-level role:
           Applies regex templates to decompose FunctionGemma's custom call string.

        2. Arguments:
           completion (str): Model function call target string.

        3. Return types:
           tuple[str, list[str]]: (verb, active_params)

        4. Potential errors:
           ValueError: If missing the canonical call structure.

        5. Examples on how to use it:
           >>> verb, params = analyzer.parse_call_details("call:create{kind:alarm}")
        """
        from src.data.schema import CANONICAL_PARAMS

        m = re.search(r"call:(\w+)\{(.*?)\}", completion, re.DOTALL)
        if not m:
            raise ValueError("Missing call block")
        verb = m.group(1)
        args_str = m.group(2)
        pattern = r"\b(" + "|".join(CANONICAL_PARAMS) + r"):(<escape>.*?</escape>|[^,}]+)"
        pairs = re.findall(pattern, args_str)
        active_params = [k for k, v in pairs if v != "None"]
        return verb, active_params

    def _process_line(self, line: str, verb_counts: Counter, param_counts: Counter) -> None:
        """Processes a single line from the dataset JSONL file.

        1. High-level role:
           Helper to extract call parameters from single-line JSON structure.

        2. Arguments:
           line (str): Raw JSONL line.
           verb_counts (Counter): Counter for verbs.
           param_counts (Counter): Counter for parameters.

        3. Return types:
           None.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> analyzer._process_line(line, verb_counts, param_counts)
        """
        try:
            row = json.loads(line)
            verb, params = self.parse_call_details(row["completion"])
            verb_counts[verb] += 1
            for p in params:
                param_counts[p] += 1
        except Exception:
            print(f"Error processing line: {line}. Exception: {traceback.format_exc()}")
