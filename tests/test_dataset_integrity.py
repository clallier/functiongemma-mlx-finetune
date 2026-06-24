# ruff: noqa: E501
"""Integrity audits for generated output dataset files.

Scans data/train.jsonl and data/valid.jsonl, verifying correct formats,
dt strings placement, function kinds, and parameter mapping bounds.
"""

import json
import re
from pathlib import Path

from src.data.schema import CANONICAL_PARAMS, TOOL_ACTIVE_PARAMS


def _verify_prompt_datetime(p_name: str, line_idx: int, prompt: str) -> None:
    """Verifies that the prompt contains correct datetime formatting at developer turn end.

    1. High-level role:
       Applies regex patterns on prompts to ensure weekday and ISO formatting.

    2. Arguments:
       p_name (str): Filename.
       line_idx (int): Line number context.
       prompt (str): Prompt text.

    3. Return types:
       None.

    4. Potential errors:
       AssertionError: If validation fails.

    5. Examples on how to use it:
       >>> _verify_prompt_datetime("train.jsonl", 1, prompt)
    """
    assert "We are " in prompt, f"[{p_name}:{line_idx}] Missing datetime 'We are '"
    assert re.search(
        r"We are \w+, \d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[\+\-]\d{4}<end_of_turn>\s*<start_of_turn>user",
        prompt,
    ), f"[{p_name}:{line_idx}] Bad datetime format/placement"


def _verify_call_integrity(p_name: str, line_idx: int, verb: str, args: dict) -> None:
    """Verifies verb validity, kind definition, and inactive parameter bounds.

    1. High-level role:
       Ensures that no inactive parameters are present in output records.

    2. Arguments:
       p_name (str): Filename.
       line_idx (int): Line number context.
       verb (str): Canonical verb.
       args (dict): Decoded arguments map.

    3. Return types:
       None.

    4. Potential errors:
       AssertionError: If validation fails.

    5. Examples on how to use it:
       >>> _verify_call_integrity("train.jsonl", 1, "send", args)
    """
    assert verb in {"search", "create", "send", "start", "stop"}, (
        f"[{p_name}:{line_idx}] Unallowed verb: '{verb}'"
    )
    assert "kind" in args and args["kind"] not in {"None", ""}, (
        f"[{p_name}:{line_idx}] 'kind' is undefined"
    )
    active_set = TOOL_ACTIVE_PARAMS[verb]
    for k, _ in args.items():
        assert k in active_set, (
            f"[{p_name}:{line_idx}] Inactive parameter '{k}' was generated for verb '{verb}'"
        )


def _parse_call_args(args_str: str) -> dict:
    """Parses call string arguments to a clean key-value map.

    1. High-level role:
       Extracts arguments using CANONICAL_PARAMS regex mapping.

    2. Arguments:
       args_str (str): Raw string slice from the call statement.

    3. Return types:
       dict: Parsed key-value map.

    4. Potential errors:
       None.

    5. Examples on how to use it:
       >>> args = _parse_call_args("destination:Paris")
    """
    pattern = r"\b(" + "|".join(CANONICAL_PARAMS) + r"):(<escape>.*?</escape>|[^,}]+)"
    pairs = re.findall(pattern, args_str)
    args = {}
    for k, v in pairs:
        args[k] = v.replace("<escape>", "")
    return args


class TestDatasetIntegrity:
    """Rigorous tests to verify the integrity and schema correctness of generated dataset files.

    1. High-level role:
       Verifies correct file composition, datetime, allowed functions, kind, and params.

    2. Arguments:
       None.

    3. Return types:
       An instance of TestDatasetIntegrity.

    4. Potential errors:
       AssertionError: If validation fails.

    5. Examples on how to use it:
       Run via pytest command.
    """

    def test_dataset_files_adherence(self) -> None:
        """Validates datetime injection, allowed functions, kind presence, and parameter correctness."""
        paths = [Path("data/train.jsonl"), Path("data/valid.jsonl")]
        existing = [p for p in paths if p.exists()]
        if not existing:
            return

        for p in existing:
            with open(p, "r", encoding="utf-8") as f:
                for line_idx, line in enumerate(f):
                    row = json.loads(line)
                    _verify_prompt_datetime(p.name, line_idx, row["prompt"])

                    call_match = re.search(r"call:(\w+)\{(.*?)\}", row["completion"], re.DOTALL)
                    assert call_match, f"[{p.name}:{line_idx}] Missing call block"
                    verb, args_str = call_match.group(1), call_match.group(2)

                    args = _parse_call_args(args_str)
                    _verify_call_integrity(p.name, line_idx, verb, args)
