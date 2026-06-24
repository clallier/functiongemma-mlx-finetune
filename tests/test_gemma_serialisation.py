"""Tests for Gemma input serialisation and dataset source tagging.

Validates formatted rows against chat templates and filters sources correctly.
"""

from pathlib import Path

import pytest
from datasets import Dataset

from src.data.loader import (
    load_glaive_ds,
    load_hermes_ds,
    load_mobile_actions_ds,
    load_synthetic_ds,
)
from src.data.pipeline import DatasetPipeline
from src.prepare_data import format_row_for_gemma


class TestGemmaSerialisation:
    """Tests for format_row_for_gemma serialisation output.

    1. High-level role:
       Ensures that the output contains both prompt and completion, starts with bos,
       and maps functions properly.

    2. Arguments:
       None.

    3. Return types:
       An instance of TestGemmaSerialisation.

    4. Potential errors:
       AssertionError: If formatting breaks.

    5. Examples on how to use it:
       Run via pytest command.
    """

    def test_row_to_gemma_has_prompt_and_completion(self, mobile_row: dict) -> None:
        """format_row_for_gemma must return a dict with 'prompt' and 'completion'."""
        gemma = format_row_for_gemma(mobile_row)
        assert "prompt" in gemma and "completion" in gemma

    def test_row_to_gemma_prompt_starts_with_bos(self, mobile_row: dict) -> None:
        """Gemma prompt must start with <bos>."""
        gemma = format_row_for_gemma(mobile_row)
        assert gemma["prompt"].startswith("<bos>")

    def test_row_to_gemma_completion_has_function_call(self, mobile_row: dict) -> None:
        """Gemma completion must contain <start_function_call>."""
        gemma = format_row_for_gemma(mobile_row)
        assert "<start_function_call>" in gemma["completion"]


class TestDatasetFiltering:
    """Tests for DatasetPipeline dispatch and aggregation contracts.

    1. High-level role:
       Validates that DatasetPipeline correctly dispatches to selected loaders,
       aggregates all sources when no filter is given, and does not mutate rows.

    2. Arguments:
       None.

    3. Return types:
       An instance of TestDatasetFiltering.

    4. Potential errors:
       AssertionError: If pipeline contracts are violated.

    5. Examples on how to use it:
       Run via pytest command.
    """

    def test_run_only_calls_selected_loader(self) -> None:
        """DatasetPipeline.run(source) must invoke only the matching loader.

        Verifies the dispatch contract: when a filter key is given, all other
        registered loaders must remain uncalled.  This makes the pipeline safe
        to use in partial-refresh workflows without unwanted side-effects.
        """

        calls: list[str] = []

        class _Loader:
            def __init__(self, name: str) -> None:
                self._name = name

            def __call__(self) -> Dataset:
                calls.append(self._name)
                return Dataset.from_list([{"source": self._name}])

        pipeline = DatasetPipeline(
            loaders={
                "glaive": _Loader("glaive"),
                "hermes": _Loader("hermes"),
                "mobile_actions": _Loader("mobile_actions"),
                "synthetic": _Loader("synthetic"),
            }
        )

        ds = pipeline.run("glaive")

        assert calls == ["glaive"], "Only the selected loader should be invoked"
        assert len(ds) == 1
        assert ds[0]["source"] == "glaive"

    def test_run_aggregates_all_loaders_when_no_filter(self) -> None:
        """DatasetPipeline.run(None) must call every registered loader and merge results.

        Verifies the aggregation contract: passing no filter means all sources
        contribute rows to the combined output, enabling a full dataset build.
        """
        all_sources = ["glaive", "hermes", "mobile_actions", "synthetic"]
        pipeline = DatasetPipeline(
            loaders={src: (lambda s=src: Dataset.from_list([{"source": s}])) for src in all_sources}
        )

        ds = pipeline.run(None)

        returned_sources = sorted(ds["source"])
        assert returned_sources == sorted(all_sources), "All sources must be present in output"
        assert len(ds) == len(all_sources)

    def test_run_returns_loader_output_unmodified(self) -> None:
        """DatasetPipeline.run() must not mutate the rows it receives.

        Verifies passthrough integrity: the pipeline is a coordinator, not a
        transformer.  Any row produced by a loader must be returned verbatim.
        """
        row = {"source": "hermes", "messages": [], "tools": []}
        pipeline = DatasetPipeline(loaders={"hermes": lambda: Dataset.from_list([row])})

        ds = pipeline.run("hermes")

        assert len(ds) == 1
        assert ds[0]["source"] == "hermes"

    def test_run_raises_on_unknown_filter(self) -> None:
        """DatasetPipeline.run(unknown) must raise ValueError, not silently return empty.

        Verifies the fail-fast contract: passing a nonexistent source key should
        surface immediately rather than producing a silent empty dataset.
        """
        pipeline = DatasetPipeline(
            loaders={"glaive": lambda: Dataset.from_list([{"source": "glaive"}])}
        )

        with pytest.raises(ValueError, match="No loader found"):
            pipeline.run("nonexistent")

    def test_loader_schema_integrity(self) -> None:
        """Verifies that all loader outputs have exactly metadata, tools, messages, and source keys."""

        expected_keys = {"tools", "messages", "source"}

        # 1. Glaive loader validation
        if Path("data/tmp/glaive/train/data-00000-of-00001.arrow").exists():
            ds = load_glaive_ds()
            assert len(ds) > 0
            for r in ds:
                assert set(r.keys()) == expected_keys
                assert r["source"] == "glaive"

        # 2. Hermes loader validation
        if Path("data/tmp/hermes/train/data-00000-of-00001.arrow").exists():
            ds = load_hermes_ds()
            assert len(ds) > 0
            for r in ds:
                assert set(r.keys()) == expected_keys
                assert r["source"] == "hermes"

        # 3. Mobile actions loader validation
        if Path("data/tmp/mobile_actions/train/data-00000-of-00001.arrow").exists():
            ds = load_mobile_actions_ds()
            assert len(ds) > 0
            for r in ds:
                assert set(r.keys()) == expected_keys
                assert r["source"] == "mobile_actions"

        # 4. Synthetic loader validation
        synth_path = Path("data/synthetic.jsonl")
        if synth_path.exists():
            ds = load_synthetic_ds(synth_path)
            assert len(ds) > 0
            for r in ds:
                assert set(r.keys()) == expected_keys
                assert r["source"] == "synthetic"
