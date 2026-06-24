"""Dataset pipeline for coordinating multi-source dataset loading.

Provides `DatasetPipeline`, which registers dataset loaders by source name
and merges their outputs into a single Dataset via concatenation.
"""

from pathlib import Path

from datasets import Dataset, concatenate_datasets

from src.data.loader import (
    load_glaive_ds,
    load_hermes_ds,
    load_mobile_actions_ds,
    load_synthetic_ds,
)


class DatasetPipeline:
    """ETL pipeline coordinating multi-source dataset loading and merging.

    1. High-level role:
       Holds a registry of named loader callables (each returning a Dataset).
       Supports dependency injection for testability. When run with a filter,
       only the matching loader is called. Without a filter, all loaders run
       and their results are concatenated into a single Dataset.

    2. Arguments:
       loaders (dict[str, Callable[[], Dataset]] | None):
           Optional map of source name to loader callable.
           Defaults to the four production loaders.

    3. Return types:
       An instance of DatasetPipeline.

    4. Potential errors:
       None at construction time.

    5. Examples on how to use it:
       >>> pipeline = DatasetPipeline()
       >>> ds = pipeline.run("glaive")
    """

    def __init__(self, loaders: dict | None = None) -> None:
        self._loaders = loaders or {
            "glaive": load_glaive_ds,
            "hermes": load_hermes_ds,
            "mobile_actions": load_mobile_actions_ds,
            "synthetic": load_synthetic_ds(Path("data/synthetic.jsonl")),
        }

    def run(self, filter_dataset: str | None = None) -> Dataset:
        """Runs the pipeline, loading and concatenating the selected datasets.

        1. High-level role:
           Calls each loader whose key matches filter_dataset (or all loaders
           when filter_dataset is None), then concatenates results with
           concatenate_datasets.

        2. Arguments:
           filter_dataset (str | None): Source key to select, or None for all.

        3. Return types:
           Dataset: Combined dataset from the selected loaders.

        4. Potential errors:
           ValueError: If no loaders match the given filter.

        5. Examples on how to use it:
           >>> ds = DatasetPipeline().run()
           >>> ds = DatasetPipeline().run("hermes")
        """
        selected = [
            loader()
            for name, loader in self._loaders.items()
            if filter_dataset is None or name == filter_dataset
        ]
        if not selected:
            raise ValueError(f"No loader found for filter: {filter_dataset!r}")
        return concatenate_datasets(selected)
