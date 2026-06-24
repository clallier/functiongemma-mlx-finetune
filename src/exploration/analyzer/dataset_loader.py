"""Data loading helpers for dataset exploration.

Provides the `DatasetLoader` class to load cached local Arrow format datasets.
"""

from pathlib import Path

from datasets import Dataset


class DatasetLoader:
    """Safely loads locally cached Arrow datasets.

    1. High-level role:
       Finds the Arrow files under data/tmp/<name> relative to the project root
       and loads a slice of rows using HuggingFace's Dataset API.

    2. Arguments:
       project_root (Path): The root directory of the project.

    3. Return types:
       An instance of DatasetLoader.

    4. Potential errors:
       No custom errors raised under normal construction.

    5. Examples on how to use it:
       >>> from pathlib import Path
       >>> loader = DatasetLoader(Path("."))
    """

    def __init__(self, project_root: Path) -> None:
        """Initializes the loader with a project root path.

        1. High-level role:
           Stores project root directory path reference.

        2. Arguments:
           project_root (Path): The root directory of the project.

        3. Return types:
           None.

        4. Potential errors:
           None.

        5. Examples on how to use it:
           >>> loader = DatasetLoader(Path("."))
        """
        self._data_tmp = project_root / "data" / "tmp"

    def load_slice(self, name: str, size: int = 2000) -> Dataset:
        """Loads a slice of the specified Arrow dataset.

        1. High-level role:
           Reads raw local arrow files, loads dataset, and slices it up to max size.

        2. Arguments:
           name (str): Directory name of the dataset.
           size (int, optional): Max rows to load. Defaults to 2000.

        3. Return types:
           Dataset: Loaded HuggingFace dataset slice.

        4. Potential errors:
           FileNotFoundError: If the dataset file does not exist.

        5. Examples on how to use it:
           >>> ds = loader.load_slice("glaive", size=100)
        """
        arrow = self._data_tmp / name / "train" / "data-00000-of-00001.arrow"
        if not arrow.exists():
            raise FileNotFoundError(f"Arrow file not found at {arrow}")
        ds = Dataset.from_file(str(arrow))
        return ds.take(min(size, len(ds)))
