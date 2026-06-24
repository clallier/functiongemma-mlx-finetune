"""Models and dataclasses for dataset exploration.

Provides the `DatasetStats` class to collect and structure telemetry and metrics
scanned from various function-calling datasets.
"""

from collections import Counter
from dataclasses import dataclass, field


@dataclass
class DatasetStats:
    """Holds computed statistics for a function calling dataset.

    1. High-level role:
       Encapsulates counts, sets of unique names, turn distributions, and error
       tracking collected when auditing, parsing, or scanning datasets.

    2. Arguments / Fields:
       columns (list[str]): List of column names in the dataset. Defaults to empty list.
       total_rows (int): The total number of rows scanned. Defaults to 0.
       unique_fns (set[str]): Set of all unique function names found. Defaults to empty set.
       unique_params (set[str]): Set of all unique parameter names found. Defaults to empty set.
       turns_dist (Counter): Counter mapping user turn counts to frequencies. Defaults to Counter().
       tools_per_row (Counter): Counter mapping tool counts per row to frequencies.
         Defaults to Counter().
       malformed_rows (int): Number of rows that failed to parse correctly. Defaults to 0.

    3. Return types:
       An instance of DatasetStats.

    4. Potential errors:
       No custom errors raised under normal construction.

    5. Examples on how to use it:
       >>> stats = DatasetStats(total_rows=10)
       >>> stats.unique_fns.add("get_weather")
       >>> print(stats.total_rows)
       10
    """

    columns: list[str] = field(default_factory=list)
    total_rows: int = 0
    unique_fns: set[str] = field(default_factory=set)
    unique_params: set[str] = field(default_factory=set)
    turns_dist: Counter = field(default_factory=Counter)
    tools_per_row: Counter = field(default_factory=Counter)
    malformed_rows: int = 0
