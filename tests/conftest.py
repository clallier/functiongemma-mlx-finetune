"""Pytest configuration and global fixtures registration.

Imports shared fixtures from fixtures.py so they are automatically registered.
"""

from tests.fixtures import (
    glaive_row,
    hermes_row,
    mobile_row,
    sample_glaive_rows,
    sample_hermes_rows,
    sample_mobile_rows,
)

__all__ = [
    "glaive_row",
    "hermes_row",
    "mobile_row",
    "sample_mobile_rows",
    "sample_glaive_rows",
    "sample_hermes_rows",
]
