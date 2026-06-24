"""Tests for dataset scraper conversions.

Validates that raw conversation structures from Glaive and Hermes split and map cleanly.
"""

from datasets import Dataset

from src.data.scraper import GlaiveScraper, HermesScraper


class TestGlaiveScraper:
    """Tests for GlaiveScraper.

    1. High-level role:
       Validates that Glaive assistant formats and tools lists parse to standard schemas.

    2. Arguments:
       None.

    3. Return types:
       An instance of TestGlaiveScraper.

    4. Potential errors:
       AssertionError: If parser breaks.

    5. Examples on how to use it:
       Run via pytest command.
    """

    def test_valid_row_returns_canonical(self, glaive_row: dict) -> None:
        """A valid glaive row must produce a canonical structured row."""
        result = GlaiveScraper()._transform_row(glaive_row)
        assert len(result) > 0
        assert len(result[0]["tools"]) == 5
        assert len(result[0]["messages"]) == 4

    def test_valid_row_maps_to_weather(self, glaive_row: dict) -> None:
        """get_weather must map to ('search', 'weather')."""
        result = GlaiveScraper()._transform_row(glaive_row)
        assert len(result) > 0
        args = result[0]["messages"][2]["tool_calls"][0]["function"]["arguments"]
        assert result[0]["messages"][2]["tool_calls"][0]["function"]["name"] == "search"
        assert args["kind"] == "weather"

    def test_missing_functioncall_returns_none(self) -> None:
        """A glaive row without <functioncall> must return empty list."""
        row = {
            "system": "Use them if required - []",
            "chat": "USER: Hi\nASSISTANT: Hello!",
        }
        assert len(GlaiveScraper()._transform_row(row)) == 0

    def test_scrape_returns_dataset(self, glaive_row: dict) -> None:
        """GlaiveScraper.scrape must return a Dataset."""
        ds = Dataset.from_list([glaive_row, glaive_row])
        result = GlaiveScraper().scrape(ds)
        assert isinstance(result, Dataset)
        assert len(result) == 2


class TestHermesScraper:
    """Tests for HermesScraper.

    1. High-level role:
       Validates that Hermes assistant turns and system prompts map correctly.

    2. Arguments:
       None.

    3. Return types:
       An instance of TestHermesScraper.

    4. Potential errors:
       AssertionError: If parser breaks.

    5. Examples on how to use it:
       Run via pytest command.
    """

    def test_valid_row_returns_canonical(self, hermes_row: dict) -> None:
        """A valid hermes row must produce a canonical structured row."""
        result = HermesScraper()._transform_row(hermes_row)
        assert len(result) > 0
        assert len(result[0]["tools"]) == 5
        assert len(result[0]["messages"]) == 4

    def test_valid_row_maps_to_map(self, hermes_row: dict) -> None:
        """navigate_to must map to ('start', 'map')."""
        result = HermesScraper()._transform_row(hermes_row)
        assert len(result) > 0
        fn = result[0]["messages"][2]["tool_calls"][0]["function"]
        assert fn["name"] == "start"
        assert fn["arguments"]["kind"] == "map"

    def test_no_system_turn_returns_none(self) -> None:
        """A hermes row without a system turn must return empty list."""
        row = {"conversations": [{"from": "human", "value": "Hi"}]}
        assert len(HermesScraper()._transform_row(row)) == 0
