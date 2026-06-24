"""Tests for canonical row builder operations.

Validates that tools listings, argument padding, and rows are correctly constructed.
"""

from src.data.row_builder import (
    build_arguments,
    build_canonical_tools,
    build_structured_row,
    build_tool_entry,
)


class TestRowBuilder:
    """Tests for pure row-builder functions.

    1. High-level role:
       Validates that row generation functions output accurate, padded layouts with
       standardized values.

    2. Arguments:
       None.

    3. Return types:
       An instance of TestRowBuilder.

    4. Potential errors:
       AssertionError: If row formatting is violated.

    5. Examples on how to use it:
       Run via pytest command.
    """

    def test_build_canonical_tools_count(self) -> None:
        """build_canonical_tools must return exactly 5 tool entries."""
        tools = build_canonical_tools()
        assert len(tools) == 5

    def test_build_canonical_tools_verbs(self) -> None:
        """Tool names must match the 5 canonical verbs in order."""
        tools = build_canonical_tools()
        assert [t["function"]["name"] for t in tools] == [
            "search",
            "create",
            "send",
            "start",
            "stop",
        ]

    def test_build_canonical_tools_each_has_15_params(self) -> None:
        """Every tool must expose exactly 15 param slots."""
        for tool in build_canonical_tools():
            props = tool["function"]["parameters"]["properties"]
            assert len(props) == 15, f"{tool['function']['name']} has {len(props)} params"

    def test_stop_has_only_kind_active(self) -> None:
        """'stop' tool must have all params set to None except 'kind'."""
        stop = build_tool_entry("stop")
        props = stop["function"]["parameters"]["properties"]
        for param, val in props.items():
            if param == "kind":
                assert val is not None
            else:
                assert val is None, f"stop.{param} should be None"

    def test_build_arguments_always_has_15_keys(self) -> None:
        """build_arguments must always return exactly 15 keys."""
        args = build_arguments("search", "flight", {"source": "NYC"})
        assert len(args) == 15

    def test_build_arguments_kind_is_set(self) -> None:
        """build_arguments must set 'kind' to the provided value."""
        args = build_arguments("search", "weather", {})
        assert args["kind"] == "weather"

    def test_build_arguments_stringifies_values(self) -> None:
        """build_arguments must convert non-string values to strings."""
        args = build_arguments("create", "alarm", {"datetime": 12345})
        assert args["datetime"] == "12345"

    def test_build_arguments_none_for_unused_params(self) -> None:
        """Params not in mapped_args must be None."""
        args = build_arguments("stop", "flashlight", {})
        assert args["query"] is None
        assert args["destination"] is None

    def test_build_structured_row_schema(self) -> None:
        """build_structured_row must return a valid canonical row with source."""
        calls = [{"verb": "search", "kind": "flight", "mapped_args": {"destination": "Paris"}}]
        row = build_structured_row(
            "glaive",
            calls,
            "Find flights to Paris",
            "Monday",
            "2024-08-18T10:00:00",
        )
        assert row["source"] == "glaive"
        assert len(row["tools"]) == 5
        assert len(row["messages"]) == 4
        roles = [m["role"] for m in row["messages"]]
        assert roles == ["developer", "user", "assistant", "datetime"]

    def test_build_structured_row_arguments(self) -> None:
        """build_structured_row must inject the right kind and args into assistant."""
        calls = [
            {
                "verb": "send",
                "kind": "email",
                "mapped_args": {"destination": "bob@example.com", "subject": "Hi"},
            }
        ]
        row = build_structured_row(
            "hermes",
            calls,
            "Send a message",
            "Tuesday",
            "2024-01-01T00:00:00",
        )
        args = row["messages"][2]["tool_calls"][0]["function"]["arguments"]
        assert args["kind"] == "email"
        assert args["destination"] == "bob@example.com"
        assert args["subject"] == "Hi"
        assert args["query"] is None  # inactive for 'send'
