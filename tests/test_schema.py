"""Tests for canonical schema definitions.

Validates that standard parameters, mapping ranges, and keys are correctly defined.
"""

from src.data.schema import CANONICAL_PARAMS, FUNCTION_KIND_MAP, PARAM_MAP


class TestSchema:
    """Tests for canonical schema constants.

    1. High-level role:
       Verifies correct counts of canonical parameters, ensures matching verbs exist,
       and maps original mobile keys.

    2. Arguments:
       None.

    3. Return types:
       An instance of TestSchema.

    4. Potential errors:
       AssertionError: If schemas are violated.

    5. Examples on how to use it:
       Run via pytest command.
    """

    def test_canonical_params_count(self) -> None:
        """CANONICAL_PARAMS must contain exactly 15 entries."""
        assert len(CANONICAL_PARAMS) == 15

    def test_kind_is_first_canonical_param(self) -> None:
        """'kind' must be the first canonical param (discriminator)."""
        assert CANONICAL_PARAMS[0] == "kind"

    def test_mobile_functions_all_mapped(self) -> None:
        """All 7 original mobile-actions function names must be in FUNCTION_KIND_MAP."""
        mobile_fns = [
            "create_calendar_event",
            "create_contact",
            "open_wifi_settings",
            "send_email",
            "show_map",
            "turn_on_flashlight",
            "turn_off_flashlight",
        ]
        for fn in mobile_fns:
            assert fn in FUNCTION_KIND_MAP, f"Missing mobile fn: {fn}"

    def test_function_kind_map_returns_tuples(self) -> None:
        """Every entry in FUNCTION_KIND_MAP must be a (verb, kind) pair."""
        for fn, mapping in FUNCTION_KIND_MAP.items():
            assert isinstance(mapping, tuple) and len(mapping) == 2, f"Bad mapping for {fn}"
            verb, kind = mapping
            assert verb in {"search", "create", "send", "start", "stop"}, f"Bad verb for {fn}"

    def test_param_map_covers_old_mobile_params(self) -> None:
        """Old mobile-actions param names must map to canonical ones."""
        assert PARAM_MAP["body"] == "text"
        assert PARAM_MAP["to"] == "destination"

    def test_param_map_values_are_canonical(self) -> None:
        """All PARAM_MAP values must be in CANONICAL_PARAMS."""
        for source, canonical in PARAM_MAP.items():
            assert canonical in CANONICAL_PARAMS, f"'{source}' maps to unknown '{canonical}'"
