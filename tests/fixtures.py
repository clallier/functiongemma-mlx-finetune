# ruff: noqa: E501
"""Shared Pytest fixtures for dataset pipeline testing.

Provides mock dataset rows and actual tokenizers for pipeline verification.
"""

import pytest

from src.data.row_builder import build_arguments, build_canonical_tools


@pytest.fixture
def glaive_row() -> dict:
    """A minimal valid glaive row that maps to ('search', 'weather').

    1. High-level role:
       Returns raw Glaive sample structure.

    2. Arguments:
       None.

    3. Return types:
       dict: Raw Glaive record.

    4. Potential errors:
       None.

    5. Examples on how to use it:
       Passed as a fixture function argument.
    """
    return {
        "system": (
            "SYSTEM: You are a helpful assistant with access to the following functions. "
            'Use them if required -\n[{"name": "get_weather", "description": "Get weather", '
            '"parameters": {"type": "object", "properties": {"location": {"type": "string"}}}}]'
        ),
        "chat": (
            "USER: What is the weather in Paris?\n"
            'ASSISTANT: <functioncall> {"name": "get_weather", "arguments": {"location": "Paris"}} '
            "<|endoftext|>"
        ),
    }


@pytest.fixture
def hermes_row() -> dict:
    """A minimal valid hermes row that maps to ('start', 'map').

    1. High-level role:
       Returns raw NousResearch/Hermes sample structure.

    2. Arguments:
       None.

    3. Return types:
       dict: Raw Hermes record.

    4. Potential errors:
       None.

    5. Examples on how to use it:
       Passed as a fixture function argument.
    """
    return {
        "conversations": [
            {
                "from": "system",
                "value": (
                    'You have access to tools - <tools> [{"name": "navigate_to", '
                    '"description": "Navigate to a location.", '
                    '"parameters": {"type": "object", "properties": {"destination": {"type": "string"}}}}]'
                    " </tools>"
                ),
            },
            {"from": "human", "value": "Navigate to Seattle"},
            {
                "from": "gpt",
                "value": '<tool_call> {"name": "navigate_to", "arguments": {"destination": "Seattle"}} </tool_call>',
            },
        ]
    }


@pytest.fixture
def mobile_row() -> dict:
    """A minimal valid mobile-actions row (send_email) in the canonical schema.

    1. High-level role:
       Uses row builders to assemble a canonical mobile action record.

    2. Arguments:
       None.

    3. Return types:
       dict: Raw canonical mobile record.

    4. Potential errors:
       None.

    5. Examples on how to use it:
       Passed as a fixture function argument.
    """
    return {
        "tools": build_canonical_tools(),
        "messages": [
            {
                "role": "developer",
                "content": "You are a model that can do function calling with the following functions",
                "tool_calls": None,
            },
            {"role": "user", "content": "Send an email to Alice", "tool_calls": None},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "function": {
                            "name": "send",
                            "arguments": build_arguments(
                                "send",
                                "email",
                                {
                                    "destination": "alice@example.com",
                                    "subject": "Hello",
                                    "text": "Hi Alice!",
                                },
                            ),
                        }
                    }
                ],
            },
            {
                "role": "datetime",
                "content": "Friday, 2025-06-20T10:44:57+0200",
                "tool_calls": None,
            },
        ],
    }


@pytest.fixture
def sample_mobile_rows() -> list[dict]:
    """Provides sample rows representing mobile actions dataset."""
    return [
        {
            "tools": '[{"function": {"name": "send_email", "parameters": {"properties": {"body": "hello"}}}}]',
            "messages": [
                {"role": "user"},
                {"role": "assistant"},
            ],
        }
    ]


@pytest.fixture
def sample_glaive_rows() -> list[dict]:
    """Provides sample rows representing Glaive dataset."""
    return [
        {
            "system": 'Use them if required - [{"name": "get_weather", "parameters": {"properties": {"location": {}}}}]',
            "chat": 'USER: What\'s the weather?\nASSISTANT: <functioncall> {"name": "get_weather", "arguments": {"location": "Paris"}} <|endoftext|>',
        }
    ]


@pytest.fixture
def sample_hermes_rows() -> list[dict]:
    """Provides sample rows representing Hermes dataset."""
    return [
        {
            "conversations": [
                {
                    "from": "system",
                    "value": 'You have access to tools - <tools> [{"name": "navigate_to", "parameters": {"properties": {"destination": {}}}}] </tools>',
                },
                {"from": "human", "value": "Navigate to Paris"},
                {
                    "from": "gpt",
                    "value": '<tool_call> {"name": "navigate_to", "arguments": {"destination": "Paris"}} </tool_call>',
                },
            ]
        }
    ]
