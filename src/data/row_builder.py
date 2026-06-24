"""Pure functions for building structured dataset rows.

All functions are stateless, deterministic, and side-effect-free.
They produce the target structured-row format:

    {
        "tools": [<5 canonical tool dicts>],
        "messages": [developer, user, assistant, datetime]
    }

This module depends only on schema.py and has no I/O.
"""

from src.data.schema import (
    CANONICAL_PARAMS,
    PARAM_DESCRIPTIONS,
    TOOL_ACTIVE_PARAMS,
    TOOL_DESCRIPTIONS,
)

# ---------------------------------------------------------------------------
# Tool builders
# ---------------------------------------------------------------------------


def build_param_property(verb: str, param: str) -> dict | None:
    """Builds a single parameter property entry for a tool definition.

    Returns a dict with 'type' and 'description' if the param is active
    for the given verb, otherwise returns None (unused slot).

    Args:
        verb (str): One of the 5 canonical verbs.
        param (str): A canonical parameter name.

    Returns:
        dict | None: {'type': 'STRING', 'description': '...'} or None.

    Examples:
        >>> build_param_property("search", "query")
        {'type': 'STRING', 'description': 'The search query or keywords.'}
        >>> build_param_property("stop", "query")
        None
    """
    if param not in TOOL_ACTIVE_PARAMS[verb]:
        return None
    desc = PARAM_DESCRIPTIONS.get(param, {}).get(verb, f"The {param.replace('_', ' ')}.")
    return {"type": "STRING", "description": desc}


def build_tool_entry(verb: str) -> dict:
    """Builds a complete canonical tool entry for the given verb.

    Produces the full 15-param properties dict, with None for inactive params.

    Args:
        verb (str): One of: 'search', 'create', 'send', 'start', 'stop'.

    Returns:
        dict: A tool entry with shape:
            {'function': {'name': verb, 'description': ...,
                          'parameters': {'type': 'OBJECT',
                                         'properties': {...15 keys...},
                                         'required': ['kind']}}}

    Raises:
        KeyError: If verb is not one of the 5 canonical verbs.

    Examples:
        >>> t = build_tool_entry("stop")
        >>> list(t["function"]["parameters"]["properties"].keys())
        ['kind', 'query', 'text', ...]
        >>> t["function"]["parameters"]["properties"]["query"]
        None
    """
    properties = {param: build_param_property(verb, param) for param in CANONICAL_PARAMS}
    return {
        "function": {
            "name": verb,
            "description": TOOL_DESCRIPTIONS[verb],
            "parameters": {
                "type": "OBJECT",
                "properties": properties,
                "required": ["kind"],
            },
        }
    }


def build_canonical_tools() -> list[dict]:
    """Returns the fixed list of all 5 canonical tool entries.

    This list is identical for every row in the dataset — the model always
    sees all available verbs regardless of which one is called.

    Returns:
        list[dict]: Ordered list of 5 tool entries (search, create, send, start, stop).

    Examples:
        >>> tools = build_canonical_tools()
        >>> len(tools)
        5
        >>> [t["function"]["name"] for t in tools]
        ['search', 'create', 'send', 'start', 'stop']
    """
    return [build_tool_entry(verb) for verb in TOOL_ACTIVE_PARAMS]


# ---------------------------------------------------------------------------
# Argument builders
# ---------------------------------------------------------------------------


def build_arguments(verb: str, kind: str, mapped_args: dict) -> dict:
    """Builds the canonical arguments dict for a tool call.

    Starts from a dict of already-mapped canonical param → value pairs,
    injects 'kind', pads all unused canonical params with None, and
    stringifies all non-None values for Arrow schema consistency.

    Args:
        verb (str): The canonical verb being called.
        kind (str): The kind discriminator value (e.g. 'flight', 'email').
        mapped_args (dict): Canonical param → value pairs (only active params).

    Returns:
        dict: Full 15-param arguments dict. All values are str or None
              to ensure consistent Arrow schema inference across rows.

    Examples:
        >>> build_arguments("search", "flight", {"source": "NYC", "destination": "LHR"})
        {'kind': 'flight', 'query': None, 'text': None, ..., 'source': 'NYC', ...}
    """
    args: dict[str, str | None] = {param: None for param in CANONICAL_PARAMS}
    args["kind"] = kind
    for param, value in mapped_args.items():
        if param in args and value is not None:
            args[param] = str(value)  # stringify to ensure homogeneous Arrow type
    return args


# ---------------------------------------------------------------------------
# Message builders
# ---------------------------------------------------------------------------


def build_developer_message() -> dict:
    """Returns the fixed developer system message.

    Returns:
        dict: {'role': 'developer', 'content': '...', 'tool_calls': None}
    """
    return {
        "role": "developer",
        "content": "You are a model that can do function calling with the following functions",
        "tool_calls": None,
    }


def build_user_message(query: str) -> dict:
    """Returns a user message dict.

    Args:
        query (str): The user's natural-language request.

    Returns:
        dict: {'role': 'user', 'content': query, 'tool_calls': None}
    """
    return {"role": "user", "content": query, "tool_calls": None}


def build_assistant_message(calls: list[dict]) -> dict:
    """Returns the assistant message containing the tool calls.

    High level role: Builds the tool calls list for the assistant message.

    Args:
        calls (list[dict]): A list of dicts, each with 'verb', 'kind', 'mapped_args' keys.

    Returns:
        dict: {'role': 'assistant', 'content': None, 'tool_calls': [...]}
    """
    tool_calls = []
    for call in calls:
        arguments = build_arguments(call["verb"], call["kind"], call["mapped_args"])
        tool_calls.append({"function": {"name": call["verb"], "arguments": arguments}})
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": tool_calls,
    }


def build_datetime_message(day: str, dt: str) -> dict:
    """Returns the datetime context message appended at the end of messages.

    Args:
        day (str): Day of week string (e.g. 'Monday').
        dt (str): ISO datetime string (e.g. '2024-08-18T20:15:44').

    Returns:
        dict: {
            'role': 'datetime',
            'content': 'Monday, 2024-08-18T20:15:44+0200',
            'tool_calls': None
        }
    """
    return {
        "role": "datetime",
        "content": f"{day}, {dt}+0200",
        "tool_calls": None,
    }


# ---------------------------------------------------------------------------
# Row builder
# ---------------------------------------------------------------------------


def build_structured_row(
    source: str,
    calls: list[dict],
    query: str,
    day: str,
    dt: str,
) -> dict:
    """Assembles a complete structured dataset row with multiple tool calls.

    High level role: Natively supports lists of tool calls for parallel tool calling.
    The source field is mandatory so every row is always fully identified at
    construction time — no caller needs to stamp it afterwards.
    The split label (train/validation) is intentionally omitted: it is expressed
    via HuggingFace DatasetDict keys at upload time, not as a column value.

    Args:
        source (str): Dataset origin tag (e.g. 'glaive', 'synthetic').
        calls (list[dict]): List of dicts containing {'verb', 'kind', 'mapped_args'}.
        query (str): The user's natural-language request string.
        day (str): Day of week for the datetime message.
        dt (str): ISO datetime string for the datetime message.

    Returns:
        dict: Structured row with 'source', 'tools', and 'messages' keys.
    """
    return {
        "source": source,
        "tools": build_canonical_tools(),
        "messages": [
            build_developer_message(),
            build_user_message(query),
            build_assistant_message(calls),
            build_datetime_message(day, dt),
        ],
    }
