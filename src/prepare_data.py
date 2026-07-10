"""CLI entrypoint for dataset preparation.

Loads, formats, and splits datasets into train/validation JSONL files
using Gemma's chat template format.
"""

import argparse
import json
import os
import random
import traceback

from src.data.pipeline import DatasetPipeline


def _format_tools_declarations(tools: list) -> list[str]:
    """Formats function declarations into serialized JSON schema strings.

    High level role: Encodes function parameters recursively matching Gemma formats,
    omitting quotation marks around specific structural keys to match conventions.

    Args:
        tools (list): List of tool dictionary definitions.

    Returns:
        list[str]: Serialized function declaration tags.
    """
    decls = []
    for t in tools:
        fn = t.get("function", {})
        decl_json = json.dumps(fn.get("parameters", {}))
        for k in ["properties", "type", "description", "required"]:
            decl_json = decl_json.replace(f'"{k}"', k)
        decls.append(
            f"<start_function_declaration>declaration:{fn['name']}"
            f"{decl_json}<end_function_declaration>"
        )
    return decls


def _build_prompt_string(
    dev_content: str,
    decls: list[str],
    datetime_msg: dict | None,
    user_content: str,
) -> str:
    """Constructs the prompt string matching Gemma's turn structure.

    High level role: Combines the system/developer declarations and context
    together with user turn content into standard chat format.

    Args:
        dev_content (str): Developer system message text.
        decls (list[str]): Formatted tool declarations.
        datetime_msg (dict | None): Contextual datetime message.
        user_content (str): User turn message content.

    Returns:
        str: Formatted system and user prompt block.
    """
    dt_suffix = f"\nWe are {datetime_msg['content']}" if datetime_msg else ""
    return (
        f"<bos><start_of_turn>developer\n"
        f"{dev_content}{''.join(decls)}{dt_suffix}<end_of_turn>\n"
        f"<start_of_turn>user\n{user_content}<end_of_turn>\n"
        f"<start_of_turn>model\n"
    )


def _format_assistant_call(assistant_msg: dict | None) -> str:
    """Formats assistant function call and serializes active call arguments.

    High level role: Extracts targets and values and serializes active arguments
    into standard function call blocks, completely omitting None values.

    Args:
        assistant_msg (dict | None): The assistant role message with tool call values.

    Returns:
        str: Serialized function call string.
    """
    if not assistant_msg or not assistant_msg.get("tool_calls"):
        return ""
    calls_str = []
    for tool_call in assistant_msg["tool_calls"]:
        fn_call = tool_call.get("function", {})
        sorted_args = sorted(fn_call.get("arguments", {}).items(), key=lambda x: x[0])
        args_formatted = []
        for k, v in sorted_args:
            if v is not None and v != "None":
                val_str = f"<escape>{v}<escape>" if isinstance(v, str) else str(v)
                args_formatted.append(f"{k}:{val_str}")
        args_str = "{" + ",".join(args_formatted) + "}"
        calls_str.append(
            f"<start_function_call>call:{fn_call.get('name', '')}{args_str}<end_function_call>"
        )
    return "".join(calls_str) + "<start_function_response>"


def format_row_original(row: dict) -> dict:
    """Serialises a raw row in the original format (retaining raw names/datetime).

    High level role: Prepares the prompt and completion turns for raw mobile actions.

    Args:
        row (dict): Raw dictionary row.

    Returns:
        dict: Dict containing prompt and completion fields.
    """
    messages = row.get("messages", [])
    raw_tools = row.get("tools", [])
    if isinstance(raw_tools, str):
        import json
        raw_tools = json.loads(raw_tools)
    decls = _format_tools_declarations(raw_tools)

    dev_content = next((m["content"] for m in messages if m.get("role") == "developer"), "")
    user_content = next((m["content"] for m in messages if m.get("role") == "user"), "")
    prompt = (
        f"<bos><start_of_turn>developer\n"
        f"{dev_content}{''.join(decls)}<end_of_turn>\n"
        f"<start_of_turn>user\n{user_content}<end_of_turn>\n"
        f"<start_of_turn>model\n"
    )

    assistant_msg = next((m for m in messages if m.get("role") == "assistant"), None)
    completion = _format_assistant_call(assistant_msg)

    return {"prompt": prompt, "completion": completion}


def format_row_for_gemma(row: dict) -> dict:
    """Serialises a canonical row using Gemma's chat template format.

    High level role: Prepares the prompt and completion turns for the dataset row.

    Args:
        row (dict): Canonical dictionary row.

    Returns:
        dict: Dict containing prompt and completion fields.
    """
    messages = row.get("messages", [])
    decls = _format_tools_declarations(row.get("tools", []))

    dev_content = next((m["content"] for m in messages if m.get("role") == "developer"), "")
    if "You are a model that can do function calling" in dev_content:
        dev_content = "You are a model that can do function calling with the following functions"

    user_content = next((m["content"] for m in messages if m.get("role") == "user"), "")
    datetime_msg = next((m for m in messages if m.get("role") == "datetime"), None)

    prompt = _build_prompt_string(dev_content, decls, datetime_msg, user_content)

    assistant_msg = next((m for m in messages if m.get("role") == "assistant"), None)
    completion = _format_assistant_call(assistant_msg)

    return {"prompt": prompt, "completion": completion}


def _split_and_save_data(
    all_rows,
    train_file: str,
    valid_file: str,
    format_fn,
) -> None:
    """Partitions dataset into train and validation splits and saves them as JSONL.

    High level role: Shuffles, formats, splits, and writes output files.
    Accepts any iterable of row dicts (list or Dataset).

    Args:
        all_rows: Combined dataset rows (list[dict] or Dataset).
        train_file (str): Output train path.
        valid_file (str): Output validation path.
        format_fn: Callable that formats a row.

    Returns:
        None

    Raises:
        None
    """
    rows = list(all_rows)
    random.seed(42)
    random.shuffle(rows)
    split_idx = int(len(rows) * 0.9)
    os.makedirs(os.path.dirname(train_file), exist_ok=True)
    counts = {"train": 0, "eval": 0}
    with open(train_file, "w") as f_train, open(valid_file, "w") as f_valid:
        for i, row in enumerate(rows):
            try:
                pair = format_fn(row)
                line = json.dumps(pair, ensure_ascii=False) + "\n"
                if i < split_idx:
                    f_train.write(line)
                    counts["train"] += 1
                else:
                    f_valid.write(line)
                    counts["eval"] += 1
            except Exception:
                print(f"Error formatting row {i}: {traceback.format_exc()}")
    print(f"Saved {counts['train']} examples to {train_file}")
    print(f"Saved {counts['eval']} examples to {valid_file}")


REVERSE_FUNCTION_MAP = {
    ("create", "calendar_event"): "create_calendar_event",
    ("create", "contact"): "create_contact",
    ("start", "wifi_settings"): "open_wifi_settings",
    ("send", "email"): "send_email",
    ("start", "map"): "show_map",
    ("start", "flashlight"): "turn_on_flashlight",
    ("stop", "flashlight"): "turn_off_flashlight"
}

ORIGINAL_TOOLS = [
    {
        "function": {
            "name": "turn_off_flashlight",
            "description": "Turns the flashlight off.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "body": None, "to": None, "subject": None, "query": None,
                    "last_name": None, "first_name": None, "email": None,
                    "phone_number": None, "datetime": None, "title": None
                },
                "required": None
            }
        }
    },
    {
        "function": {
            "name": "open_wifi_settings",
            "description": "Opens the Wi-Fi settings.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "body": None, "to": None, "subject": None, "query": None,
                    "last_name": None, "first_name": None, "email": None,
                    "phone_number": None, "datetime": None, "title": None
                },
                "required": None
            }
        }
    },
    {
        "function": {
            "name": "create_calendar_event",
            "description": "Creates a new calendar event.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "body": None, "to": None, "subject": None, "query": None,
                    "last_name": None, "first_name": None, "email": None,
                    "phone_number": None, "datetime": {
                        "type": "STRING",
                        "description": "The date and time of the event in the format YYYY-MM-DDTHH:MM:SS."
                    },
                    "title": {
                        "type": "STRING",
                        "description": "The title of the event."
                    }
                },
                "required": ["title", "datetime"]
            }
        }
    },
    {
        "function": {
            "name": "show_map",
            "description": "Shows a location on the map.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "body": None, "to": None, "subject": None, "query": {
                        "type": "STRING",
                        "description": "The location to search for. May be the name of a place, a business, or an address."
                    },
                    "last_name": None, "first_name": None, "email": None,
                    "phone_number": None, "datetime": None, "title": None
                },
                "required": ["query"]
            }
        }
    },
    {
        "function": {
            "name": "send_email",
            "description": "Sends an email.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "body": {
                        "type": "STRING",
                        "description": "The body of the email."
                    },
                    "to": {
                        "type": "STRING",
                        "description": "The email address of the recipient."
                    },
                    "subject": {
                        "type": "STRING",
                        "description": "The subject of the email."
                    },
                    "query": None, "last_name": None, "first_name": None, "email": None,
                    "phone_number": None, "datetime": None, "title": None
                },
                "required": ["to", "subject"]
            }
        }
    },
    {
        "function": {
            "name": "turn_on_flashlight",
            "description": "Turns the flashlight on.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "body": None, "to": None, "subject": None, "query": None,
                    "last_name": None, "first_name": None, "email": None,
                    "phone_number": None, "datetime": None, "title": None
                },
                "required": None
            }
        }
    },
    {
        "function": {
            "name": "create_contact",
            "description": "Creates a contact in the phone's contact list.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "body": None, "to": None, "subject": None, "query": None,
                    "last_name": {
                        "type": "STRING",
                        "description": "The last name of the contact."
                    },
                    "first_name": {
                        "type": "STRING",
                        "description": "The first name of the contact."
                    },
                    "email": {
                        "type": "STRING",
                        "description": "The email address of the contact."
                    },
                    "phone_number": {
                        "type": "STRING",
                        "description": "The phone number of the contact."
                    },
                    "datetime": None, "title": None
                },
                "required": ["first_name", "last_name"]
            }
        }
    }
]


def map_canonical_to_original(row: dict) -> dict | None:
    """Converts a canonical row (like from synthetic data) to the original format.

    Returns None if the tool call contains a tool outside the 7 original ones.
    """
    messages = row.get("messages", [])

    # 1. Extract tool calls from the assistant message
    assistant_msg = next((m for m in messages if m.get("role") == "assistant"), None)
    if not assistant_msg or not assistant_msg.get("tool_calls"):
        return None

    mapped_tool_calls = []
    for tc in assistant_msg["tool_calls"]:
        fn = tc.get("function", {})
        verb = fn.get("name")
        args = fn.get("arguments", {})
        kind = args.get("kind")

        key = (verb, kind)
        if key not in REVERSE_FUNCTION_MAP:
            return None

        orig_name = REVERSE_FUNCTION_MAP[key]

        # Map arguments back
        mapped_args = {}
        for k, v in args.items():
            if k == "kind":
                continue
            if orig_name == "send_email":
                if k == "text":
                    mapped_args["body"] = v
                elif k == "destination":
                    mapped_args["to"] = v
                else:
                    mapped_args[k] = v
            elif orig_name == "show_map":
                if k == "destination" or k == "query":
                    mapped_args["query"] = v
                else:
                    mapped_args[k] = v
            else:
                mapped_args[k] = v

        mapped_tool_calls.append({
            "function": {
                "name": orig_name,
                "arguments": mapped_args
            }
        })

    # 2. Build the original messages
    user_content = next((m["content"] for m in messages if m.get("role") == "user"), "")
    datetime_msg = next((m for m in messages if m.get("role") == "datetime"), None)

    dt = "2025-01-01T12:00:00"
    day = "Wednesday"
    if datetime_msg:
        dt_content = datetime_msg["content"]
        lines = dt_content.split("\n")
        for line in lines:
            if line.startswith("We are "):
                dt = line.replace("We are ", "").strip()
            elif line.startswith("Day of week is "):
                day = line.replace("Day of week is ", "").strip()

    dev_content = f"Current date and time given in YYYY-MM-DDTHH:MM:SS format: {dt}\nDay of week is {day}\n\nYou are a model that can do function calling with the following functions:"

    orig_messages = [
        {"role": "developer", "content": dev_content},
        {"role": "user", "content": user_content},
        {"role": "assistant", "tool_calls": mapped_tool_calls}
    ]

    return {
        "source": "synthetic_mapped",
        "tools": ORIGINAL_TOOLS,
        "messages": orig_messages
    }


def _parse_args() -> argparse.Namespace:
    """Parses command-line arguments for dataset filtering.

    High level role: Configures and extracts filter parameters from CLI.

    Returns:
        argparse.Namespace: Extracted arguments namespace.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--filter-dataset", type=str, default=None)
    parser.add_argument(
        "--paradigm",
        type=str,
        choices=["original", "canonical", "original_plus_synthetic"],
        default="canonical",
        help="Whether to prepare data using the original, canonical, or original_plus_synthetic paradigm."
    )
    return parser.parse_args()


def prepare_data(filter_dataset: str | None = None, paradigm: str = "canonical") -> None:
    """Main execution function to load, parse, merge, and split source datasets.

    High level role: Runs the entire ETL pipeline and saves results.

    Args:
        filter_dataset (str | None): Specific source key name to isolate.
        paradigm (str): Paradigm to format under ('original', 'canonical', or 'original_plus_synthetic').

    Returns:
        None.
    """
    from datasets import Dataset

    if paradigm == "original":
        print("📁 Loading raw mobile-actions dataset for the original paradigm...")
        raw_path = "data/tmp/mobile_actions/train/data-00000-of-00001.arrow"
        if not os.path.exists(raw_path):
            print(f"Error: {raw_path} not found. Running download first...")
            from src.data.download_datasets import download_datasets
            download_datasets()
        all_rows = Dataset.from_file(raw_path)
        format_fn = format_row_original
        train_file = "data/original/train.jsonl"
        valid_file = "data/original/valid.jsonl"
    elif paradigm == "original_plus_synthetic":
        print("📁 Loading raw mobile-actions dataset + mapped synthetic for original_plus_synthetic...")
        raw_path = "data/tmp/mobile_actions/train/data-00000-of-00001.arrow"
        if not os.path.exists(raw_path):
            print(f"Error: {raw_path} not found. Running download first...")
            from src.data.download_datasets import download_datasets
            download_datasets()
        mobile_ds = Dataset.from_file(raw_path)
        all_rows = list(mobile_ds)

        from src.data.loader import load_synthetic_ds
        from pathlib import Path
        synthetic_ds = load_synthetic_ds(Path("data/synthetic.jsonl"))

        mapped_count = 0
        for row in synthetic_ds:
            mapped = map_canonical_to_original(row)
            if mapped is not None:
                all_rows.append(mapped)
                mapped_count += 1
        print(f"✨ Successfully mapped {mapped_count} synthetic rows to original format.")

        format_fn = format_row_original
        train_file = "data/original_plus_synthetic/train.jsonl"
        valid_file = "data/original_plus_synthetic/valid.jsonl"
    else:
        print("📁 Loading canonical datasets (mobile_actions + synthetic)...")
        from src.data.loader import load_mobile_actions_ds, load_synthetic_ds
        from pathlib import Path
        loaders = {
            "mobile_actions": load_mobile_actions_ds,
            "synthetic": lambda: load_synthetic_ds(Path("data/synthetic.jsonl")),
        }
        all_rows = []
        for name, loader in loaders.items():
            if filter_dataset is None or name == filter_dataset:
                ds = loader()
                all_rows.extend(list(ds))
        format_fn = format_row_for_gemma
        train_file = "data/canonical/train.jsonl"
        valid_file = "data/canonical/valid.jsonl"

    print(f"📦 Combined total dataset size: {len(all_rows)} rows")
    _split_and_save_data(all_rows, train_file, valid_file, format_fn)


if __name__ == "__main__":
    args = _parse_args()
    prepare_data(args.filter_dataset, args.paradigm)
