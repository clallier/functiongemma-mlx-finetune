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
) -> None:
    """Partitions dataset into train and validation splits and saves them as JSONL.

    High level role: Shuffles, formats, splits, and writes output files.
    Accepts any iterable of row dicts (list or Dataset).

    Args:
        all_rows: Combined dataset rows (list[dict] or Dataset).
        train_file (str): Output train path.
        valid_file (str): Output validation path.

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
                pair = format_row_for_gemma(row)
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


def _parse_args() -> argparse.Namespace:
    """Parses command-line arguments for dataset filtering.

    High level role: Configures and extracts filter parameters from CLI.

    Returns:
        argparse.Namespace: Extracted arguments namespace.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--filter-dataset", type=str, default=None)
    return parser.parse_args()


def prepare_data(filter_dataset: str | None = None) -> None:
    """Main execution function to load, parse, merge, and split source datasets.

    High level role: Runs the entire ETL pipeline and saves results.

    Args:
        filter_dataset (str | None): Specific source key name to isolate.

    Returns:
        None.

    Examples:
        >>> prepare_data("glaive")
    """
    pipeline = DatasetPipeline()
    all_rows = pipeline.run(filter_dataset)

    print(f"📦 Combined total dataset size: {len(all_rows)} rows")
    _split_and_save_data(all_rows, "data/train.jsonl", "data/valid.jsonl")


if __name__ == "__main__":
    args = _parse_args()
    prepare_data(args.filter_dataset)
