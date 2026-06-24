import argparse
import json
import re
from pathlib import Path

from mlx_lm import generate, load
from tqdm import tqdm

from src.data.schema import CANONICAL_PARAMS

# TODO convert to a marimo app for easy visualization and debugging
# of the evaluation metrics and errors

# TODO Add slider to limit the number of samples to evaluate.

# Exact regex used in the Google Cookbook for FunctionGemma
CALL_RE = re.compile(r"call:(\w+)\{(.*?)\}")


def extract_calls(text):
    """Extracts function name and arguments using regex."""
    matches = CALL_RE.findall(text)
    calls = []
    for fn_name, args_str in matches:
        # Clean up escaped characters often found in the dataset
        args_str = args_str.replace("<escape>", "").replace("</escape>", "")
        calls.append({"name": fn_name, "args": args_str})
    return calls


def parse_active_args(args_str: str) -> dict:
    """Parses raw arguments string into a dict of active (non-None) values.

    High level role: Extracts parameters using regex and filters out 'None' values.

    Args:
        args_str (str): The raw comma-separated arguments string from the call.

    Returns:
        dict: A dictionary of key-value pairs where values are not 'None'.
    """

    pattern = r"\b(" + "|".join(CANONICAL_PARAMS) + r"):(.*?)(?:,|$)"
    pairs = re.findall(pattern, args_str)
    return {k: v.strip() for k, v in pairs if v.strip() != "None"}


def is_arg_match(k: str, v_pred: str, v_target: str) -> bool:
    """Checks if predicted value matches target,
    using relaxed matching for 'query' and 'phone_number'.

    High level role: Compares two parameter values, allowing substring matches for queries.
    """

    if k == "query":
        p = v_pred.lower().strip()
        t = v_target.lower().strip()
        for stopword in ["bookstore", "restaurant", "law firm", "cafe", "café", "at"]:
            p = p.replace(stopword, "").strip()
            t = t.replace(stopword, "").strip()
        p = re.sub(r"[^\w\s]", "", p)
        t = re.sub(r"[^\w\s]", "", t)
        return (p in t) or (t in p) or (not p and not t)
    if k == "phone_number":
        return re.sub(r"\D", "", v_pred) == re.sub(r"\D", "", v_target)
    return v_pred.strip() == v_target.strip()


def _check_call_match(p: dict, t: dict) -> tuple[bool, bool, bool]:
    """Compares single predicted call against target call."""
    if p["name"] != t["name"]:
        return False, False, False
    exact = p["args"].strip() == t["args"].strip()
    p_dict = parse_active_args(p["args"])
    t_dict = parse_active_args(t["args"])
    active = len(p_dict) == len(t_dict)
    if active:
        for k, v in t_dict.items():
            if k not in p_dict or not is_arg_match(k, p_dict[k], v):
                active = False
                break
    return exact, active, True


def score_match(prediction: str, target: str) -> tuple[float, float, float]:
    """Computes exact, active-only, and function name matches for one or more tool calls.

    High level role: Compares predicted function calls against the target parallel calls.
    """
    pred_calls = extract_calls(prediction)
    target_calls = extract_calls(target)
    if not pred_calls or not target_calls or len(pred_calls) != len(target_calls):
        return 0.0, 0.0, 0.0

    p_sorted = sorted(pred_calls, key=lambda x: x["name"])
    t_sorted = sorted(target_calls, key=lambda x: x["name"])
    matches = [_check_call_match(p, t) for p, t in zip(p_sorted, t_sorted, strict=True)]

    exact = all(m[0] for m in matches)
    active = all(m[1] for m in matches)
    name = all(m[2] for m in matches)
    return float(exact), float(active), float(name)


def _load_eval_samples(valid_file: str, limit: int | None = None) -> list[dict]:
    """Loads evaluation validation samples up to a certain limit.

    High level role: Reads validation JSONL and returns parsed samples.

    Args:
        valid_file (str): Path to valid.jsonl.
        limit (int): Max number of samples to return.

    Returns:
        list[dict]: Extracted JSON samples.
    """
    if not Path(valid_file).exists():
        print(f"Error: {valid_file} not found. Run prepare_data.py first.")
        return []
    with open(valid_file, "r") as f:
        samples = [json.loads(line) for line in f]
    return samples[:limit]


def _print_eval_sample(
    i: int,
    prompt: str,
    target: str,
    response: str,
    exact: float,
    active: float,
    name: float,
) -> None:
    """Prints evaluation progress sample details.

    High level role: Prints prompt snippet, target, prediction, and match type.
    """
    print(f"\n--- Example {i + 1} ---")
    print(f"Prompt Sample: {prompt[-100:]}...")
    print(f"Target: {target}")
    print(f"Model : {response}")
    match_status = (
        "Perfect" if exact else "Active-Only" if active else "Name Only" if name else "None"
    )
    print(f"Match : {match_status}")


def calculate_arg_metrics(pred_calls: list[dict], target_calls: list[dict]) -> tuple[int, int, int]:
    """Calculates True Positives, False Positives, and False Negatives at parameter level
    across parallel tool calls.

    High level role: Aligns function calls by name, then calculates parameter-level metrics.
    """
    tp, fp, fn = 0, 0, 0
    p_by_name = {c["name"]: parse_active_args(c["args"]) for c in pred_calls}
    t_by_name = {c["name"]: parse_active_args(c["args"]) for c in target_calls}

    for name in set(p_by_name.keys()) & set(t_by_name.keys()):
        p_args = p_by_name[name]
        t_args = t_by_name[name]
        for k, v in p_args.items():
            if k in t_args and is_arg_match(k, v, t_args[k]):
                tp += 1
            else:
                fp += 1
        for k, v in t_args.items():
            if k not in p_args or not is_arg_match(k, p_args[k], v):
                fn += 1

    for name in set(p_by_name.keys()) - set(t_by_name.keys()):
        fp += len(p_by_name[name])
    for name in set(t_by_name.keys()) - set(p_by_name.keys()):
        fn += len(t_by_name[name])

    return tp, fp, fn


def _log_eval_error(
    prompt: str,
    target: str,
    response: str,
    pred_calls: list[dict],
    target_calls: list[dict],
    tp: int,
    fp: int,
    fn: int,
) -> None:
    """Logs evaluation error details to a local JSONL file.

    High level role: Formats and appends mismatches to data/eval_errors.jsonl.
    """

    p_by_name = {c["name"]: parse_active_args(c["args"]) for c in pred_calls}
    t_by_name = {c["name"]: parse_active_args(c["args"]) for c in target_calls}
    with open("data/eval_errors.jsonl", "a") as err_f:
        err_f.write(
            json.dumps({
                "prompt": prompt,
                "target": target,
                "prediction": response,
                "cur_tp": tp,
                "cur_fp": fp,
                "cur_fn": fn,
                "fp_details": {
                    n: {
                        k: v
                        for k, v in args.items()
                        if k not in t_by_name.get(n, {}) or t_by_name[n][k] != v
                    }
                    for n, args in p_by_name.items()
                },
                "fn_details": {
                    n: {
                        k: v
                        for k, v in args.items()
                        if k not in p_by_name.get(n, {}) or p_by_name[n][k] != v
                    }
                    for n, args in t_by_name.items()
                },
            })
            + "\n"
        )


def _eval_loop(model, tokenizer, samples: list[dict]) -> tuple[float, float, float, int, int, int]:
    """Runs generative evaluation over the input samples.

    High level role: Performs greedy search, computes metrics, and logs samples.
    """
    perf, act, name = 0.0, 0.0, 0.0
    tp, fp, fn = 0, 0, 0
    for i, item in enumerate(tqdm(samples)):
        response = generate(model, tokenizer, prompt=item["prompt"], max_tokens=256, verbose=False)
        exact, active, n_match = score_match(response, item["completion"])
        perf, act, name = perf + exact, act + active, name + n_match

        pred_calls = extract_calls(response)
        target_calls = extract_calls(item["completion"])
        cur_tp, cur_fp, cur_fn = calculate_arg_metrics(pred_calls, target_calls)
        tp, fp, fn = tp + cur_tp, fp + cur_fp, fn + cur_fn

        if cur_fp > 0 or cur_fn > 0 or len(pred_calls) != len(target_calls):
            _log_eval_error(
                item["prompt"],
                item["completion"],
                response,
                pred_calls,
                target_calls,
                cur_tp,
                cur_fp,
                cur_fn,
            )

        if i < 3:
            _print_eval_sample(
                i, item["prompt"], item["completion"], response, exact, active, n_match
            )
    return perf, act, name, tp, fp, fn


def _print_evaluation_report(
    perf: float,
    act: float,
    name: float,
    total: int,
    tp: int,
    fp: int,
    fn: int,
) -> None:
    """Prints evaluation report to stdout.

    High level role: Pretty prints metrics including Precision, Recall, and F1.
    """
    p_acc = (perf / total) * 100 if total > 0 else 0.0
    a_acc = (act / total) * 100 if total > 0 else 0.0
    n_acc = (name / total) * 100 if total > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

    print(
        "\n========================================\n"
        "           EVALUATION REPORT\n"
        "========================================"
    )
    print(
        f"Samples Evaluated   : {total}\n"
        f"Perfect Matches      : {p_acc:.2f}%\n"
        f"Active-Only Matches  : {a_acc:.2f}%\n"
        f"Function Name Only   : {n_acc:.2f}%"
    )
    print(
        "----------------------------------------\n"
        "      Active-Argument Level Metrics\n"
        "----------------------------------------"
    )
    print(
        f"Precision            : {prec * 100:.2f}%\n"
        f"Recall               : {rec * 100:.2f}%\n"
        f"F1 Score             : {f1 * 100:.2f}%"
    )
    print(
        f"True Positives (TP)  : {tp}\n"
        f"False Positives (FP) : {fp}\n"
        f"False Negatives (FN) : {fn}\n"
        "========================================"
    )


def _parse_args():
    """Parses command-line arguments for evaluation.

    High level role: Configures and extracts CLI arguments.

    Returns:
        argparse.Namespace: Extracted arguments.

    Raises:
        None
    """

    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-path", type=str, default="adapters")
    return parser.parse_args()


def run_evaluation(adapter_path: str = "adapters") -> None:
    """Loads model and runs validation benchmark evaluation.

    High level role: Orchestrates evaluation flow.

    Args:
        adapter_path (str): Directory containing LoRA adapters.

    Returns:
        None

    Raises:
        None
    """
    model_path = "google/functiongemma-270m-it"
    valid_file = "data/valid.jsonl"

    print(f"Loading model and adapters from {adapter_path}...")
    model, tokenizer, *_ = load(model_path, adapter_path=adapter_path)

    Path("data/eval_errors.jsonl").unlink(missing_ok=True)
    samples = _load_eval_samples(valid_file)
    if not samples:
        return

    print(f"Evaluating on {len(samples)} samples...")
    perfect, active, name, tp, fp, fn = _eval_loop(model, tokenizer, samples)
    _print_evaluation_report(perfect, active, name, len(samples), tp, fp, fn)


if __name__ == "__main__":
    args = _parse_args()
    run_evaluation(args.adapter_path)
