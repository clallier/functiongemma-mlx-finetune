import argparse
import json
import re
from tqdm import tqdm
from mlx_lm import load, generate

# Regex for extracting call:func_name{args}
CALL_RE = re.compile(r"call:(\w+)\{(.*?)\}")


def extract_calls(text: str) -> list[dict]:
    """Extracts function calls and arguments from model text."""
    matches = CALL_RE.findall(text)
    calls = []
    for fn_name, args_str in matches:
        args_str = args_str.replace("<escape>", "").replace("</escape>", "")
        calls.append({"name": fn_name, "args": args_str})
    return calls


def parse_arguments_to_dict(args_str: str) -> dict:
    """Parses key:value comma-separated arguments into a dictionary, filtering out None."""
    pairs = re.findall(r"(\w+):([^,]*)(?:,|$)", args_str)
    return {k.strip(): v.strip() for k, v in pairs if v.strip() != "None"}


def clean_query(q: str) -> str:
    """Cleans queries for relaxed matching."""
    q = q.lower().strip()
    for word in ["bookstore", "restaurant", "law firm", "cafe", "café", "at"]:
        q = q.replace(word, "").strip()
    q = re.sub(r"[^\w\s]", "", q)
    return q


def is_value_match(k: str, v_pred: str, v_target: str) -> bool:
    """Relaxed comparison of parameter values."""
    if k == "query":
        return clean_query(v_pred) == clean_query(v_target) or clean_query(v_pred) in clean_query(v_target) or clean_query(v_target) in clean_query(v_pred)
    if k == "phone_number":
        return re.sub(r"\D", "", v_pred) == re.sub(r"\D", "", v_target)
    return v_pred.strip() == v_target.strip()


def evaluate_prediction(pred_str: str, target_str: str, paradigm: str) -> dict:
    """Evaluates a single prediction against target based on paradigm."""
    pred_calls = extract_calls(pred_str)
    target_calls = extract_calls(target_str)

    param_details = {}

    def add_stat(k, stat_type):
        if k not in param_details:
            param_details[k] = {"tp": 0, "fp": 0, "fn": 0}
        param_details[k][stat_type] += 1

    if not pred_calls or not target_calls or len(pred_calls) != len(target_calls):
        # All predicted parameters are false positives
        for p in pred_calls:
            p_args = parse_arguments_to_dict(p["args"])
            for k in p_args.keys():
                if k != "kind":
                    add_stat(k, "fp")
        # All target parameters are false negatives
        for t in target_calls:
            t_args = parse_arguments_to_dict(t["args"])
            for k in t_args.keys():
                if k != "kind":
                    add_stat(k, "fn")
        return {
            "perfect": 0.0,
            "right_tool": 0.0,
            "tp": 0,
            "fp": sum(len(parse_arguments_to_dict(p["args"])) for p in pred_calls),
            "fn": sum(len(parse_arguments_to_dict(t["args"])) for t in target_calls),
            "param_details": param_details
        }

    perfect = 1.0 if pred_str.strip() == target_str.strip() else 0.0

    p_sorted = sorted(pred_calls, key=lambda x: x["name"])
    t_sorted = sorted(target_calls, key=lambda x: x["name"])

    right_tool_count = 0
    tp, fp, fn = 0, 0, 0

    for p, t in zip(p_sorted, t_sorted):
        if paradigm in ["original", "original_plus_synthetic"]:
            is_tool_correct = (p["name"] == t["name"])
        else:
            p_args = parse_arguments_to_dict(p["args"])
            t_args = parse_arguments_to_dict(t["args"])
            is_tool_correct = (p["name"] == t["name"]) and (p_args.get("kind") == t_args.get("kind"))

        if is_tool_correct:
            right_tool_count += 1

        p_args = parse_arguments_to_dict(p["args"])
        t_args = parse_arguments_to_dict(t["args"])

        if paradigm == "canonical":
            p_args = {k: v for k, v in p_args.items() if k != "kind"}
            t_args = {k: v for k, v in t_args.items() if k != "kind"}

        for k, v in p_args.items():
            if k in t_args and is_value_match(k, v, t_args[k]):
                tp += 1
                add_stat(k, "tp")
            else:
                fp += 1
                add_stat(k, "fp")
        for k, v in t_args.items():
            if k not in p_args or not is_value_match(k, p_args[k], v):
                fn += 1
                add_stat(k, "fn")

    right_tool_rate = right_tool_count / len(target_calls)

    return {
        "perfect": perfect,
        "right_tool": right_tool_rate,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "param_details": param_details
    }


def evaluate_model(model_name: str, adapter_path: str, dataset_path: str, paradigm: str, limit: int) -> dict:
    """Loads a model with adapters and runs evaluation loop."""
    print(f"\n🧠 Loading {model_name} from {adapter_path}...")
    model, tokenizer = load(model_name, adapter_path=adapter_path)

    samples = []
    with open(dataset_path, "r") as f:
        for line in f:
            samples.append(json.loads(line))
    samples = samples[:limit]

    print(f"📊 Running evaluation on {len(samples)} samples (paradigm: {paradigm})...")
    perfect_total = 0.0
    right_tool_total = 0.0
    tp_total, fp_total, fn_total = 0, 0, 0
    param_stats = {}

    for item in tqdm(samples):
        response = generate(model, tokenizer, prompt=item["prompt"], max_tokens=256, verbose=False)
        metrics = evaluate_prediction(response, item["completion"], paradigm)
        perfect_total += metrics["perfect"]
        right_tool_total += metrics["right_tool"]
        tp_total += metrics["tp"]
        fp_total += metrics["fp"]
        fn_total += metrics["fn"]

        # Aggregate param_details
        for k, stats in metrics.get("param_details", {}).items():
            if k not in param_stats:
                param_stats[k] = {"tp": 0, "fp": 0, "fn": 0}
            param_stats[k]["tp"] += stats["tp"]
            param_stats[k]["fp"] += stats["fp"]
            param_stats[k]["fn"] += stats["fn"]

    n = len(samples)
    precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
    recall = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # Compute parameter-level breakdowns
    param_report = {}
    for param_name, stats in param_stats.items():
        tp = stats["tp"]
        fp = stats["fp"]
        fn = stats["fn"]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        param_report[param_name] = {
            "precision": prec * 100,
            "recall": rec * 100,
            "f1": f1_score * 100,
            "fp": fp,
            "fn": fn
        }

    return {
        "perfect_match": perfect_total / n * 100,
        "right_tool": right_tool_total / n * 100,
        "precision": precision * 100,
        "recall": recall * 100,
        "f1": f1 * 100,
        "param_report": param_report
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=100, help="Number of samples to evaluate")
    args = parser.parse_args()

    # Model A: Original
    model_a_results = evaluate_model(
        model_name="google/functiongemma-270m-it",
        adapter_path="adapters_original",
        dataset_path="data/original/valid.jsonl",
        paradigm="original",
        limit=args.samples
    )

    # Model A.1: Original + Synthetic
    model_a1_results = evaluate_model(
        model_name="google/functiongemma-270m-it",
        adapter_path="adapters_original_plus_synthetic",
        dataset_path="data/original_plus_synthetic/valid.jsonl",
        paradigm="original_plus_synthetic",
        limit=args.samples
    )

    # Model B: Canonical/New
    model_b_results = evaluate_model(
        model_name="google/functiongemma-270m-it",
        adapter_path="adapters_canonical",
        dataset_path="data/canonical/valid.jsonl",
        paradigm="canonical",
        limit=args.samples
    )

    # Print Comparative Table
    print("\n" + "="*80)
    print(f"      COMPARATIVE EVALUATION REPORT ({args.samples} samples)")
    print("="*80)
    print(f"{'Metric':<25} | {'Model A (Original)':<17} | {'Model A.1 (A+Synth)':<17} | {'Model B (Canonical)':<17}")
    print("-"*80)
    print(f"{'Perfect Match Rate':<25} | {model_a_results['perfect_match']:>15.2f}% | {model_a1_results['perfect_match']:>15.2f}% | {model_b_results['perfect_match']:>15.2f}%")
    print(f"{'Right Tool Rate':<25} | {model_a_results['right_tool']:>15.2f}% | {model_a1_results['right_tool']:>15.2f}% | {model_b_results['right_tool']:>15.2f}%")
    print(f"{'Parameter Precision':<25} | {model_a_results['precision']:>15.2f}% | {model_a1_results['precision']:>15.2f}% | {model_b_results['precision']:>15.2f}%")
    print(f"{'Parameter Recall':<25} | {model_a_results['recall']:>15.2f}% | {model_a1_results['recall']:>15.2f}% | {model_b_results['recall']:>15.2f}%")
    print(f"{'Parameter F1 Score':<25} | {model_a_results['f1']:>15.2f}% | {model_a1_results['f1']:>15.2f}% | {model_b_results['f1']:>15.2f}%")
    print("="*80)

    # Print Parameter Breakdowns
    for label, res in [("Model A (Original)", model_a_results), ("Model A.1 (A+Synth)", model_a1_results), ("Model B (Canonical)", model_b_results)]:
        print(f"\n📋 Parameter Breakdown for {label}:")
        print(f"  {'Parameter Name':<18} | {'Precision':<10} | {'Recall':<10} | {'F1':<10} | {'FP (Hallucinated)':<18} | {'FN (Missing)':<12}")
        print("  " + "-"*82)
        for param_name, stats in sorted(res["param_report"].items(), key=lambda x: x[0]):
            print(f"  {param_name:<18} | {stats['precision']:>8.2f}% | {stats['recall']:>8.2f}% | {stats['f1']:>8.2f}% | {stats['fp']:>17} | {stats['fn']:>12}")


if __name__ == "__main__":
    main()
