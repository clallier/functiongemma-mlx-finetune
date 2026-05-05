import json
import re
import types
from pathlib import Path
from tqdm import tqdm
from mlx_lm import load, generate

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

def score_match(prediction, target):
    """
    Simple scoring logic:
    1. Perfect Match: Function name and raw args string are identical.
    2. Name Match: Only the function name matches.
    """
    pred_calls = extract_calls(prediction)
    target_calls = extract_calls(target)
    
    if not pred_calls or not target_calls:
        return 0.0, 0.0
    
    # Compare first call for simplicity (matching cookbook evaluation)
    p = pred_calls[0]
    t = target_calls[0]
    
    name_match = (p["name"] == t["name"])
    # We strip whitespace for the exact match to be robust to formatting
    exact_match = name_match and (p["args"].strip() == t["args"].strip())
    
    return float(exact_match), float(name_match)

def run_evaluation():
    model_path = "google/functiongemma-270m-it"
    adapter_path = "adapters"
    valid_file = "data/valid.jsonl"
    
    print(f"Loading model and adapters from {adapter_path}...")
    model, tokenizer = load(model_path, adapter_path=adapter_path)
    
    if not Path(valid_file).exists():
        print(f"Error: {valid_file} not found. Run prepare_data.py first.")
        return

    results = []
    with open(valid_file, "r") as f:
        samples = [json.loads(line) for line in f]
    
    # We'll evaluate a subset if the dataset is too large for a quick check
    eval_limit = 100 
    samples = samples[:eval_limit]
    
    print(f"Evaluating on {len(samples)} samples...")
    
    perfect_matches = 0
    name_matches = 0
    
    for i, item in enumerate(tqdm(samples)):
        prompt = item["prompt"]
        target = item["completion"]
        
        # Generate model response
        # Using temp 0 for deterministic evaluation
        response = generate(
            model, 
            tokenizer, 
            prompt=prompt, 
            max_tokens=256, 
            verbose=False
        )
        
        exact, name = score_match(response, target)
        perfect_matches += exact
        name_matches += name
        
        # Log a few examples for the user to see
        if i < 3:
            print(f"\n--- Example {i+1} ---")
            print(f"Prompt Sample: {prompt[-100:]}...") # Show end of prompt
            print(f"Target: {target}")
            print(f"Model : {response}")
            print(f"Match : {'Perfect' if exact else 'Name Only' if name else 'None'}")

    # Final stats
    perfect_acc = (perfect_matches / len(samples)) * 100
    name_acc = (name_matches / len(samples)) * 100
    
    print("\n" + "="*30)
    print("      EVALUATION REPORT")
    print("="*30)
    print(f"Samples Evaluated : {len(samples)}")
    print(f"Perfect Matches    : {perfect_acc:.2f}%")
    print(f"Function Name Only : {name_acc:.2f}%")
    print("="*30)

if __name__ == "__main__":
    run_evaluation()
