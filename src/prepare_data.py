import json
import os
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

def prepare_data():
    model_id = "google/functiongemma-270m-it"
    print(f"Loading tokenizer for {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    print("Downloading official dataset: google/mobile-actions...")
    data_file = hf_hub_download(
        repo_id="google/mobile-actions", 
        filename="dataset.jsonl", 
        repo_type="dataset"
    )
    
    # Load dataset
    dataset = load_dataset("text", data_files=data_file)["train"]
    
    os.makedirs("data", exist_ok=True)
    
    # Use the official splits from the metadata field as per the cookbook
    print("Processing and splitting based on official metadata...")
    
    train_file = "data/train.jsonl"
    valid_file = "data/valid.jsonl"
    
    counts = {"train": 0, "eval": 0}
    
    with open(train_file, "w") as f_train, open(valid_file, "w") as f_valid:
        for item in dataset:
            try:
                template_inputs = json.loads(item['text'])
                split = template_inputs.get("metadata", "train")
                
                # REPLICATING COOKBOOK LOGIC EXACTLY:
                # 1. full_text (prompt + completion)
                # 2. prompt only
                full_text = tokenizer.apply_chat_template(
                    template_inputs['messages'],
                    tools=template_inputs.get('tools'),
                    tokenize=False,
                    add_generation_prompt=False
                )
                
                prompt_text = tokenizer.apply_chat_template(
                    template_inputs['messages'][:-1],
                    tools=template_inputs.get('tools'),
                    tokenize=False,
                    add_generation_prompt=True
                )
                
                completion_text = full_text[len(prompt_text):]
                
                # Save as prompt/completion pair for MLX masking support
                line = json.dumps({
                    "prompt": prompt_text,
                    "completion": completion_text
                }) + "\n"
                
                if split == "eval":
                    f_valid.write(line)
                    counts["eval"] += 1
                else:
                    f_train.write(line)
                    counts["train"] += 1
                    
            except Exception as e:
                continue

    print(f"Saved {counts['train']} examples to {train_file}")
    print(f"Saved {counts['eval']} examples to {valid_file}")

if __name__ == "__main__":
    prepare_data()
