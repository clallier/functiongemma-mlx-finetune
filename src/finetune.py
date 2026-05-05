import types
import os
from mlx_lm import lora

def main():
    # Configuration precisely matching mlx_lm.lora.CONFIG_DEFAULTS
    # This prevents the repeated 'AttributeError' by providing all expected fields.
    args = types.SimpleNamespace(
        model="google/functiongemma-270m-it",
        train=True,
        fine_tune_type="lora",
        optimizer="adamw",
        optimizer_config={
            "adam": {},
            "adamw": {},
            "muon": {},
            "sgd": {},
            "adafactor": {},
        },
        data="data",
        seed=0,
        num_layers=16,           # Number of layers to fine-tune (Default 16)
        batch_size=4,
        iters=4350,              # ~2 Epochs
        val_batches=25,
        learning_rate=1e-5,      # Matching Google Cookbook
        steps_per_report=10,
        steps_per_eval=100,
        resume_adapter_file=None,
        adapter_path="adapters",
        save_every=500,
        test=False,
        test_batches=500,
        max_seq_length=2048,
        config=None,
        grad_checkpoint=True,
        grad_accumulation_steps=1,
        clear_cache_threshold=0,
        lr_schedule=None,
        lora_parameters={
            "rank": 16,
            "alpha": 32,
            "dropout": 0.05,
            "scale": 20.0,
        },
        mask_prompt=True,
        report_to=None,
        project_name="functiongemma-finetune",
    )

    print("🚀 Starting Fine-tuning with MLX...")
    print(f"Model: {args.model}")
    print(f"Masking Prompt: {args.mask_prompt}")
    
    # Run the MLX LoRA training loop
    lora.run(args)

if __name__ == "__main__":
    main()
