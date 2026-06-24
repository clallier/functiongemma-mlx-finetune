import argparse
import types

from mlx_lm import lora

LORA_CONFIG_DEFAULTS = {
    "model": "google/functiongemma-270m-it",
    "train": True,
    "fine_tune_type": "lora",
    "optimizer": "adamw",
    "optimizer_config": {
        "adam": {},
        "adamw": {},
        "muon": {},
        "sgd": {},
        "adafactor": {},
    },
    "data": "data",
    "seed": 0,
    "num_layers": 16,
    "batch_size": 4,
    "iters": 4350,
    "val_batches": 25,
    "learning_rate": 1e-5,
    "steps_per_report": 10,
    "steps_per_eval": 100,
    "resume_adapter_file": None,
    "adapter_path": "adapters",
    "save_every": 500,
    "test": False,
    "test_batches": 500,
    "max_seq_length": 2048,
    "config": None,
    "grad_checkpoint": True,
    "grad_accumulation_steps": 1,
    "clear_cache_threshold": 0,
    "lr_schedule": None,
    "lora_parameters": {
        "rank": 16,
        "alpha": 32,
        "dropout": 0.05,
        "scale": 20.0,
    },
    "mask_prompt": True,
    "report_to": None,
    "project_name": "functiongemma-finetune",
}


def _get_lora_args() -> types.SimpleNamespace:
    """Constructs the exact training configuration namespace for MLX LoRA training.

    High level role: Creates custom configurations matching the cookbook.

    Returns:
        types.SimpleNamespace: Configured arguments for the lora runner.

    Raises:
        None
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-path", type=str, default="adapters")
    parsed = parser.parse_args()

    cfg = dict(LORA_CONFIG_DEFAULTS)
    cfg["adapter_path"] = parsed.adapter_path
    return types.SimpleNamespace(**cfg)


def main() -> None:
    """Main execution entrypoint to configure and trigger MLX LoRA training.

    High level role: Bootstraps and kicks off adapter training.
    """
    args = _get_lora_args()
    print("🚀 Starting Fine-tuning with MLX...")
    print(f"Model: {args.model}")
    print(f"Masking Prompt: {args.mask_prompt}")
    print(f"Adapter Path: {args.adapter_path}")
    lora.run(args)


if __name__ == "__main__":
    main()
