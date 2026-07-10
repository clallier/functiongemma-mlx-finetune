import argparse
import json
import os
import types

from mlx_lm import lora
from mlx_lm.tuner.callbacks import TrainingCallback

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


class MetricsLoggerCallback(TrainingCallback):
    """Callback to log training and validation metrics to a JSONL file."""

    def __init__(self, log_file_path: str):
        self.log_file_path = log_file_path
        os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
        # Clear previous metrics log if exists
        if os.path.exists(log_file_path):
            os.remove(log_file_path)

    def on_train_loss_report(self, train_info: dict):
        data = {
            "type": "train",
            "iteration": train_info.get("iteration"),
            "loss": train_info.get("loss"),
            "learning_rate": train_info.get("learning_rate"),
            "epoch": train_info.get("epoch"),
            "step_time": train_info.get("step_time"),
        }
        with open(self.log_file_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(data) + "\n")

    def on_val_loss_report(self, val_info: dict):
        data = {
            "type": "val",
            "iteration": val_info.get("iteration"),
            "loss": val_info.get("loss"),
        }
        with open(self.log_file_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(data) + "\n")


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
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--iters", type=int, default=4350)
    parsed = parser.parse_args()

    cfg = dict(LORA_CONFIG_DEFAULTS)
    cfg["adapter_path"] = parsed.adapter_path
    cfg["data"] = parsed.data_dir
    cfg["iters"] = parsed.iters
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

    log_file = os.path.join(args.adapter_path, "metrics.jsonl")
    callback = MetricsLoggerCallback(log_file)
    print(f"📈 Logging metrics to {log_file}")

    lora.run(args, training_callback=callback)


if __name__ == "__main__":
    main()
