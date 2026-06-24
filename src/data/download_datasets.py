import os

from datasets import load_dataset


def _download_target(dataset_name: str, output_dir: str) -> None:
    """Downloads a single dataset and saves it to a local directory.

    1. High-level role: Sub-helper for download_and_save.
    """
    try:
        ds = load_dataset(dataset_name)  # nosec B615
        ds.save_to_disk(output_dir)

        print(f"✅ Saved {dataset_name} to {output_dir}")
    except Exception as e:
        print(f"❌ Failed to download {dataset_name}: {e}")


def download_and_save() -> None:
    """Downloads the three source datasets and saves them locally for format analysis.

    1. High-level role: Fetches full Hugging Face datasets and persists them
       in structured subdirectories under data/tmp/.
    """
    os.makedirs("data/tmp", exist_ok=True)
    _download_target("google/mobile-actions", "data/tmp/mobile_actions")
    _download_target("glaiveai/glaive-function-calling-v2", "data/tmp/glaive")
    _download_target("NousResearch/hermes-function-calling-v1", "data/tmp/hermes")


if __name__ == "__main__":
    download_and_save()
