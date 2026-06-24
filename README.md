# FunctionGemma-270M MLX Fine-tuning 🏜️🦾

This repository contains a complete pipeline to fine-tune **functiongemma-270m-it** for high-performance function calling on Apple Silicon using the **MLX** framework. The model is specifically optimized for mobile actions and exported for cross-platform use in **Kotlin Multiplatform (KMP)** apps.

## 📊 Performance Results
| Metric | Result |
| :--- | :--- |
| **Perfect Match Accuracy** | **90.00%** |
| **Tool Selection Accuracy** | **100.00%** |
| **Inference Speed (Mac Mini)** | ~260 tokens/sec |
| **Memory Footprint** | ~7GB (Training) / <1GB (Inference) |

## 🚀 Quick Start

### 1. Environment Setup
```bash
# Install dependencies using uv
uv sync --all-extras
```

### 2. Run the Pipeline
```bash
# 1. Prepare the dataset (Mobile Actions)
uv run python src/prepare_data.py

# 2. Start Fine-tuning (LoRA)
uv run python src/finetune.py

# 3. Evaluate the results
uv run python src/evaluate.py

# 4. Fuse weights & Export for Mobile
uv run python -m mlx_lm.fuse --model google/functiongemma-270m-it --adapter-path adapters --save-path fused_model
uv run python src/export.py
```

## 📱 Mobile Integration (KMP)

For the best performance, we use a "Split" architecture in Kotlin Multiplatform:

### Android Target (`srcAndroidMain`)
*   **Format:** `function_gemma.tflite`
*   **Library:** Use the **LiteRT (TensorFlow Lite)** runtime.
*   **Implementation:** Load the `.tflite` file and use the `Interpreter` to run inference on the GPU delegate.

### iOS Target (`srcIosMain`)
*   **Format:** `fused_model/` folder (MLX format)
*   **Library:** Use the **[mlx-swift](https://github.com/ml-explore/mlx-swift)** library via a Kotlin-Objective-C bridge.
*   **Implementation:** Load the model directory directly. This provides native performance on Apple's Metal/Neural Engine with the exact same speed as the local MLX scripts.

### 📝 Prompting Template
To maintain 90%+ accuracy, you **must** use the following chat template in your app logic:
```text
<bos><start_of_turn>user
{user_query}<end_of_turn>
<start_of_turn>model
<start_function_call>
```

## 🛠️ Project Structure
*   `src/prepare_data.py`: Fetches and formats the `google/mobile-actions` dataset.
*   `src/finetune.py`: LoRA fine-tuning logic using `mlx_lm.lora`.
*   `src/evaluate.py`: Benchmark script using official Google Cookbook scoring.
*   `src/export.py`: Cross-platform LiteRT export script.
*   `fused_model/`: Standalone model weights (LoRA merged).

## 🍏 Testing in Xcode
To test the `fused_model` visually on iOS:
1. Open the [MLX Swift Examples](https://github.com/ml-explore/mlx-swift-examples) LLM project.
2. In the "Model Configuration", select "Local Directory".
3. Point it to the `fused_model/` path.
4. Run the app on your device to see the function calling in action!
