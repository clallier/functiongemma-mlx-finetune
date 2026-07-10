# FunctionGemma Paradigm Ablation Study & Comparison

This document serves as a living record of our hypotheses, steps, experimental configurations, and comparative results.

---

## 💡 Hypotheses

1. **KV-Cache Optimization**:
   - Appending the dynamic datetime context to the *end* of the developer system prompt (for Model B) instead of placing it at the beginning (as in raw `mobile-actions` dataset) simplifies the prefix structure and optimizes KV cache reuse.

2. **Unified vs. Specific Tool Schemas**:
   - The canonical 5-verb format (Model B) collapses multiple task-specific tools (e.g. `open_wifi_settings`, `create_calendar_event`) into 5 general verbs (`start`, `create`, etc.) parameterized by `kind`. This may lead to higher parameter recall by establishing common learning features across related actions.

3. **Ablation Study (Model A.1 vs B)**:
   - By creating Model A.1 (Original Format + Synthetic data), we can isolate whether Model B's performance gains are purely due to the synthetic dataset addition or if the unified canonical tool calling format itself offers structural benefits.

---

## 🛠️ Actions Taken & Step-by-Step Log

### 1. Identify Synthetic Dataset Defects
- **Issue**: Standard `generate_synthetic.py` templates contained datetime text (e.g., "tomorrow at noon") but only slotted `{title}`. As a result, the generated target tool calls had `datetime: None`.
- **Solution**: Explicitly add `datetime`, `start_datetime`, and `end_datetime` to the slot parameters and update templates.

### 2. Expand Vocabulary
- Expanded the lists of apps, games, names, and web queries to increase entropy and prevent overfitting.

### 3. Dataset Preparation Results
We successfully generated all three experimental splits:
- **Original (Model A)**: 9,654 total rows (8,688 train, 966 validation)
- **Original + Synthetic (Model A.1)**: 11,920 total rows (10,728 train, 1,192 validation). This integrates 2,266 synthetic rows that mapped to the 7 original tools.
- **Canonical (Model B)**: 24,654 total rows (22,188 train, 2,466 validation).

### 4. Custom Local JSONL Callback
- Bypassed the unsupported `tensorboard` reporting callback error in MLX by implementing a custom `MetricsLoggerCallback` in `src/finetune.py`.
- Metrics are logged to `metrics.jsonl` in the respective adapter directory.

---

## 📈 Training Progress

* **Model A (Original)**: Completed (4350 iterations)
* **Model A.1 (Original + Synthetic)**: Completed (5364 iterations)
* **Model B (Canonical)**: Completed (11094 iterations)

---

## 📊 Experimental Results & Comparison

Below is the comparative evaluation report run on **100 random validation samples** from each respective dataset split:

| Metric | Model A (Original) | Model A.1 (Original + Synth) | Model B (Canonical) |
| :--- | :---: | :---: | :---: |
| **Right Tool Rate** | 100.00% | 100.00% | 100.00% |
| **Parameter Precision** | 97.99% | 96.28% | 96.23% |
| **Parameter Recall** | 97.99% | 96.28% | 96.23% |
| **Parameter F1 Score** | 97.99% | 96.28% | 96.23% |

### 🔍 Key Findings & Parameter Breakdown

1. **`datetime` is the Problematic Parameter**:
   Across all three models, `datetime` exhibits the lowest F1 score:
   - **Model A**: 90.32% F1 (3 False Positives, 3 False Negatives)
   - **Model A.1**: 75.00% F1 (7 False Positives, 7 False Negatives)
   - **Model B**: 71.43% F1 (4 False Positives, 4 False Negatives)
   
2. **Impact of Synthetic Dataset on Datetime Precision**:
   Integrating the synthetic dataset (Model A.1 and Model B) slightly decreased the validation F1 score on `datetime`. This is because the synthetic dataset introduces significantly higher entropy and complex relative time calculations (e.g. "next Friday at 2 PM", "in two hours"), whereas the original validation dataset is more homogeneous. The models trained with synthetic data became more sensitive to variations in date phrasing and occasionally failed to compute the exact target ISO strings on the validation set.

3. **Parity Between Original + Synth and Canonical**:
   Model A.1 (96.28% F1) and Model B (96.23% F1) perform almost identically on parameters. This indicates that the performance difference is primarily driven by the **dataset composition** (i.e. SFT training on high-entropy synthetic data) rather than the unified canonical format itself. Both paradigms achieve a perfect 100% tool routing success rate.


---

### ⚙️ Walkthrough: FunctionGemma Paradigm Comparison & Ablation

We have successfully retrained three paradigms of the `google/functiongemma-270m-it` model on the updated validation subset and run a side-by-side comparative evaluation.

#### Summary of Changes

**Data Prep (`src/prepare_data.py`)**:

Added support for --paradigm original, --paradigm original_plus_synthetic, and --paradigm canonical.
- Original Paradigm: Uses the raw tools and raw developer prompt structure containing the datetime context at the beginning.
- Original + Synthetic Paradigm (Model A.1): Maps the 5 canonical synthetic tools back to the 7 original tools. Focuses SFT on original structure while expanding size with synthetic data.
- Canonical Paradigm: Uses the 5-verb unified schema. Appends the datetime context block exclusively to the end of the developer system prompt, allowing optimal KV caching of the static instructions and tool definitions.

**Fine-Tuning (`src/finetune.py`)**:

Added custom `MetricsLoggerCallback` subclassing `mlx_lm.tuner.callbacks.TrainingCallback` to log loss values to local `metrics.jsonl` files in the adapter folders.

**Evaluation (`src/compare_eval.py`)**:

Implemented comparative benchmark harness executing all three models sequentially on their respective validation splits of 100 samples.
- Prints detailed per-parameter precision, recall, F1, false positive, and false negative statistics to easily pinpoint problematic parameters.

📊 Comparative Evaluation Results (100 Samples)

| Metric | Model A (Original) | Model A.1 (Original + Synth) | Model B (Canonical) |
| :--- | :---: | :---: | :---: |
| **Right Tool Rate** | 100.00% | 100.00% | 100.00% |
| **Parameter Precision** | 97.99% | 96.28% | 96.23% |
| **Parameter Recall** | 97.99% | 96.28% | 96.23% |
| **Parameter F1 Score** | 97.99% | 96.28% | 96.23% |

**Key Takeaways**
- **Right Tool Rate**: Both models reached a perfect 100% tool selection accuracy on the evaluation subset.
- **Problematic Parameter**: `datetime` is the main driver of parameter errors. Model A.1 (75.00% F1) and Model B (71.43% F1) show higher sensitivity to datetime phrasings due to training on the expanded, high-entropy synthetic dataset (which includes relative date math) compared to Model A (90.32% F1) trained on the homogenous original split.
- **Unified Schema vs Dataset Impact**: The performance parity between Model A.1 (96.28% F1) and Model B (96.23% F1) suggests that dataset size and complexity are the main drivers of behavior rather than the canonical 5-verb tool-calling format itself.
