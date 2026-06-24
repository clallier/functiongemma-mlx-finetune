import marimo

__generated_by_class__ = "Marimo"
app = marimo.App(width="medium", github_src="https://github.com/marimo-team/marimo")


@app.cell
def _():
    import json
    import re
    from pathlib import Path

    import marimo as mo

    from src.data.schema import CANONICAL_PARAMS
    from src.evaluate import (
        calculate_arg_metrics,
        extract_calls,
        score_match,
    )

    return (
        CANONICAL_PARAMS,
        Path,
        calculate_arg_metrics,
        extract_calls,
        json,
        mo,
        re,
        score_match,
    )


@app.cell
def _(mo):
    mo.md(
        """
        # 🧪 05 - FunctionGemma Evaluation Playbook
        Interactive evaluation harness for the fine-tuned FunctionGemma-270m model.
        Configure the adapter path and sample limit, then run the evaluation to inspect
        match metrics and browse per-sample errors.
        """
    )
    return


# ---------------------------------------------------------------------------
# Cell 1 — Configuration
# ---------------------------------------------------------------------------


@app.cell
def _(mo):
    adapter_path_input = mo.ui.text(
        value="adapters",
        label="Adapter Path",
        placeholder="adapters",
    )
    sample_limit_slider = mo.ui.slider(
        start=10,
        stop=500,
        step=10,
        value=50,
        label="Sample Limit",
    )
    run_button = mo.ui.run_button(label="▶ Run Evaluation")

    mo.vstack([
        mo.hstack([adapter_path_input, sample_limit_slider], justify="start", align="end"),
        run_button,
    ])
    return adapter_path_input, run_button, sample_limit_slider


# ---------------------------------------------------------------------------
# Cell 2 — Load model (only when button is pressed)
# ---------------------------------------------------------------------------


@app.cell
def _(adapter_path_input, mo, run_button):
    mo.stop(not run_button.value)

    from mlx_lm import load  # noqa: PLC0415

    _adapter = adapter_path_input.value or "adapters"
    _model_path = "google/functiongemma-270m-it"

    with mo.status.spinner(
        title=f"Loading model from **{_model_path}** with adapters `{_adapter}`…"
    ):
        _loaded = load(_model_path, adapter_path=_adapter)

    model, tokenizer = _loaded[0], _loaded[1]
    mo.callout(mo.md(f"✅ Model loaded — adapter: `{_adapter}`"), kind="success")
    return model, tokenizer


# ---------------------------------------------------------------------------
# Cell 3 — Load validation samples
# ---------------------------------------------------------------------------


@app.cell
def _(Path, json, mo, run_button, sample_limit_slider):
    mo.stop(not run_button.value)

    _valid_file = Path("data/valid.jsonl")
    if not _valid_file.exists():
        mo.stop(
            True,
            mo.callout(
                mo.md("⚠️ `data/valid.jsonl` not found. Run `prepare_data.py` first."), kind="warn"
            ),
        )

    with open(_valid_file) as _f:
        _all_samples = [json.loads(line) for line in _f]

    samples = _all_samples[: sample_limit_slider.value]
    mo.callout(
        mo.md(f"📂 Loaded **{len(samples)}** samples (out of {len(_all_samples)} total)"),
        kind="info",
    )
    return (samples,)


# ---------------------------------------------------------------------------
# Cell 4 — Run evaluation loop
# ---------------------------------------------------------------------------


@app.cell
def _(calculate_arg_metrics, extract_calls, mo, model, samples, score_match, tokenizer):
    from mlx_lm import generate  # noqa: PLC0415

    _results = []
    _perf, _act, _name_score = 0.0, 0.0, 0.0
    _tp, _fp, _fn = 0, 0, 0

    with mo.status.progress_bar(total=len(samples), title="Evaluating…") as _bar:
        for _item in samples:
            _response = generate(
                model, tokenizer, prompt=_item["prompt"], max_tokens=256, verbose=False
            )
            _exact, _active, _n_match = score_match(_response, _item["completion"])
            _perf += _exact
            _act += _active
            _name_score += _n_match

            _pred_calls = extract_calls(_response)
            _target_calls = extract_calls(_item["completion"])
            _cur_tp, _cur_fp, _cur_fn = calculate_arg_metrics(_pred_calls, _target_calls)
            _tp += _cur_tp
            _fp += _cur_fp
            _fn += _cur_fn

            _match_label = (
                "✅ Perfect"
                if _exact
                else "🟡 Active-Only"
                if _active
                else "🔵 Name Only"
                if _n_match
                else "❌ None"
            )
            _results.append({
                "match": _match_label,
                "target": _item["completion"],
                "prediction": _response,
                "tp": _cur_tp,
                "fp": _cur_fp,
                "fn": _cur_fn,
                "prompt_tail": _item["prompt"][-120:],
            })
            _bar.update()

    eval_results = _results
    totals = {
        "perf": _perf,
        "act": _act,
        "name": _name_score,
        "tp": _tp,
        "fp": _fp,
        "fn": _fn,
        "total": len(samples),
    }
    mo.callout(mo.md("✅ Evaluation complete"), kind="success")
    return eval_results, totals


# ---------------------------------------------------------------------------
# Cell 5 — Summary metrics
# ---------------------------------------------------------------------------


@app.cell
def _(mo, totals):
    _t = totals
    _n = _t["total"]

    _p_acc = (_t["perf"] / _n * 100) if _n else 0.0
    _a_acc = (_t["act"] / _n * 100) if _n else 0.0
    _n_acc = (_t["name"] / _n * 100) if _n else 0.0
    _prec = _t["tp"] / (_t["tp"] + _t["fp"]) if (_t["tp"] + _t["fp"]) > 0 else 0.0
    _rec = _t["tp"] / (_t["tp"] + _t["fn"]) if (_t["tp"] + _t["fn"]) > 0 else 0.0
    _f1 = 2 * _prec * _rec / (_prec + _rec) if (_prec + _rec) > 0 else 0.0

    mo.md(
        f"""
        ## 📊 Evaluation Report — {_n} samples

        | Metric | Value |
        | :--- | ---: |
        | **Perfect Matches** | {_p_acc:.2f}% |
        | **Active-Only Matches** | {_a_acc:.2f}% |
        | **Function Name Only** | {_n_acc:.2f}% |

        ### Active-Argument Level Metrics

        | | Value |
        | :--- | ---: |
        | **Precision** | {_prec * 100:.2f}% |
        | **Recall** | {_rec * 100:.2f}% |
        | **F1 Score** | {_f1 * 100:.2f}% |
        | True Positives | {_t["tp"]} |
        | False Positives | {_t["fp"]} |
        | False Negatives | {_t["fn"]} |
        """
    )
    return


# ---------------------------------------------------------------------------
# Cell 6 — Error browser (only mismatches)
# ---------------------------------------------------------------------------


@app.cell
def _(eval_results, mo):
    _errors = [r for r in eval_results if r["match"] != "✅ Perfect"]

    return mo.md(
        f"## 🔍 Error Browser — {len(_errors)} mismatches out of {len(eval_results)} samples"
    )


@app.cell
def _(eval_results, mo):
    _errors = [r for r in eval_results if r["match"] != "✅ Perfect"]
    mo.stop(not _errors, mo.md("🎉 No errors — all samples matched perfectly!"))

    filter_dropdown = mo.ui.dropdown(
        options=["All", "🟡 Active-Only", "🔵 Name Only", "❌ None"],
        value="All",
        label="Filter by match type",
    )
    filter_dropdown
    return (filter_dropdown,)


@app.cell
def _(eval_results, filter_dropdown, mo):
    _errors = [r for r in eval_results if r["match"] != "✅ Perfect"]
    mo.stop(not _errors)

    _filtered = (
        _errors
        if filter_dropdown.value == "All"
        else [r for r in _errors if r["match"] == filter_dropdown.value]
    )

    _table_data = [
        {
            "Match": r["match"],
            "TP": r["tp"],
            "FP": r["fp"],
            "FN": r["fn"],
            "Target": r["target"],
            "Prediction": r["prediction"],
        }
        for r in _filtered
    ]

    error_table = mo.ui.table(
        data=_table_data,
        label=f"Mismatches ({len(_filtered)} shown)",
        pagination=True,
        selection="single",
    )
    error_table
    return (error_table,)


# ---------------------------------------------------------------------------
# Cell 7 — Detail view for selected error row
# ---------------------------------------------------------------------------


@app.cell
def _(error_table, eval_results, mo):
    _errors = [r for r in eval_results if r["match"] != "✅ Perfect"]
    mo.stop(not _errors)
    mo.stop(not error_table.value)

    _sel = error_table.value[0]
    return mo.md(
        f"""
        ### 🔎 Selected Sample Detail

        **Match**: {_sel["Match"]} &nbsp;|&nbsp; TP: `{_sel["TP"]}` &nbsp;FP: `{_sel["FP"]}` &nbsp;FN: `{_sel["FN"]}`

        **Target**
        ```
        {_sel["Target"]}
        ```

        **Prediction**
        ```
        {_sel["Prediction"]}
        ```
        """
    )


if __name__ == "__main__":
    app.run()
