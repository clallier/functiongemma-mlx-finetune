import marimo

__generated_with = "0.23.8"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from src.exploration.analyzer import DistributionAnalyzer

    return DistributionAnalyzer, mo


@app.cell
def _(mo):
    mo.md("""
    # 📈 04. Verb & Parameter Distributions in training dataset
    Analyze, aggregate, and visualize the frequencies of verbs and active parameters 
    inside the prepared JSONL fine-tuning dataset files.
    """)
    return


@app.cell
def _(mo):
    # Select which split to analyze
    split_dropdown = mo.ui.dropdown(
        options=["data/train.jsonl", "data/valid.jsonl"],
        value="data/train.jsonl",
        label="Select Dataset Split File",
    )
    return (split_dropdown,)


@app.cell
def _(DistributionAnalyzer, mo, split_dropdown):
    from pathlib import Path

    project_root = Path(__file__).parent.parent.parent
    filepath = project_root / split_dropdown.value
    analyzer = DistributionAnalyzer(project_root)

    try:
        verb_counts, param_counts, total_calls = analyzer.analyze(filepath)
    except Exception as e:
        verb_counts, param_counts, total_calls = {}, {}, 0
        mo.md(f"⚠️ **Error loading file**: {e}")
    return filepath, param_counts, total_calls, verb_counts


@app.cell
def _(filepath, mo, total_calls):
    mo.stop(total_calls == 0)
    mo.md(
        f"""
        ### 📊 Split Overview: `{filepath.name}`
        - **Total Successful Conversions**: **{total_calls}**
        """
    )
    return


@app.cell
def _(mo, total_calls, verb_counts):
    mo.stop(total_calls == 0)

    # Form distribution charts
    verb_data = [
        {
            "Verb": k,
            "Count": v,
            "Percentage": f"{(v / total_calls * 100):.1f}%",
        }
        for k, v in sorted(verb_counts.items(), key=lambda x: x[1], reverse=True)
    ]

    mo.md(
        f"""
        #### 🏷️ Verbs Frequency Distribution
        {mo.ui.table(verb_data, pagination=True)}
        """
    )
    return


@app.cell
def _(mo, param_counts, total_calls):
    mo.stop(total_calls == 0)

    param_data = [
        {
            "Parameter": k,
            "Count": v,
            "Percentage": f"{(v / total_calls * 100):.1f}%",
        }
        for k, v in sorted(param_counts.items(), key=lambda x: x[1], reverse=True)
    ]

    mo.md(
        f"""
        #### ⚙️ Active Parameters Frequency Distribution
        {mo.ui.table(param_data, pagination=True)}
        """
    )
    return


if __name__ == "__main__":
    app.run()
