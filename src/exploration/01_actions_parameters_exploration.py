import marimo

__generated_by_class__ = "Marimo"
app = marimo.App(width="medium", github_src="https://github.com/marimo-team/marimo")


@app.cell
def __():
    import json
    from pathlib import Path

    import marimo as mo

    from src.exploration.analyzer import (
        DatasetLoader,
        GlaiveAnalyzer,
        HermesAnalyzer,
        MobileActionsAnalyzer,
    )

    return Path, json, mo, DatasetLoader, MobileActionsAnalyzer, GlaiveAnalyzer, HermesAnalyzer


@app.cell
def __(mo):
    mo.md(
        """
        # 📊 01 - Dataset Functions & Parameters Exploration
        Scan, analyze, and compare unique functions, parameter properties, turns distributions, 
        and sample rows across `mobile_actions`, `glaive`, and `hermes`.
        """
    )
    return


@app.cell
def __(mo):
    # Select dataset
    dataset_dropdown = mo.ui.dropdown(
        options=["mobile_actions", "glaive", "hermes"],
        value="mobile_actions",
        label="Select Dataset to Analyze",
    )
    # Select max rows to scan
    size_slider = mo.ui.slider(
        start=100,
        stop=5000,
        step=100,
        value=1000,
        label="Rows to Scan",
    )

    mo.hstack([dataset_dropdown, size_slider], justify="start", align="center")
    return dataset_dropdown, size_slider


@app.cell
def __(
    dataset_dropdown,
    size_slider,
    Path,
    DatasetLoader,
    MobileActionsAnalyzer,
    GlaiveAnalyzer,
    HermesAnalyzer,
    mo,
):
    loader = DatasetLoader(Path(__file__).parent.parent.parent)
    name = dataset_dropdown.value
    size = size_slider.value

    try:
        ds = loader.load_slice(name, size)

        if name == "mobile_actions":
            analyzer = MobileActionsAnalyzer()
        elif name == "glaive":
            analyzer = GlaiveAnalyzer()
        else:
            analyzer = HermesAnalyzer()

        stats = analyzer.analyze(ds)
    except Exception as e:
        stats = None
        ds = None
        analyzer = None
        mo.md(f"⚠️ **Error loading dataset `{name}`**: {e}")

    return loader, name, size, ds, analyzer, stats


@app.cell
def __(stats, mo, name):
    mo.stop(stats is None)

    mo.md(
        f"""
        ### 📈 Scan Results: `{name}`
        
        | Metric | Value |
        | :--- | :--- |
        | **Total Scanned Rows** | {stats.total_rows} |
        | **Malformed Rows** | {stats.malformed_rows} |
        | **Unique Function Names** | {len(stats.unique_fns)} |
        | **Unique Parameters** | {len(stats.unique_params)} |
        """
    )
    return


@app.cell
def __(stats, mo):
    mo.stop(stats is None)

    fns_table = mo.ui.table(
        data=[{"Function Name": fn} for fn in sorted(stats.unique_fns)],
        label="Unique Function Names List",
        pagination=True,
    )

    params_table = mo.ui.table(
        data=[{"Parameter Name": p} for p in sorted(stats.unique_params)],
        label="Unique Parameter Properties List",
        pagination=True,
    )

    mo.hstack([fns_table, params_table], justify="space-between")
    return fns_table, params_table


@app.cell
def __(stats, mo):
    mo.stop(stats is None)

    turns_data = [{"Turns": k, "Count": v} for k, v in sorted(stats.turns_dist.items())]
    turns_table = mo.ui.table(
        data=turns_data,
        label="User Turns Distribution Table",
    )

    tools_data = [{"Tools per Row": k, "Count": v} for k, v in sorted(stats.tools_per_row.items())]
    tools_table = mo.ui.table(
        data=tools_data,
        label="Tools per Row Distribution Table",
    )

    mo.hstack([turns_table, tools_table], justify="space-between")
    return turns_data, turns_table, tools_data, tools_table


@app.cell
def __(ds, mo):
    mo.stop(ds is None or len(ds) == 0)

    sample_index = mo.ui.number(
        start=0,
        stop=len(ds) - 1,
        step=1,
        value=0,
        label=f"Sample Row Index (0 to {len(ds) - 1})",
    )

    return (sample_index,)


@app.cell
def __(ds, sample_index, json, mo):
    mo.stop(ds is None or sample_index.value >= len(ds))

    row_data = ds[sample_index.value]

    mo.md(
        f"""
        #### 🔍 Sample Inspection (Index: {sample_index.value})
        ```json
        {json.dumps(row_data, indent=2, default=str)}
        ```
        """
    )
    return (row_data,)


if __name__ == "__main__":
    app.run()
