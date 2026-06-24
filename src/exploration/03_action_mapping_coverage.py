import marimo

__generated_by_class__ = "Marimo"
app = marimo.App(width="medium", github_src="https://github.com/marimo-team/marimo")


@app.cell
def __():
    from collections import Counter
    from pathlib import Path

    import marimo as mo

    from src.exploration.analyzer import CoverageAuditor, DatasetLoader

    return Path, Counter, mo, DatasetLoader, CoverageAuditor


@app.cell
def __(mo):
    mo.md(
        """
        # 🎯 03 - Action Mapping Coverage & Hit Rate Analysis
        Find which single-turn function calls from `glaive`/`hermes` 
        are not yet mapped by `FUNCTION_KIND_MAP`, and what the overall schema hit rate is.
        """
    )
    return


@app.cell
def __(mo):
    size_slider = mo.ui.slider(
        start=500, stop=20000, step=500, value=5000, label="Dataset Scanning Limit"
    )
    return (size_slider,)


@app.cell
def __(size_slider, Path, Counter, DatasetLoader, mo):
    loader = DatasetLoader(Path(__file__).parent.parent.parent)
    called_fns = Counter()
    try:
        glaive_ds = loader.load_slice("glaive", size_slider.value)
        hermes_ds = loader.load_slice("hermes", size_slider.value)
    except Exception as e:
        glaive_ds, hermes_ds = None, None
        mo.md(f"⚠️ **Error loading datasets**: {e}")
    return loader, called_fns, glaive_ds, hermes_ds


@app.cell
def __(glaive_ds, hermes_ds, called_fns, CoverageAuditor, mo):
    mo.stop(glaive_ds is None or hermes_ds is None)
    auditor = CoverageAuditor()
    try:
        auditor.audit_glaive(glaive_ds, called_fns)
        auditor.audit_hermes(hermes_ds, called_fns)
        total, mapped, hit_rate, mapped_list, unmapped_list = auditor.audit_summary(called_fns)
    except Exception as e:
        total, mapped, hit_rate = 0, 0, 0.0
        mapped_list, unmapped_list = [], []
        mo.md(f"⚠️ **Error conducting audit**: {e}")
    return auditor, total, mapped, hit_rate, mapped_list, unmapped_list


@app.cell
def __(total, mapped, hit_rate, mo):
    mo.stop(total == 0)

    mo.md(
        f"""
        ### 📊 Audit Summary Metric
        
        - **Total single-turn rows with a function call**: **{total}**
        - **Mapped rows** (with name normalization): **{mapped}**
        - **Hit Rate Coverage**: **{hit_rate:.2f}%**
        """
    )
    return


@app.cell
def __(mapped_list, unmapped_list, mo):
    mo.stop(len(mapped_list) == 0 and len(unmapped_list) == 0)

    mapped_table = mo.ui.table(
        data=mapped_list,
        label="Successfully Mapped Functions",
        pagination=True,
    )

    unmapped_table = mo.ui.table(
        data=unmapped_list,
        label="Top Unmapped Called Functions (Needs Mapping)",
        pagination=True,
    )

    mo.hstack([mapped_table, unmapped_table], justify="space-between")
    return mapped_table, unmapped_table


if __name__ == "__main__":
    app.run()
