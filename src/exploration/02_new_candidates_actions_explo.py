import marimo

__generated_by_class__ = "Marimo"
app = marimo.App(width="medium", github_src="https://github.com/marimo-team/marimo")


@app.cell
def __():
    from pathlib import Path

    import marimo as mo

    from src.exploration.analyzer import CandidateFinder, DatasetLoader

    return Path, mo, DatasetLoader, CandidateFinder


@app.cell
def __(mo):
    mo.md(
        """
        # 🕵️‍♂️ 02: Exploration of New Candidate Functions
        Analyze and rank candidate functions from `glaive` and `hermes` to add to the schema.
        This tool shows the most-frequent called functions and lists the new parameter names 
        that would be added beyond the 10 existing `mobile_actions` parameters.
        """
    )
    return


@app.cell
def __(mo):
    EXISTING_PARAMS = frozenset({
        "body",
        "datetime",
        "email",
        "first_name",
        "last_name",
        "phone_number",
        "query",
        "subject",
        "title",
        "to",
    })

    size_slider = mo.ui.slider(
        start=100, stop=10000, step=500, value=2000, label="Rows to Scan per Dataset"
    )

    top_n_slider = mo.ui.slider(
        start=10, stop=150, step=5, value=50, label="Top N Functions to Display"
    )

    mo.hstack([size_slider, top_n_slider], justify="start", align="center")
    return EXISTING_PARAMS, size_slider, top_n_slider


@app.cell
def __(size_slider, top_n_slider, Path, DatasetLoader, CandidateFinder, EXISTING_PARAMS, mo):
    loader = DatasetLoader(Path(__file__).parent.parent.parent)
    finder = CandidateFinder()
    try:
        g_ds = loader.load_slice("glaive", size_slider.value)
        h_ds = loader.load_slice("hermes", size_slider.value)
        finder.scan_glaive(g_ds)
        finder.scan_hermes(h_ds)
        top_list = finder.get_ranked_candidates(top_n_slider.value, EXISTING_PARAMS)
        candidates_table = mo.ui.table(
            data=top_list,
            label="Ranked Candidate Functions Table",
            selection="single",
            pagination=True,
        )
    except Exception as e:
        candidates_table = None
        g_ds = None
        h_ds = None
        top_list = None
        mo.md(f"⚠️ Error: {e}")
    return loader, finder, g_ds, h_ds, top_list, candidates_table


@app.cell
def __(candidates_table, mo):
    mo.stop(candidates_table is None)
    return


@app.cell
def __(candidates_table, finder, EXISTING_PARAMS, mo):
    mo.stop(candidates_table is None or len(candidates_table.value) == 0)

    selected_row = candidates_table.value[0]
    fn_name = selected_row["Function"]
    all_params = sorted(finder.fn_params[fn_name])
    new_params = sorted(finder.fn_params[fn_name] - EXISTING_PARAMS)

    mo.md(
        f"""
        ### 🔍 Detailed Inspection: `{fn_name}`
        - **Total Call Count**: {selected_row["Call Count"]}
        - **Description**: *{selected_row["Description"]}*
        
        #### 📦 Parameters Mapping
        - **All Parameters**: `{all_params}`
        - **New Parameters** (not in core schemas): `{new_params}`
        """
    )
    return selected_row, fn_name, all_params, new_params


if __name__ == "__main__":
    app.run()
