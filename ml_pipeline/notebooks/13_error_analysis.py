import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    # Pipeline step 13: error analysis of saved dev predictions. Read-only and CPU-only: this
    # notebook imports scripts/error_analysis.py (the single source of every number), rebuilds the
    # report in memory from configs/error_analysis.yaml and shows the same figures. It writes no file;
    # run `python -X utf8 scripts/error_analysis.py` to refresh ml_pipeline/error_analysis*.{json,md,csv}
    # and ml_pipeline/figures/13_*.png.
    import importlib.util
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    NOTEBOOK_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = NOTEBOOK_DIR.parents[1]
    CONFIG = PROJECT_ROOT / "configs" / "error_analysis.yaml"


@app.function
def load_script(root: Path):
    """Import scripts/error_analysis.py as a module (scripts/ is not a package)."""
    path = root / "scripts" / "error_analysis.py"
    spec = importlib.util.spec_from_file_location("error_analysis_script", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(module)
    return module


@app.function
def show(fig) -> object:
    """Render a matplotlib figure as HTML and close it (keeps memory flat across re-runs)."""
    html = mo.as_html(fig)
    plt.close(fig)
    return html


@app.cell
def _():
    ea = load_script(PROJECT_ROOT)
    a = ea.build(ea.load_settings(CONFIG, root=PROJECT_ROOT))
    return a, ea


@app.cell
def _(a):
    _r = a.report
    _rows = [{"model": n, "run id": p["run_id"], "dev Macro-F1": round(_r["metrics"][n]["macro_f1"], 4),
              "matches runs.jsonl": p["matches_log"]} for n, p in _r["provenance"].items()]
    mo.vstack([
        mo.md(
            "# Step 13: error analysis on dev\n\n"
            "Dev = 555 rows: 185 English held-out rows (GWSD news sentences + SemEval tweets) plus their "
            "IndicTrans2 Hindi and Bengali translations, linked by base id. The Dhoroni slice is 473 Bengali "
            "climate **news articles**, a proxy only. Every number below is recomputed from the saved "
            "prediction files; nothing is fitted and no model is run."
        ),
        mo.ui.table(pd.DataFrame(_rows), selection=None),
    ])
    return


@app.cell
def _(a, ea):
    mo.vstack([
        mo.md("## Where the errors are\n\nConfusion matrices (count and row share) and F1 by language and class. "
              "FAVOUR->NONE is the largest error cell for every model."),
        show(ea.fig_confusions(a)),
        show(ea.fig_f1_by_lang_class(a)),
        show(ea.fig_error_types(a)),
    ])
    return


@app.cell
def _(a, ea):
    mo.vstack([
        mo.md("## Cross-lingual consistency and translation\n\nThe same base id in en/hi/bn: how often the three "
              "predictions agree, and where the translation flips correctness. Round-trip chrF compares the "
              "IndicTrans2 back-translation with the English source."),
        show(ea.fig_cross_lingual(a)),
        show(ea.fig_roundtrip(a)),
    ])
    return


@app.cell
def _(a, ea):
    mo.vstack([
        mo.md("## Length, confidence, model size and seeds"),
        show(ea.fig_length_bins(a)),
        show(ea.fig_confidence(a)),
        show(ea.fig_row_compare(a)),
        show(ea.fig_seed_flips(a)),
    ])
    return


@app.cell
def _(a, ea):
    mo.vstack([
        mo.md("## Dhoroni Bengali news proxy\n\nWhy every model scores about 0.31-0.34: AGAINST recall is 0, "
              "and the ranking AUCs show no separation of the Dhoroni classes."),
        show(ea.fig_dhoroni(a)),
        mo.ui.table(ea.dhoroni_against_rows(a), selection=None, page_size=10),
    ])
    return


@app.cell
def _(a):
    _cols = ["cell", "id", "lang", "source", "category", "note", "en_text", "text", "back_translation"]
    mo.vstack([
        mo.md("## Stratified error sample of the primary model\n\nCategories are the analyst's judgement on "
              "dev rows (ml_pipeline/error_analysis_annotations.csv); they are not labels and change no data."),
        mo.ui.table(a.sample[_cols], selection=None, page_size=10),
    ])
    return


@app.cell
def _(a, ea):
    mo.accordion({"All generated tables (same text as ml_pipeline/error_analysis_tables.md)":
                  mo.md(ea.tables_markdown(a))})
    return


if __name__ == "__main__":
    app.run()
