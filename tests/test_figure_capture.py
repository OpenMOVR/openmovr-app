"""The figure notebook. It must run, and it must be committed with no outputs."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "notebooks")]
import figure_capture as fc  # noqa: E402


def test_release_page_figures_are_captured():
    page = next(p for p in fc.PUBLIC_PAGES if p.path == "views/release.py")
    figs = fc.capture([page], verbose=False)
    assert len(figs) == 2
    assert all(hasattr(f.fig, "to_json") for f in figs)


def test_notebook_committed_without_outputs():
    nb = json.loads((ROOT / "notebooks" / "app_figures.ipynb").read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert not cell.get("outputs"), "clear the notebook's outputs before committing"
