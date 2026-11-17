import json
from pathlib import Path

from fakenews.preprocessing import clean_text

NOTEBOOK = Path(__file__).resolve().parent.parent / "notebooks" / "Phase1_Fake_News_Colab.ipynb"
CASES = ["Breaking: Aliens LAND in Texas!!! http://fake.com/x",
         "  Man's   dog wins award (again) www.news.org  ",
         "Café prices up 20% — report", 12345, ""]


def test_clean_text_examples():
    assert clean_text("Breaking: Aliens LAND in Texas!!! http://fake.com/x") == "breaking aliens land in texas"
    assert clean_text("  Man's   dog wins award (again) www.news.org  ") == "man's dog wins award again"
    assert clean_text("") == ""


def test_matches_notebook():
    """The app must clean text exactly like the notebook did during training."""
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    src = next("".join(c["source"]) for c in cells
               if c["cell_type"] == "code" and "def clean_text" in "".join(c["source"]))
    func_src = src[src.index("def clean_text"):].split("\n\n")[0]
    ns = {}
    exec("import re\n" + func_src, ns)
    for case in CASES:
        assert ns["clean_text"](case) == clean_text(case)
