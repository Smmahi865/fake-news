import pytest
from conftest import PHASE1_NOTEBOOK, PHASE2_NOTEBOOK, notebook_function

from fakenews.preprocessing import clean_text

CASES = ["Breaking: Aliens LAND in Texas!!! http://fake.com/x",
         "  Man's   dog wins award (again) www.news.org  ",
         "Café prices up 20% — report", 12345, ""]


def test_clean_text_examples():
    assert clean_text("Breaking: Aliens LAND in Texas!!! http://fake.com/x") == "breaking aliens land in texas"
    assert clean_text("  Man's   dog wins award (again) www.news.org  ") == "man's dog wins award again"
    assert clean_text("") == ""


@pytest.mark.parametrize("notebook", [PHASE1_NOTEBOOK, PHASE2_NOTEBOOK], ids=["phase1", "phase2"])
def test_matches_notebook(notebook):
    """The app must clean text exactly like the notebooks did during training."""
    ns = {}
    exec("import re\n" + notebook_function(notebook, "clean_text"), ns)
    for case in CASES:
        assert ns["clean_text"](case) == clean_text(case)
