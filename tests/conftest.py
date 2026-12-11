import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# make `import fakenews` work when running pytest from the repo root
sys.path.insert(0, str(ROOT))

PHASE1_NOTEBOOK = ROOT / "notebooks" / "Phase1_Fake_News_Colab.ipynb"
PHASE2_NOTEBOOK = ROOT / "notebooks" / "Phase2_Fake_News_Colab.ipynb"


def notebook_code(notebook: Path) -> list[str]:
    """The source of every code cell in a notebook."""
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def notebook_function(notebook: Path, name: str) -> str:
    """The source of one function defined in a notebook (it must end with a blank line)."""
    src = next(s for s in notebook_code(notebook) if f"def {name}(" in s)
    return src[src.index(f"def {name}("):].split("\n\n")[0]


def clip_is_downloaded() -> bool:
    """True if CLIP is already in the local Hugging Face cache (so tests do not download 600 MB)."""
    from huggingface_hub import try_to_load_from_cache

    from fakenews.config import CLIP_MODEL_ID
    return any(isinstance(try_to_load_from_cache(CLIP_MODEL_ID, f), str)
               for f in ("model.safetensors", "pytorch_model.bin"))
