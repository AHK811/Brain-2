from __future__ import annotations

import ast
import json
from pathlib import Path


def test_colab_training_notebook_is_valid_json_and_python() -> None:
    notebook_path = Path(__file__).parents[1] / "notebooks" / "colab_brain2_train.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]

    assert code_cells
    for index, cell in enumerate(code_cells):
        ast.parse("".join(cell["source"]), filename=f"colab-cell-{index}")

    source = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    assert "TARGET_TOKENS = 200_000_000" in source
    assert "EVAL_BATCHES = 64" in source
    assert "--stream-files" in source
    assert "--n-experts" in source
    assert "normalized_content_sha256" in source
    assert "split_data_provenance" in source
    assert '"data_provenance": DATA_PROVENANCE' in source
    assert "DATA_FINGERPRINT" not in source