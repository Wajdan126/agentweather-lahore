from __future__ import annotations

import ast
from pathlib import Path


def test_dashboard_source_is_valid_python():
    source = Path("app.py").read_text(encoding="utf-8")
    ast.parse(source)
    assert "Agent activity" in source
    assert "Explainability" in source
