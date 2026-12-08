"""
Architecture import hygiene tests.

:copyright: 2025 Jakub Res
:license: MIT
:author: Matej Olexa <olexa.matej@gmail.com>
:author: Jakub Res <iresj@fit.vut.cz>
"""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PRODUCTION_PATHS = (ROOT / "src", ROOT / "scripts", ROOT / "rome_benchmark.py")


def _python_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(candidate for candidate in path.rglob("*.py") if "__pycache__" not in candidate.parts)


def _imported_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
        elif isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
    return modules


def test_production_code_imports_named_modules_instead_of_utils_facade() -> None:
    offenders = []
    for base in PRODUCTION_PATHS:
        for path in _python_files(base):
            if path == ROOT / "src" / "utils.py":
                continue
            text = path.read_text(encoding="utf-8")
            if "from src.utils import" in text or "import src.utils" in text:
                offenders.append(str(path.relative_to(ROOT)))

    assert offenders == []


def test_production_code_imports_common_model_config_instead_of_facade() -> None:
    offenders = []
    for base in PRODUCTION_PATHS:
        for path in _python_files(base):
            if path == ROOT / "src" / "model_config.py":
                continue
            text = path.read_text(encoding="utf-8")
            if "from src.model_config import" in text or "import src.model_config" in text:
                offenders.append(str(path.relative_to(ROOT)))

    assert offenders == []


def test_common_layer_has_no_upward_domain_imports() -> None:
    forbidden = (
        "src.causal_trace",
        "src.editing",
        "src.handlers",
        "src.memit",
        "src.rome",
        "src.structural",
    )
    offenders: list[tuple[str, str]] = []
    for path in _python_files(ROOT / "src" / "common"):
        for mod in _imported_modules(path):
            if mod.startswith(forbidden):
                offenders.append((str(path.relative_to(ROOT)), mod))

    assert offenders == []


def test_memit_package_does_not_import_rome() -> None:
    memit_root = ROOT / "src" / "memit"
    if not memit_root.exists():
        return
    offenders: list[tuple[str, str]] = []
    for path in _python_files(memit_root):
        for mod in _imported_modules(path):
            if mod == "src.rome" or mod.startswith("src.rome."):
                offenders.append((str(path.relative_to(ROOT)), mod))

    assert offenders == []


def test_editing_package_does_not_import_structural() -> None:
    offenders: list[tuple[str, str]] = []
    for path in _python_files(ROOT / "src" / "editing"):
        for mod in _imported_modules(path):
            if mod == "src.structural" or mod.startswith("src.structural."):
                offenders.append((str(path.relative_to(ROOT)), mod))

    assert offenders == []
