"""
:copyright: 2025 Jakub Res
:license: MIT
:author: Matej Olexa <olexa.matej@gmail.com>
:author: Jakub Res <iresj@fit.vut.cz>
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from src.editing.rome import find_second_moment_files

if TYPE_CHECKING:  # pragma: no cover
    from omegaconf import OmegaConf

CONFIG_DIR = Path(__file__).resolve().parents[2] / 'config'
MODEL_CONFIG_DIR = CONFIG_DIR / 'model'


def load_model_config(model_name: str) -> Any:
    from src.common.model_config import load_model_config as resolve_model_config

    return resolve_model_config(model_name)


def available_model_names() -> list[str]:
    return sorted(p.stem for p in MODEL_CONFIG_DIR.glob('*.yaml') if p.name != 'boilerplate.yaml')


def inspect_model_covariance(model_name: str) -> dict[str, object]:
    cfg = load_model_config(model_name)
    files, sm_dir = find_second_moment_files(cfg)
    return {
        'model': model_name,
        'resolved_name': str(getattr(cfg, 'name', model_name)),
        'layer': int(getattr(cfg, 'layer', -1)),
        'second_moment_dir': str(sm_dir),
        'files': [str(path) for path in files],
        'ok': bool(files),
    }


def inspect_models_covariance(models: Sequence[str]) -> list[dict[str, object]]:
    return [inspect_model_covariance(model_name) for model_name in models]


def inspect_model_prerequisites(
    model_name: str,
    edit_methods: Sequence[str] = ('rome',),
    *,
    method_loader: Any = None,
) -> dict[str, object]:
    from src.editing.base import check_method_prerequisites
    from src.editing.registry import get_edit_method

    loader = get_edit_method if method_loader is None else method_loader
    cfg = load_model_config(model_name)
    method_statuses: dict[str, dict[str, object]] = {}
    for method_name in edit_methods:
        report = check_method_prerequisites(loader(method_name), method_name, cfg)
        method_statuses[str(method_name)] = {
            'ok': bool(report.ok),
            'detail': report.detail,
            'files': list(report.files),
        }
    return {
        'model': model_name,
        'resolved_name': str(getattr(cfg, 'name', model_name)),
        'methods': method_statuses,
        'ok': all(bool(status['ok']) for status in method_statuses.values()),
    }


def summarize_covariance(
    models: Sequence[str],
    *,
    edit_methods: Sequence[str] | None = None,
) -> dict[str, object]:
    if edit_methods is None or tuple(edit_methods) == ('rome',):
        statuses = inspect_models_covariance(models)
    else:
        statuses = [inspect_model_prerequisites(model_name, edit_methods) for model_name in models]
    return {
        'ok': all(bool(status['ok']) for status in statuses),
        'models': statuses,
    }
