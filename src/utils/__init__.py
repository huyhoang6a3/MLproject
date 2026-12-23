from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

RANDOM_SEED: int = 42
DEFAULT_CONFIG_PATH: Path = Path("configs/config.yaml")


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def set_global_seed(seed: int = RANDOM_SEED) -> int:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    return seed


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = get_project_root() / path
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = get_project_root() / p
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(data: Any, path: str | Path, indent: int = 2) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = get_project_root() / p
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=indent, ensure_ascii=False)
    return p


def load_json(path: str | Path) -> Any:
    p = Path(path)
    if not p.is_absolute():
        p = get_project_root() / p
    with p.open("r", encoding="utf-8") as fh:
        return json.load(fh)


__all__ = [
    "RANDOM_SEED",
    "DEFAULT_CONFIG_PATH",
    "get_project_root",
    "set_global_seed",
    "load_config",
    "get_logger",
    "ensure_dir",
    "save_json",
    "load_json",
]
