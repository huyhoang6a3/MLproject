from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.models.predict import SymbolPrediction, SymbolPredictor

if TYPE_CHECKING:
    from src.models.evaluate import HARD_CONFUSION_PAIRS, evaluate_all_models
    from src.models.train import (
        MODEL_IDS,
        AugmentedStratifiedGroupKFold,
        build_model_specs,
        build_or_load_feature_cache,
        train_and_select_models,
    )

_TRAIN_EXPORTS = {
    "MODEL_IDS",
    "AugmentedStratifiedGroupKFold",
    "build_model_specs",
    "build_or_load_feature_cache",
    "train_and_select_models",
}
_EVAL_EXPORTS = {"HARD_CONFUSION_PAIRS", "evaluate_all_models"}


def __getattr__(name: str) -> Any:
    if name in _TRAIN_EXPORTS:
        from src.models import train as _train

        return getattr(_train, name)
    if name in _EVAL_EXPORTS:
        from src.models import evaluate as _evaluate

        return getattr(_evaluate, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AugmentedStratifiedGroupKFold",
    "HARD_CONFUSION_PAIRS",
    "MODEL_IDS",
    "SymbolPrediction",
    "SymbolPredictor",
    "build_model_specs",
    "build_or_load_feature_cache",
    "evaluate_all_models",
    "train_and_select_models",
]
