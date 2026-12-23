from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.utils import get_project_root, save_json

DEFAULT_CLASSES_CSV = "dataset/dataset_nhom3_v1/classes.csv"
DEFAULT_LABEL_MAPPING_JSON = "data/processed/label_mapping.json"

LABEL_ALIASES: dict[str, str] = {
    r"\lt": "<",
    r"\gt": ">",
    r"\to": r"\rightarrow",
    r"\sqrt{}": r"\sqrt",
    "COMMA": ",",
}


class LabelMapper:

    def __init__(self, classes_csv_path: str | Path = DEFAULT_CLASSES_CSV) -> None:
        path = Path(classes_csv_path)
        if not path.is_absolute() and not path.exists():
            path = get_project_root() / path
        self.classes_csv_path = path

        df = pd.read_csv(self.classes_csv_path, encoding="utf-8-sig")
        self._classes_df = df.copy()

        self._id_to_latex: dict[int, str] = {}
        self._id_to_name: dict[int, str] = {}
        self._all_latex_to_id: dict[str, int] = {}
        self._active_latex_to_id: dict[str, int] = {}
        self._active_class_ids: list[int] = []
        self._excluded_classes: list[dict[str, Any]] = []

        for _, row in df.iterrows():
            cid = int(row["class_id"])
            latex = str(row["latex"]).strip()
            cname = str(row["class_name"]).strip()
            total = int(row["tong"])

            self._id_to_latex[cid] = latex
            self._id_to_name[cid] = cname

            if latex in self._all_latex_to_id:
                raise ValueError(
                    f"Conflicting duplicate LaTeX mapping for '{latex}': "
                    f"{self._all_latex_to_id[latex]} vs {cid}"
                )
            self._all_latex_to_id[latex] = cid

            if total > 0:
                self._active_class_ids.append(cid)
                self._active_latex_to_id[latex] = cid
            else:
                reason = (
                    "0 samples in CROHME2023 and HASYv2"
                    if cid == 38
                    else "0 samples in dataset"
                )
                self._excluded_classes.append(
                    {
                        "class_id": cid,
                        "latex": latex,
                        "class_name": cname,
                        "reason": reason,
                    }
                )

        self._active_class_ids.sort()

    @property
    def active_class_ids(self) -> list[int]:
        return list(self._active_class_ids)

    @property
    def excluded_classes(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self._excluded_classes]

    @staticmethod
    def normalize_label(raw: str) -> str:
        cleaned = str(raw).strip()
        return LABEL_ALIASES.get(cleaned, cleaned)

    def class_id_to_latex(self, cid: int) -> str:
        cid_int = int(cid)
        if cid_int not in self._id_to_latex:
            raise KeyError(f"Unknown class_id: {cid}")
        return self._id_to_latex[cid_int]

    def class_id_to_name(self, cid: int) -> str:
        cid_int = int(cid)
        if cid_int not in self._id_to_name:
            raise KeyError(f"Unknown class_id: {cid}")
        return self._id_to_name[cid_int]

    def latex_to_class_id(
        self, latex: str, include_excluded: bool = False
    ) -> int | None:
        norm = self.normalize_label(latex)
        if include_excluded:
            return self._all_latex_to_id.get(norm)
        return self._active_latex_to_id.get(norm)

    def is_active_class(self, cid: int) -> bool:
        return int(cid) in self._active_class_ids

    def to_dict(self) -> dict[str, Any]:
        active_set = set(self._active_class_ids)
        all_classes: list[dict[str, Any]] = []
        for _, row in self._classes_df.iterrows():
            cid = int(row["class_id"])
            all_classes.append(
                {
                    "class_id": cid,
                    "latex": str(row["latex"]).strip(),
                    "class_name": str(row["class_name"]).strip(),
                    "reason": str(row["ly_do"]).strip(),
                    "crohme_train": int(row["CROHME2023_train"]),
                    "crohme_val": int(row["CROHME2023_val"]),
                    "crohme_test": int(row["CROHME2023_test"]),
                    "hasy_train": int(row["HASYv2_train"]),
                    "hasy_val": int(row["HASYv2_val"]),
                    "hasy_test": int(row["HASYv2_test"]),
                    "total_samples": int(row["tong"]),
                    "active": cid in active_set,
                }
            )

        return {
            "source_csv": str(self.classes_csv_path),
            "total_defined_classes": len(self._classes_df),
            "num_active_classes": len(self._active_class_ids),
            "active_class_ids": self.active_class_ids,
            "excluded_classes": self.excluded_classes,
            "aliases": dict(LABEL_ALIASES),
            "id_to_latex": {
                str(cid): self._id_to_latex[cid] for cid in self._active_class_ids
            },
            "id_to_name": {
                str(cid): self._id_to_name[cid] for cid in self._active_class_ids
            },
            "latex_to_id": dict(self._active_latex_to_id),
            "all_classes": all_classes,
        }

    def export_json(
        self, out_path: str | Path = DEFAULT_LABEL_MAPPING_JSON
    ) -> dict[str, Any]:
        payload = self.to_dict()
        save_json(payload, out_path)
        return payload
