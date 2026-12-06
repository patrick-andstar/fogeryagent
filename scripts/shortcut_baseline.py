#!/usr/bin/env python3
"""Low-cost metadata / encoding shortcut audit.

Fits group-aware classifiers on features that a forensic model should *not*
need (width, height, aspect ratio, file bytes, container format one-hot, JPEG
quantisation-table statistics) and reports ROC-AUC / Balanced ACC plus feature
importance.  ``GroupKFold`` is keyed on ``source_group_id`` so the same
underlying source image never appears in both train and test.

If any model reaches ROC-AUC > 0.70 the report raises a shortcut warning; the
matching experiment must then add a geometry/encoding-matched subset before
the dataset can be used as zero-shot evidence.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

FORMAT_CATEGORIES = ("JPEG", "PNG", "TIFF", "BMP", "WEBP", "OTHER")
FEATURE_NAMES = [
    "width",
    "height",
    "aspect_ratio",
    "file_bytes",
    *[f"format_{name.lower()}" for name in FORMAT_CATEGORIES],
    "jpeg_qtable_mean",
    "jpeg_qtable_std",
    "jpeg_qtable_count",
    "has_jpeg_qtable",
]


def jpeg_qtable_stats(path: Path) -> dict:
    try:
        with Image.open(path) as image:
            quantization = getattr(image, "quantization", None)
            if not quantization:
                return {"jpeg_qtable_mean": None, "jpeg_qtable_std": None, "jpeg_qtable_count": 0}
            values = np.concatenate([np.asarray(table, dtype=np.float64) for table in quantization.values()])
            return {
                "jpeg_qtable_mean": float(values.mean()),
                "jpeg_qtable_std": float(values.std()),
                "jpeg_qtable_count": int(len(quantization)),
            }
    except Exception:
        return {"jpeg_qtable_mean": None, "jpeg_qtable_std": None, "jpeg_qtable_count": 0}


def normalize_format(value: str | None, path: Path | None) -> str:
    candidate = (value or "").upper()
    if candidate in ("JPG", "JPEG"):
        return "JPEG"
    if candidate in ("TIF", "TIFF"):
        return "TIFF"
    if candidate in FORMAT_CATEGORIES:
        return candidate
    if path is not None:
        suffix = path.suffix.lower()
        mapping = {
            ".jpg": "JPEG",
            ".jpeg": "JPEG",
            ".png": "PNG",
            ".tif": "TIFF",
            ".tiff": "TIFF",
            ".bmp": "BMP",
            ".webp": "WEBP",
        }
        if suffix in mapping:
            return mapping[suffix]
    return "OTHER"


def load_records(meta_manifest: Path, native_root: Path | None) -> list[dict]:
    records = []
    for line in meta_manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        image_value = (
            record.get("native_path")
            or record.get("image")
            or record.get("image_path")
            or record.get("exported_path")
        )
        image_path = Path(image_value) if image_value else None
        if image_path is not None and not image_path.is_absolute():
            base = native_root or meta_manifest.parent
            image_path = base / image_path
        width = record.get("native_width")
        height = record.get("native_height")
        file_bytes = record.get("native_size_bytes")
        file_format = record.get("native_format")
        if image_path is not None and image_path.is_file():
            if width is None or height is None or file_bytes is None:
                with Image.open(image_path) as image:
                    width = width or image.width
                    height = height or image.height
                file_bytes = file_bytes or image_path.stat().st_size
            if not file_format:
                with Image.open(image_path) as image:
                    file_format = image.format
        if width is None or height is None:
            continue
        meta_has_qtable = (
            record.get("jpeg_qtable_count") is not None
            and record.get("jpeg_qtable_mean") is not None
        )
        if meta_has_qtable:
            qtable = {
                "jpeg_qtable_mean": record.get("jpeg_qtable_mean"),
                "jpeg_qtable_std": record.get("jpeg_qtable_std"),
                "jpeg_qtable_count": int(record.get("jpeg_qtable_count") or 0),
            }
        else:
            qtable = (
                jpeg_qtable_stats(image_path)
                if image_path is not None
                and image_path.is_file()
                and normalize_format(file_format, image_path) == "JPEG"
                else {"jpeg_qtable_mean": None, "jpeg_qtable_std": None, "jpeg_qtable_count": 0}
            )
        label = record.get("is_tampered")
        if label is None and record.get("label") is not None:
            label = str(record["label"]).lower() == "fake"
        if label is None:
            continue
        records.append(
            {
                "stem": record.get("stem") or (image_path.stem if image_path else str(len(records))),
                "source_group_id": str(
                    record.get("source_group_id")
                    or record.get("pair_id")
                    or record.get("dataset")
                    or "unknown"
                ),
                "label": int(bool(label)),
                "width": float(width),
                "height": float(height),
                "aspect_ratio": float(record.get("native_aspect_ratio") or (width / height if height else 0.0)),
                "file_bytes": float(file_bytes or 0.0),
                "format": normalize_format(file_format, image_path),
                "jpeg_qtable_mean": qtable["jpeg_qtable_mean"],
                "jpeg_qtable_std": qtable["jpeg_qtable_std"],
                "jpeg_qtable_count": float(qtable["jpeg_qtable_count"]),
                "has_jpeg_qtable": float(qtable["jpeg_qtable_count"] > 0),
            }
        )
    return records


def build_matrix(records: list[dict]) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    rows = []
    labels = []
    groups = []
    for record in records:
        format_onehot = [1.0 if record["format"] == name else 0.0 for name in FORMAT_CATEGORIES]
        rows.append(
            [
                record["width"],
                record["height"],
                record["aspect_ratio"],
                record["file_bytes"],
                *format_onehot,
                # Missing qtable values stay NaN.  Imputation happens inside
                # each fold's sklearn Pipeline, never before the split.
                record["jpeg_qtable_mean"],
                record["jpeg_qtable_std"],
                record["jpeg_qtable_count"],
                record["has_jpeg_qtable"],
            ]
        )
        labels.append(record["label"])
        groups.append(record["source_group_id"])
    matrix = np.asarray(rows, dtype=np.float64)
    return matrix, np.asarray(labels, dtype=np.int64), groups, FEATURE_NAMES


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    try:
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(y_true, scores))
    except Exception:
        return None


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    try:
        from sklearn.metrics import balanced_accuracy_score

        return float(balanced_accuracy_score(y_true, y_pred))
    except Exception:
        return None


def oof_evaluate(model_factory, matrix, labels, groups, n_splits: int) -> dict:
    from sklearn.model_selection import GroupKFold

    n_groups = len(set(groups))
    n_splits = max(2, min(n_splits, n_groups))
    splitter = GroupKFold(n_splits=n_splits)
    scores = np.full(len(labels), np.nan, dtype=np.float64)
    fold_records = []
    importances: list[np.ndarray] = []
    coefficients: list[np.ndarray] = []
    fold_index = 0
    estimable_folds = 0
    for train_index, test_index in splitter.split(matrix, labels, groups):
        fold_index += 1
        train_labels = labels[train_index]
        test_labels = labels[test_index]
        train_classes = sorted(set(train_labels.tolist()))
        test_classes = sorted(set(test_labels.tolist()))
        fold = {
            "fold": fold_index,
            "train_n": int(len(train_index)),
            "test_n": int(len(test_index)),
            "train_groups": int(len(set(np.asarray(groups)[train_index]))),
            "test_groups": int(len(set(np.asarray(groups)[test_index]))),
            "train_class_counts": {
                str(key): int(value)
                for key, value in Counter(train_labels.tolist()).items()
            },
            "test_class_counts": {
                str(key): int(value)
                for key, value in Counter(test_labels.tolist()).items()
            },
            "roc_auc": None,
            "balanced_accuracy": None,
            "estimable": False,
            "reason": None,
        }
        if len(train_classes) < 2:
            fold["reason"] = "train_single_class"
            fold_records.append(fold)
            continue
        try:
            model = model_factory()
            model.fit(matrix[train_index], train_labels)
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(matrix[test_index])[:, 1]
            else:
                probabilities = model.decision_function(matrix[test_index])
        except Exception as exc:
            fold["reason"] = f"fit_or_predict_failed:{exc!r}"
            fold_records.append(fold)
            continue
        scores[test_index] = probabilities
        if len(test_classes) >= 2:
            fold["roc_auc"] = roc_auc(test_labels, probabilities)
            fold["balanced_accuracy"] = balanced_accuracy(
                test_labels, (probabilities >= 0.5).astype(int)
            )
            fold["estimable"] = fold["roc_auc"] is not None
            if fold["roc_auc"] is None:
                fold["reason"] = "auc_undefined"
            else:
                estimable_folds += 1
        else:
            fold["reason"] = "test_single_class"
        fold_records.append(fold)
        if hasattr(model, "feature_importances_"):
            importances.append(np.asarray(model.feature_importances_, dtype=np.float64))
        if hasattr(model, "coef_"):
            coefficients.append(np.abs(np.asarray(model.coef_).ravel()))
    overall_auc = roc_auc(labels, scores)
    overall_balacc = balanced_accuracy(labels, (scores >= 0.5).astype(int))
    estimable = overall_auc is not None and estimable_folds > 0
    reason = None
    if not estimable:
        if len(set(labels.tolist())) < 2:
            reason = "single_class_dataset"
        elif not np.isfinite(scores).any():
            reason = "no_fold_scored"
        elif overall_auc is None:
            reason = "oof_auc_undefined"
        else:
            reason = "no_estimable_fold"
    return {
        "n_splits": n_splits,
        "folds": fold_records,
        "estimable": estimable,
        "reason": reason,
        "oof_roc_auc": overall_auc,
        "oof_balanced_accuracy": overall_balacc,
        "feature_importance_mean": (
            np.mean(importances, axis=0).tolist() if importances else None
        ),
        "abs_coefficient_mean": (
            np.mean(coefficients, axis=0).tolist() if coefficients else None
        ),
        "n_scored": int(np.isfinite(scores).sum()),
        "n_estimable_folds": estimable_folds,
    }


def permutation_importance(model_factory, matrix, labels, groups, n_repeats: int = 5) -> list[float] | None:
    try:
        from sklearn.inspection import permutation_importance

        model = model_factory()
        model.fit(matrix, labels)
        result = permutation_importance(
            model, matrix, labels, scoring="roc_auc", n_repeats=n_repeats, random_state=42
        )
        return result.importances_mean.tolist()
    except Exception:
        return None


def analyze(meta_manifest: Path, output: Path, native_root: Path | None = None, n_splits: int = 5) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    records = load_records(meta_manifest, native_root)
    if len(records) < 4:
        document = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "meta_manifest": str(meta_manifest.resolve()),
            "native_root": str(native_root.resolve()) if native_root else None,
            "samples": len(records),
            "groups": len({record["source_group_id"] for record in records}),
            "class_counts": {
                str(key): int(value)
                for key, value in Counter(record["label"] for record in records).items()
            },
            "format_counts": dict(Counter(record["format"] for record in records)),
            "feature_names": FEATURE_NAMES,
            "models": {},
            "estimable": False,
            "reason": "insufficient_samples",
            "min_samples_required": 4,
            "max_oof_roc_auc": None,
            "gate_evaluable": False,
            "gate_passed": False,
            "shortcut_risk": None,
            "risky_models": [],
            "warning": (
                "NOT ESTIMABLE: fewer than 4 usable records; the shortcut gate "
                "is NOT passed by default."
            ),
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        print(f"[DONE] shortcut audit -> {output}")
        print(
            f"       samples={len(records)} estimable=False reason=insufficient_samples"
        )
        return document
    matrix, labels, groups, feature_names = build_matrix(records)
    n_groups = len(set(groups))
    # SimpleImputer sits INSIDE every model and is fit per GroupKFold train
    # fold, so test-fold medians can never leak into the features.
    models = {
        "logistic_regression": lambda: make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42),
        ),
        "random_forest": lambda: make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=400,
                min_samples_leaf=1,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
        "hist_gbdt": lambda: make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingClassifier(
                max_iter=400,
                learning_rate=0.05,
                random_state=42,
            ),
        ),
    }
    results = {}
    for name, factory in models.items():
        try:
            evaluation = oof_evaluate(factory, matrix, labels, groups, n_splits)
            if evaluation["feature_importance_mean"] is None:
                evaluation["permutation_importance_mean"] = permutation_importance(
                    factory, matrix, labels, groups
                )
            results[name] = evaluation
        except Exception as exc:
            results[name] = {"error": repr(exc), "estimable": False, "reason": "exception"}

    auc_values = {
        name: result.get("oof_roc_auc")
        for name, result in results.items()
        if result.get("estimable") and result.get("oof_roc_auc") is not None
    }
    max_auc = max(auc_values.values()) if auc_values else None
    risky = sorted(name for name, value in auc_values.items() if value is not None and value > 0.70)
    gate_evaluable = max_auc is not None
    document = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "meta_manifest": str(meta_manifest.resolve()),
        "native_root": str(native_root.resolve()) if native_root else None,
        "samples": len(records),
        "groups": n_groups,
        "class_counts": {
            str(key): int(value) for key, value in Counter(labels.tolist()).items()
        },
        "format_counts": dict(Counter(record["format"] for record in records)),
        "feature_names": feature_names,
        "imputation": {
            "strategy": "median",
            "placement": "inside_each_model_pipeline_fit_per_fold",
            "missing_qtable_stays_nan_until_fold_fit": True,
            "has_jpeg_qtable_indicator_retained": True,
        },
        "models": results,
        "max_oof_roc_auc": max_auc,
        "estimable": gate_evaluable,
        "gate_evaluable": gate_evaluable,
        "gate_passed": bool(gate_evaluable and not risky),
        "shortcut_risk": (bool(max_auc > 0.70) if max_auc is not None else None),
        "risky_models": risky,
        "warning": (
            f"SHORTCUT RISK: metadata-only ROC-AUC {max_auc:.4f} > 0.70 for {risky}. "
            "Add a geometry/encoding-matched subset before using this dataset as zero-shot evidence."
            if risky
            else (
                "No metadata-only shortcut above the 0.70 AUC gate."
                if gate_evaluable
                else "NOT ESTIMABLE: no model produced a defined OOF ROC-AUC; "
                "the shortcut gate is NOT passed by default."
            )
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] shortcut audit -> {output}")
    print(f"       max AUC={max_auc} risk={document['shortcut_risk']} risky={risky}")
    return document


def run_self_test() -> int:
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory(prefix="fvcr_shortcut_selftest_") as temp:
        root = Path(temp)
        meta_path = root / "meta_manifest.jsonl"
        rows = []
        for index in range(60):
            group = f"g{index % 20:02d}"
            label = index % 2
            width = 1024 if label else 512
            height = 768 if label else 768
            file_bytes = 200000 + (label * 300000) + int(rng.integers(0, 5000))
            file_format = "JPEG" if label else "PNG"
            row = {
                "stem": f"s{index:03d}",
                "source_group_id": group,
                "is_tampered": bool(label),
                "native_width": width,
                "native_height": height,
                "native_size_bytes": file_bytes,
                "native_format": file_format,
                "native_aspect_ratio": width / height,
            }
            if file_format == "JPEG" and index % 3 != 0:
                row["jpeg_qtable_mean"] = 12.0 + label
                row["jpeg_qtable_std"] = 3.0
                row["jpeg_qtable_count"] = 2
            rows.append(row)
        meta_path.write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
        )
        records = load_records(meta_path, None)
        matrix, _, _, _ = build_matrix(records)
        qtable_columns = [
            FEATURE_NAMES.index("jpeg_qtable_mean"),
            FEATURE_NAMES.index("jpeg_qtable_std"),
        ]
        assert any(
            np.isnan(matrix[:, column]).any() for column in qtable_columns
        ), "missing qtables must remain NaN before fold-local imputation"
        document = analyze(meta_path, root / "out.json", n_splits=5)
        assert document["shortcut_risk"] is True, document
        assert document["gate_evaluable"] is True, document
        assert (
            document["imputation"]["placement"]
            == "inside_each_model_pipeline_fit_per_fold"
        ), document["imputation"]
        assert "random_forest" in document["models"]
        for result in document["models"].values():
            if result.get("estimable"):
                for fold in result["folds"]:
                    assert "train_class_counts" in fold
        single_class_path = root / "meta_single_class.jsonl"
        single_class_path.write_text(
            "\n".join(
                json.dumps(
                    {
                        "stem": f"only{index}",
                        "source_group_id": f"g{index}",
                        "is_tampered": False,
                        "native_width": 100 + index,
                        "native_height": 100,
                        "native_size_bytes": 1000 + index,
                        "native_format": "PNG",
                    }
                )
                for index in range(8)
            )
            + "\n",
            encoding="utf-8",
        )
        not_estimable = analyze(single_class_path, root / "out_single.json", n_splits=4)
        assert not_estimable["gate_evaluable"] is False, not_estimable
        assert not_estimable["gate_passed"] is False, not_estimable
        assert not_estimable["shortcut_risk"] is None, not_estimable
        assert not_estimable["models"]["logistic_regression"]["estimable"] is False
        one_sample_path = root / "meta_one_sample.jsonl"
        one_sample_path.write_text(
            json.dumps(
                {
                    "stem": "only-one",
                    "source_group_id": "g-only",
                    "is_tampered": True,
                    "native_width": 832,
                    "native_height": 832,
                    "native_size_bytes": 4096,
                    "native_format": "PNG",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        one_output = root / "out_one.json"
        one_sample = analyze(one_sample_path, one_output, n_splits=5)
        assert one_output.is_file(), one_output
        persisted = json.loads(one_output.read_text(encoding="utf-8"))
        assert persisted == one_sample, "returned and persisted documents differ"
        assert persisted["samples"] == 1, persisted
        assert persisted["estimable"] is False, persisted
        assert persisted["gate_evaluable"] is False, persisted
        assert persisted["gate_passed"] is False, persisted
        assert persisted["reason"] == "insufficient_samples", persisted
        assert persisted["min_samples_required"] == 4, persisted
        print("[SELF-TEST] PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta-manifest", type=Path)
    parser.add_argument("--native-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return run_self_test()
    if not args.meta_manifest:
        parser.error("--meta-manifest is required")
    output = args.output or (args.meta_manifest.parent / "shortcut_baseline.json")
    analyze(args.meta_manifest, output, args.native_root, args.n_splits)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
