"""ДЗ3: воспроизводимая диагностика B_identity из ДЗ2.

Запуск из корня проекта:
    python -m src.hw3_diagnostics --config configs/hw3_diagnostics.json

Исходный внешний holdout ДЗ1 и test Kaggle не используются. Сырые
построчные предсказания и TransactionID не сохраняются в артефакты.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    average_precision_score, confusion_matrix, roc_auc_score,
)
from sklearn.model_selection import train_test_split

from .hw2_experiments import prepare_training_data
from .utils import load_config, make_model

METRICS = ("roc_auc", "average_precision", "precision_at_1pct", "recall_at_1pct")
IDENTITY_FIELDS = ("DeviceType", "id_12", "id_15", "id_31")


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def validate_protocol(hw3, hw2, base):
    """Исключает незаметное изменение выбранного решения из ДЗ2."""
    if hw3["selected_variant"] != "B_identity":
        raise ValueError("В ДЗ3 зафиксирована модель B_identity: победитель по ROC-AUC в ДЗ2.")
    if hw3["primary_metric"] != "roc_auc" or hw2["primary_metric"] != "roc_auc":
        raise ValueError("Основная метрика должна совпадать с ДЗ2 (ROC-AUC).")
    if hw3["seed"] != hw2["random_state"] != base["model"]["random_state"]:
        raise ValueError("Не совпадают зафиксированные random_state.")
    if hw3["fold_quantiles"] != hw2["fold_quantiles"] != [0.4, 0.6, 0.8]:
        raise ValueError("Границы временной валидации изменены.")
    if hw3["top_fraction"] != hw2["top_fraction"] != base["top_fraction"]:
        raise ValueError("Не совпадает квота проверок.")
    if hw2["identity_features"] != list(IDENTITY_FIELDS):
        raise ValueError("Неверный состав признаков identity.")
    if hw2["variants"]["B_identity"] != {"add_identity": True, "add_numeric": False}:
        raise ValueError("Вариант B_identity отличается от зафиксированного в ДЗ2.")
    if hw3["training_fractions"] != [1.0, 0.5, 0.2]:
        raise ValueError("Условия устойчивости по размеру train должны быть [1, 0.5, 0.2].")
    if hw3["identity_mask_fractions"] != [0.0, 0.1, 0.3]:
        raise ValueError("Условия маскировки identity должны быть [0, 0.1, 0.3].")
    if base["train_fraction"] != 0.8:
        raise ValueError("Внешний временной split ДЗ1 должен оставаться 80/20.")
    if base["numeric_features"] != ["TransactionAmt"]:
        raise ValueError("Числовые признаки исходного baseline неожиданно изменились.")


def selected_feature_config(base, hw2):
    cat = [*base["categorical_features"], "identity_status", *hw2["identity_features"]]
    config = {**base, "numeric_features": list(base["numeric_features"]), "categorical_features": cat}
    return config, [*config["numeric_features"], *config["categorical_features"]]


def topk_flags(scores, fraction):
    """Точное правило отбора ДЗ2: ceil(1% × n), stable argsort."""
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    k = max(1, int(np.ceil(n * fraction)))
    flags = np.zeros(n, dtype=bool)
    flags[np.argsort(-scores, kind="mergesort")[:k]] = True
    return flags


def calculate_metrics(y, scores, fraction):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(y) == 0 or np.unique(y).size < 2:
        return {k: np.nan for k in METRICS}
    selected = topk_flags(scores, fraction)
    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "precision_at_1pct": float(y[selected].mean()),
        "recall_at_1pct": float(y[selected].sum() / y.sum()),
    }


def make_folds(training, base, hw3):
    col = base["time_column"]
    time = training[col]
    cuts = time.quantile(hw3["fold_quantiles"]).to_numpy(dtype=float)
    if not np.all(np.diff(cuts) > 0):
        raise ValueError("Временные границы внутренних фолдов совпали.")
    intervals = [(cuts[0], cuts[1]), (cuts[1], cuts[2]), (cuts[2], np.inf)]
    folds = []
    for number, (start, end) in enumerate(intervals, 1):
        fit = training.loc[time < start]
        val = training.loc[(time >= start) & (time < end)]
        if fit.empty or val.empty or fit[col].max() >= val[col].min():
            raise AssertionError(f"Фолд {number}: нарушение временного протокола.")
        if fit[base["target_column"]].nunique() != 2 or val[base["target_column"]].nunique() != 2:
            raise AssertionError(f"Фолд {number}: нет обоих классов.")
        folds.append({"fold": number, "train": fit, "validation": val})
    return folds


def train_selected(training, base, hw2, hw3):
    """Три модели B на тех же фолдах, что в ДЗ2; сохраняются локально в памяти."""
    cfg, features = selected_feature_config(base, hw2)
    target = base["target_column"]
    runs = []
    for part in make_folds(training, base, hw3):
        fold = part["fold"]
        fit, val = part["train"], part["validation"]
        model = make_model(cfg)
        model.fit(fit[features], fit[target].astype(int).to_numpy())
        prob = model.predict_proba(val[features])[:, 1]
        if not np.isfinite(prob).all():
            raise ValueError(f"Фолд {fold}: обнаружены некорректные вероятности.")
        preds = val[["TransactionID", "TransactionDT", "TransactionAmt", "ProductCD", "identity_status", target]].copy()
        preds["probability"] = prob
        preds["flag_top1pct"] = topk_flags(prob, hw3["top_fraction"])
        if preds["TransactionID"].duplicated().any():
            raise AssertionError(f"Фолд {fold}: обнаружены дубликаты идентификаторов.")
        y = preds[target].to_numpy(dtype=int)
        metrics = calculate_metrics(y, prob, hw3["top_fraction"])
        runs.append({"fold": fold, "train": fit, "validation": val, "model": model,
                     "predictions": preds, "metrics": metrics, "model_config": cfg,
                     "features": features})
        print(f"Фолд {fold}: train={len(fit):,}; validation={len(val):,}; "
              f"ROC-AUC={metrics['roc_auc']:.5f}; AP={metrics['average_precision']:.5f}")
    return runs


def compare_with_hw2(runs, path, tolerance=1e-5):
    """Строгая контрольная сверка с исходными результатами B из ДЗ2."""
    reference = pd.read_csv(path)
    reference = reference.loc[reference["variant"] == "B_identity"].set_index("fold")
    if len(reference) != len(runs):
        raise AssertionError("Нет трёх эталонных фолдов B_identity из ДЗ2.")
    rows = []
    for run in runs:
        fold = run["fold"]
        if fold not in reference.index:
            raise AssertionError("Фолд отсутствует в результатах ДЗ2.")
        for metric in METRICS:
            actual = run["metrics"][metric]
            expected = float(reference.loc[fold, metric])
            diff = abs(actual - expected)
            rows.append({"fold": fold, "metric": metric, "hw2": expected,
                         "hw3": actual, "absolute_difference": diff})
    result = pd.DataFrame(rows)
    if not (result["absolute_difference"] <= tolerance).all():
        raise AssertionError("B_identity не воспроизводится: проверьте конфигурацию и версии пакетов.\n" + result.to_string(index=False))
    return result


def confusion_by_fold(runs):
    out = []
    for run in runs:
        p = run["predictions"]
        y = p["isFraud"].astype(int).to_numpy()
        label = p["flag_top1pct"].astype(int).to_numpy()
        tn, fp, fn, tp = confusion_matrix(y, label, labels=[0, 1]).ravel()
        out.append({"fold": run["fold"], "n": len(p), "k": int(label.sum()), "TN": int(tn),
                    "FP": int(fp), "FN": int(fn), "TP": int(tp)})
    return pd.DataFrame(out)


def error_cases(last_run, max_cases=5):
    """До пяти РЕАЛЬНЫХ локальных примеров без публикации TransactionID."""
    p = last_run["predictions"].copy()
    true = p["isFraud"].astype(int)
    flag = p["flag_top1pct"].astype(bool)
    possibilities = [
        ("FP: максимальный риск", p[(true == 0) & flag].sort_values("probability", ascending=False),
         "Гипотеза: характеристики похожи на подтверждённые мошеннические операции; качество метки неизвестно."),
        ("FP: у границы top-1%", p[(true == 0) & flag].sort_values("probability", ascending=True),
         "Гипотеза: пограничное ранжирование чувствительно к установленной квоте проверок."),
        ("FN: минимальный риск", p[(true == 1) & ~flag].sort_values("probability", ascending=True),
         "Гипотеза: сигнал мошенничества слабо представлен в выбранных признаках."),
        ("FN: у границы top-1%", p[(true == 1) & ~flag].sort_values("probability", ascending=False),
         "Гипотеза: транзакция почти попала в квоту; ошибка зависит от ограничения на число проверок."),
        ("FN: без identity", p[(true == 1) & ~flag & (p["identity_status"] == "absent")]
             .sort_values("probability", ascending=False),
         "Гипотеза: отсутствие полей identity могло уменьшить информативность модели; причинность не доказана."),
    ]
    seen = set()
    examples = []
    for kind, candidates, explanation in possibilities:
        for _, row in candidates.iterrows():
            tid = int(row["TransactionID"])
            if tid in seen:
                continue
            seen.add(tid)
            amt = float(row["TransactionAmt"])
            band = "≤50" if amt <= 50 else "50–200" if amt <= 200 else ">200"
            examples.append({"case_id": f"case_{len(examples) + 1:02d}",
                             "fold": last_run["fold"], "type": kind,
                             "actual_isFraud": int(row["isFraud"]), "flag_top1pct": bool(row["flag_top1pct"]),
                             "predicted_risk_rounded": round(float(row["probability"]), 4),
                             "amount_band": band, "product_cd": str(row["ProductCD"]),
                             "identity_status": str(row["identity_status"]),
                             "possible_explanation_hypothesis": explanation})
            break
        if len(examples) >= max_cases:
            break
    return pd.DataFrame(examples)


def _slice_records(p, field, fold, name):
    out = []
    for group, sub in p.groupby(field, observed=True, dropna=False):
        n = len(sub)
        y = sub["isFraud"].astype(int).to_numpy()
        scores = sub["probability"].to_numpy(dtype=float)
        positive = int(y.sum())
        valid = positive > 0 and positive < n
        auc = float(roc_auc_score(y, scores)) if valid else np.nan
        ap = float(average_precision_score(y, scores)) if valid else np.nan
        base_rate = positive / n
        flagged = sub["flag_top1pct"].astype(bool).to_numpy()
        tp = int(y[flagged].sum())
        out.append({"fold": fold, "slice_type": name, "group": str(group), "n": n,
                    "n_fraud": positive, "fraud_rate": base_rate,
                    "roc_auc": auc, "average_precision": ap,
                    "ap_div_fraud_rate": ap / base_rate if valid else np.nan,
                    "n_selected_global_top1pct": int(flagged.sum()),
                    "recall_under_global_top1pct": tp / positive if positive else np.nan,
                    "low_support": bool(positive < 30)})
    return out


def slice_diagnostics(runs):
    """Срезы по наличию identity, сумме, продукту и относительной неделе."""
    records = []
    for run in runs:
        p = run["predictions"].copy()
        p["amount_band"] = pd.cut(p["TransactionAmt"], bins=[-np.inf, 50, 200, np.inf],
                                   labels=["≤50", "50–200", ">200"], include_lowest=True)
        p["relative_week"] = ((p["TransactionDT"] - p["TransactionDT"].min()) // 604800).astype(int)
        for col, label in [("identity_status", "identity"), ("amount_band", "amount"),
                           ("ProductCD", "ProductCD"), ("relative_week", "week")]:
            records.extend(_slice_records(p, col, run["fold"], label))
    return pd.DataFrame(records)


def robustness_train_size(runs, hw3):
    """Сокращение train с фиксированной validation; выборка внутри train стратифицирована."""
    out = []
    for run in runs:
        fold, fit, val = run["fold"], run["train"], run["validation"]
        features = run["features"]
        y = val["isFraud"].astype(int).to_numpy()
        for fraction in hw3["training_fractions"]:
            if fraction == 1.0:
                model, fit_small = run["model"], fit
                scores = run["predictions"]["probability"].to_numpy()
            else:
                positions = np.arange(len(fit))
                chosen, _ = train_test_split(
                    positions, train_size=float(fraction), stratify=fit["isFraud"].astype(int),
                    random_state=hw3["seed"]
                )
                fit_small = fit.iloc[np.sort(chosen)]
                model = make_model(run["model_config"])
                model.fit(fit_small[features], fit_small["isFraud"].astype(int).to_numpy())
                scores = model.predict_proba(val[features])[:, 1]
            metr = calculate_metrics(y, scores, hw3["top_fraction"])
            out.append({"check": "training_size", "fold": fold, "train_fraction": fraction,
                        "train_rows": len(fit_small), "validation_rows": len(val), "seed": hw3["seed"],
                        **metr})
    return pd.DataFrame(out)


def robustness_identity_mask(runs, hw3):
    """Искажается только validation: целиком маскируется 0/10/30% identity-записей."""
    out = []
    for run in runs:
        fold, val = run["fold"], run["validation"]
        features = run["features"]
        y = val["isFraud"].astype(int).to_numpy()
        present_positions = np.flatnonzero(val["identity_status"].to_numpy() == "present")
        rng = np.random.default_rng(hw3["seed"] + fold)
        permutation = rng.permutation(present_positions)
        for fraction in hw3["identity_mask_fractions"]:
            count = int(round(len(permutation) * float(fraction)))
            if fraction == 0.0:
                scores = run["predictions"]["probability"].to_numpy()
            else:
                masked = val[features].copy()
                for col in IDENTITY_FIELDS:
                    masked.iloc[permutation[:count], masked.columns.get_loc(col)] = np.nan
                scores = run["model"].predict_proba(masked[features])[:, 1]
            metr = calculate_metrics(y, scores, hw3["top_fraction"])
            out.append({"check": "identity_mask", "fold": fold, "masked_fraction_of_present": fraction,
                        "masked_rows": count, "present_rows": len(permutation), "validation_rows": len(val),
                        "seed": hw3["seed"] + fold, **metr})
    return pd.DataFrame(out)


def _plot_line_by_fold(table, x, x_label, output_file, title):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    for ax, metric, label in zip(axes, ["roc_auc", "average_precision"], ["ROC-AUC", "Average Precision"]):
        for fold, part in table.groupby("fold", sort=True):
            ax.plot(part[x], part[metric], marker="o", label=f"Фолд {fold}")
        ax.set_xlabel(x_label)
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_outputs(runs, cm, slices, training, masking, folder):
    folder.mkdir(parents=True, exist_ok=True)
    # Confusion matrix на последнем фолде для фиксированной квоты 1%.
    row = cm.loc[cm["fold"] == max(cm["fold"])].iloc[0]
    grid = np.array([[row["TN"], row["FP"]], [row["FN"], row["TP"]]])
    fig, ax = plt.subplots(figsize=(6, 4.8))
    image = ax.imshow(grid, cmap="Blues")
    ax.set_xticks([0, 1], ["Не отмечена", "В top-1%"])
    ax.set_yticks([0, 1], ["Обычная", "Мошенническая"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{int(grid[i, j]):,}", ha="center", va="center")
    ax.set_title(f"Квота проверок 1% · фолд {int(row['fold'])}")
    fig.colorbar(image, ax=ax, fraction=0.04, pad=0.04)
    fig.tight_layout()
    fig.savefig(folder / "confusion_top1pct.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    # ROC-AUC/AP по группам: показываем отдельно, AP зависит от prevalence.
    for type_, stem in [("identity", "identity_slices"), ("amount", "amount_slices")]:
        subset = slices.loc[slices["slice_type"] == type_]
        fig, ax = plt.subplots(figsize=(8.3, 4.5))
        for group, part in subset.groupby("group"):
            ax.plot(part["fold"], part["roc_auc"], marker="o", label=str(group))
        ax.set_xticks([1, 2, 3])
        ax.set_xlabel("Номер временного фолда")
        ax.set_ylabel("ROC-AUC")
        ax.set_title(f"Диагностика по срезу: {type_}")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(folder / f"{stem}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    week = slices.loc[slices["slice_type"] == "week"]
    if not week.empty:
        fig, ax = plt.subplots(figsize=(9, 4.3))
        for fold, part in week.groupby("fold"):
            ax.plot(part["group"].astype(int), part["roc_auc"], marker="o", label=f"Фолд {fold}")
        ax.set_xlabel("Неделя относительно начала validation в данном фолде")
        ax.set_ylabel("ROC-AUC")
        ax.set_title("Недельная неоднородность ранжирования")
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(folder / "weekly_roc_auc.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    _plot_line_by_fold(training, "train_fraction", "Доля исходного train", folder / "robustness_train_size.png", "Устойчивость к объёму обучения")
    _plot_line_by_fold(masking, "masked_fraction_of_present", "Доля identity-записей с маскировкой", folder / "robustness_identity_mask.png", "Устойчивость к потере сведений identity")


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_outputs(runs, compare, cm, errors, slices, sizes, masks, hw3, hw2, base, config_path):
    folder = Path(hw3["results_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    initial = pd.DataFrame([{"fold": run["fold"], "model": hw3["selected_variant"],
                             "validation_rows": len(run["validation"]), "train_rows": len(run["train"]),
                             "fraud_rate": float(run["validation"]["isFraud"].mean()),
                             **run["metrics"]} for run in runs])
    for filename, frame in [
        ("selected_model_by_fold.csv", initial), ("hw2_control_check.csv", compare),
        ("confusion_by_fold.csv", cm), ("error_cases_anonymized.csv", errors),
        ("slice_metrics.csv", slices), ("robustness_train_fraction.csv", sizes),
        ("robustness_identity_mask.csv", masks),
    ]:
        frame.to_csv(folder / filename, index=False)
    plot_outputs(runs, cm, slices, sizes, masks, folder)
    manifest = {
        "experiment_id": hw3["experiment_id"], "selected_model": hw3["selected_variant"],
        "primary_metric": hw3["primary_metric"], "folds": [1, 2, 3],
        "config": hw3, "baseline_model_config": base["model"],
        "hw2_config_sha256": _sha256(hw3["hw2_config"]),
        "hw3_config_sha256": _sha256(config_path),
        "control_max_abs_difference": float(compare["absolute_difference"].max()),
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "pandas": pd.__version__, "numpy": np.__version__,
        "predictions_published": False,
        "methodology": (
            "Same B_identity model and 3 time folds as HW2. "
            "Stratified train-only subsampling with fixed validation. "
            "Identity features masked on validation only without refitting. "
            "All examples anonymized; the outer HW1 holdout is excluded."
        ),
    }
    (folder / "protocol_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return folder


def main():
    parser = argparse.ArgumentParser(description="HW3: error analysis and robustness")
    parser.add_argument("--config", default="configs/hw3_diagnostics.json")
    args = parser.parse_args()
    hw3 = read_json(args.config)
    hw2 = read_json(hw3["hw2_config"])
    base = load_config(hw2["baseline_config"])
    validate_protocol(hw3, hw2, base)
    print("Выбрана модель B_identity. Внешний holdout ДЗ1 не используется.")
    training, info = prepare_training_data(base, hw2)
    print("Внешний split:", info)
    runs = train_selected(training, base, hw2, hw3)
    compare = compare_with_hw2(runs, hw3["hw2_reference"])
    cm = confusion_by_fold(runs)
    errors = error_cases(runs[-1])
    slices = slice_diagnostics(runs)
    sizes = robustness_train_size(runs, hw3)
    masks = robustness_identity_mask(runs, hw3)
    folder = save_outputs(runs, compare, cm, errors, slices, sizes, masks, hw3, hw2, base, args.config)
    print("Контроль ДЗ2 пройден. Максимальная разница:", compare["absolute_difference"].max())
    print("Проверки устойчивости:")
    print(sizes.groupby("train_fraction")[["roc_auc", "average_precision"]].mean())
    print(masks.groupby("masked_fraction_of_present")[["roc_auc", "average_precision"]].mean())
    print("Артефакты сохранены:", folder.resolve())


if __name__ == "__main__":
    main()
