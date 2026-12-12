import csv
import json
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from src.models.ltae import LTAE
from src.models.representations import build_feature_matrix, load_or_build_cache
from src.models.train_temporal import (
    EMA,
    IDX_TO_TARGET,
    LDAMLoss,
    TARGET_TO_IDX,
    augment_tensor_batch,
    build_resident_tensors,
    get_execution_device,
    predict_proba_tta_tensors,
)
from src.utils.config import config

YEAR_CLIMATE_TAGS = {
    2020: "2020\n(Drought)",
    2021: "2021\n(Wet)",
    2022: "2022\n(Drought)",
    2023: "2023\n(Normal)",
    2024: "2024\n(Ext. Drought)",
}


@dataclass(frozen=True)
class AblationSpec:
    name: str
    label: str
    group: str
    modality: str = "s1_s2"
    fusion_mode: str = "xmodal"
    n_queries: int = 4
    diff_weight: float = 0.05
    loss_type: str = "ldam"
    s2_dropout_prob: float = 0.15


ABLATION_SPECS: Tuple[AblationSpec, ...] = (
    AblationSpec("full_xmodal_ltae", "Full XModal-LTAE", "anchor"),
    AblationSpec("s1_only", "Radar Only (S1)", "source", modality="s1_only", s2_dropout_prob=0.0),
    AblationSpec("s2_only", "Optical Only (S2)", "source", modality="s2_only", s2_dropout_prob=0.0),
    AblationSpec("early_concat", "Early Concat (S1+S2)", "source", fusion_mode="concat"),
    AblationSpec("no_diffusion", "w/o Latent Diffusion", "component", diff_weight=0.0),
    AblationSpec("single_query", "Single-Query (N_Q=1)", "component", n_queries=1),
    AblationSpec("weighted_ce", "Weighted CE (no LDAM)", "component", loss_type="weighted_ce"),
)


def _select_modality_channels(bio_seq: np.ndarray, modality: str) -> np.ndarray:
    if modality == "s1_only":
        return bio_seq[:, :3]
    if modality == "s2_only":
        return bio_seq[:, 3:]
    return bio_seq


def _compute_modality_stats(
    records: List[Dict[str, Any]], max_month: int, modality: str
) -> Tuple[np.ndarray, np.ndarray]:
    chunks = []
    for r in records:
        idx = np.where(r["months"] <= max_month)[0]
        if len(idx) == 0:
            continue
        chunks.append(_select_modality_channels(r["bio_seq"][idx], modality))
    stacked = np.concatenate(chunks, axis=0)
    mean = stacked.mean(axis=0).astype(np.float32)
    std = np.clip(stacked.std(axis=0), 1e-6, None).astype(np.float32)
    return mean, std


def _build_criterion(
    loss_type: str, labels_array: np.ndarray, device: torch.device, num_classes: int = 10
) -> nn.Module:
    counts = np.bincount(labels_array, minlength=num_classes)
    if loss_type == "weighted_ce":
        safe_counts = np.maximum(counts.astype(np.float32), 1.0)
        raw_w = float(len(labels_array)) / (float(num_classes) * safe_counts)
        sqrt_w = np.sqrt(raw_w)
        weights = torch.tensor(sqrt_w / sqrt_w.mean(), dtype=torch.float32, device=device)
        return nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    return LDAMLoss(cls_num_list=counts.tolist(), max_m=0.5).to(device)


def _train_fold_model(
    model: nn.Module,
    train_data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    val_data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    epochs: int,
    batch_size: int,
    diff_weight: float,
    s2_dropout_prob: float,
) -> float:
    x_tr, doy_tr, mask_tr, y_tr = train_data
    x_val, doy_val, mask_val, y_val_np = val_data
    n_train = x_tr.shape[0]
    dev = x_tr.device
    present_val = np.unique(y_val_np)

    best_f1 = -1.0
    best_weights = None
    ema = EMA(model, decay=0.992)
    use_diff = diff_weight > 0.0

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_train, device=dev)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            bx, bdoy, bmask = augment_tensor_batch(x_tr[idx], doy_tr[idx], mask_tr[idx])
            by = y_tr[idx]

            s2_mask = None
            if s2_dropout_prob > 0.0:
                s2_mask = (
                    torch.zeros_like(bmask)
                    if torch.rand(1, device=dev).item() < s2_dropout_prob
                    else torch.ones_like(bmask)
                )

            optimizer.zero_grad(set_to_none=True)
            if use_diff:
                logits, diff_loss = model(bx, bdoy, bmask, s2_mask=s2_mask, return_diff_loss=True)
                loss = criterion(logits, by) + diff_weight * diff_loss
            else:
                logits = model(bx, bdoy, bmask, s2_mask=s2_mask, return_diff_loss=False)
                loss = criterion(logits, by)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            ema.update()

        ema.apply_shadow()
        model.eval()
        with torch.no_grad():
            preds = model(x_val, doy_val, mask_val).argmax(dim=-1).cpu().numpy()

        f1 = f1_score(y_val_np, preds, labels=present_val, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
        ema.restore()

    if best_weights is not None:
        model.load_state_dict(best_weights)

    return best_f1


def _evaluate_ensemble_split(
    train_records: List[Dict[str, Any]],
    eval_records: List[Dict[str, Any]],
    max_month: int,
    spec: AblationSpec,
    seeds: Sequence[int],
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    n_folds: int = 5,
) -> Dict[str, Any]:
    in_channels = 3 if spec.modality == "s1_only" else (5 if spec.modality == "s2_only" else 8)
    labels_train = np.array([TARGET_TO_IDX[int(r["target"])] for r in train_records])

    cv_f1_seeds, cv_oa_seeds = [], []
    eval_f1_seeds, eval_oa_seeds = [], []
    per_seed_rows = []
    agg_eval_probs = None
    eval_raw_targets = None

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)

        effective_folds = min(n_folds, max(2, len(train_records) // 2))
        skf = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=seed)
        fold_f1s, fold_oas = [], []
        seed_eval_probs = None

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            splits = list(skf.split(train_records, labels_train))

        for tr_idx, val_idx in splits:
            tr_sub = [train_records[i] for i in tr_idx]
            val_sub = [train_records[i] for i in val_idx]

            ch_mean, ch_std = _compute_modality_stats(tr_sub, max_month=max_month, modality=spec.modality)
            x_tr, doy_tr, mask_tr, y_tr, _ = build_resident_tensors(
                tr_sub, max_month, ch_mean, ch_std, device, modality=spec.modality
            )
            x_val, doy_val, mask_val, y_val, val_raw_t = build_resident_tensors(
                val_sub, max_month, ch_mean, ch_std, device, modality=spec.modality
            )
            x_ev, doy_ev, mask_ev, _, eval_raw_targets = build_resident_tensors(
                eval_records, max_month, ch_mean, ch_std, device, modality=spec.modality
            )

            criterion = _build_criterion(spec.loss_type, y_tr.cpu().numpy(), device)
            model = LTAE(
                in_channels=in_channels,
                num_classes=10,
                n_queries=spec.n_queries,
                modality=spec.modality,
                fusion_mode=spec.fusion_mode,
            ).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            steps_per_epoch = max((x_tr.shape[0] + batch_size - 1) // batch_size, 1)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=lr,
                epochs=epochs,
                steps_per_epoch=steps_per_epoch,
                pct_start=0.15,
            )

            _train_fold_model(
                model,
                (x_tr, doy_tr, mask_tr, y_tr),
                (x_val, doy_val, mask_val, y_val.cpu().numpy()),
                criterion,
                optimizer,
                scheduler,
                epochs=epochs,
                batch_size=batch_size,
                diff_weight=spec.diff_weight,
                s2_dropout_prob=spec.s2_dropout_prob,
            )

            val_probs = predict_proba_tta_tensors(model, x_val, doy_val, mask_val)
            val_preds_raw = np.array([IDX_TO_TARGET[i] for i in val_probs.argmax(axis=-1)])
            present_val = np.unique(val_raw_t)
            fold_f1s.append(f1_score(val_raw_t, val_preds_raw, labels=present_val, average="macro", zero_division=0))
            fold_oas.append(accuracy_score(val_raw_t, val_preds_raw))

            fold_ev_probs = predict_proba_tta_tensors(model, x_ev, doy_ev, mask_ev)
            seed_eval_probs = fold_ev_probs if seed_eval_probs is None else seed_eval_probs + fold_ev_probs

        seed_cv_f1 = float(np.mean(fold_f1s))
        seed_cv_oa = float(np.mean(fold_oas))
        cv_f1_seeds.append(seed_cv_f1)
        cv_oa_seeds.append(seed_cv_oa)

        mean_seed_probs = seed_eval_probs / float(effective_folds)
        agg_eval_probs = mean_seed_probs if agg_eval_probs is None else agg_eval_probs + mean_seed_probs

        ev_preds_raw = np.array([IDX_TO_TARGET[i] for i in mean_seed_probs.argmax(axis=-1)])
        present_ev = np.unique(eval_raw_targets)
        seed_ev_f1 = float(f1_score(eval_raw_targets, ev_preds_raw, labels=present_ev, average="macro", zero_division=0))
        seed_ev_oa = float(accuracy_score(eval_raw_targets, ev_preds_raw))
        eval_f1_seeds.append(seed_ev_f1)
        eval_oa_seeds.append(seed_ev_oa)

        per_seed_rows.append(
            {
                "seed": seed,
                "cv_f1": seed_cv_f1,
                "cv_oa": seed_cv_oa,
                "eval_f1": seed_ev_f1,
                "eval_oa": seed_ev_oa,
            }
        )

    consensus_preds = np.array([IDX_TO_TARGET[i] for i in (agg_eval_probs / float(len(seeds))).argmax(axis=-1)])
    return {
        "cv_f1_mean": float(np.mean(cv_f1_seeds)),
        "cv_f1_std": float(np.std(cv_f1_seeds)),
        "cv_oa_mean": float(np.mean(cv_oa_seeds)),
        "eval_f1_mean": float(np.mean(eval_f1_seeds)),
        "eval_f1_std": float(np.std(eval_f1_seeds)),
        "eval_oa_mean": float(np.mean(eval_oa_seeds)),
        "n_eval_parcels": int(len(eval_raw_targets)),
        "per_seed": per_seed_rows,
        "consensus_true": eval_raw_targets.tolist(),
        "consensus_pred": consensus_preds.tolist(),
    }


def _evaluate_rf_loyo(
    train_records: List[Dict[str, Any]], max_month: int, seeds: Sequence[int]
) -> Dict[str, Any]:
    X, y, years, active = build_feature_matrix(
        train_records, max_month=max_month, representation="R1", modality="s1_s2"
    )
    X, y, years = X[active], y[active], years[active]
    per_year: Dict[str, Any] = {}

    for held_out_year in sorted(np.unique(years).tolist()):
        tr_mask = years != held_out_year
        val_mask = years == held_out_year
        present = np.unique(y[val_mask])
        f1s, oas = [], []

        for seed in seeds:
            rf = RandomForestClassifier(
                n_estimators=200, class_weight="balanced_subsample", random_state=seed, n_jobs=-1
            )
            rf.fit(X[tr_mask], y[tr_mask])
            preds = rf.predict(X[val_mask])
            f1s.append(float(f1_score(y[val_mask], preds, labels=present, average="macro", zero_division=0)))
            oas.append(float(accuracy_score(y[val_mask], preds)))

        per_year[str(held_out_year)] = {
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s)),
            "oa_mean": float(np.mean(oas)),
            "n_parcels": int(val_mask.sum()),
            "per_seed_f1": f1s,
            "per_seed_oa": oas,
        }

    return per_year


def plot_ablation_and_loyo(
    results: Dict[str, Any], output_path: Path, loyo_cutoff: str = "M10"
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.4), dpi=300)

    ablation_data = results["ablation_2024"]
    variant_keys = [spec.name for spec in ABLATION_SPECS if spec.name in ablation_data]
    variant_labels = [next(s.label for s in ABLATION_SPECS if s.name == k) for k in variant_keys]

    avail_months = list(ablation_data[variant_keys[0]].keys())
    primary_m = "M05" if "M05" in avail_months else avail_months[0]
    secondary_m = "M08" if "M08" in avail_months else (avail_months[-1] if len(avail_months) > 1 else None)

    y_pos = np.arange(len(variant_keys))
    p_means = [ablation_data[k][primary_m]["test_2024_f1_mean"] * 100 for k in variant_keys]
    p_stds = [ablation_data[k][primary_m]["test_2024_f1_std"] * 100 for k in variant_keys]

    if secondary_m and secondary_m != primary_m:
        s_means = [ablation_data[k][secondary_m]["test_2024_f1_mean"] * 100 for k in variant_keys]
        s_stds = [ablation_data[k][secondary_m]["test_2024_f1_std"] * 100 for k in variant_keys]
        h = 0.36
        axes[0].barh(
            y_pos - h / 2, p_means, height=h, xerr=p_stds, capsize=3, color="#1F4E79", label=f"{primary_m} (Early Decision)"
        )
        axes[0].barh(
            y_pos + h / 2, s_means, height=h, xerr=s_stds, capsize=3, color="#E08214", label=f"{secondary_m} (Post-Harvest)"
        )
    else:
        axes[0].barh(y_pos, p_means, height=0.5, xerr=p_stds, capsize=3, color="#1F4E79", label=primary_m)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(variant_labels, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Macro-F1 (%) on Unseen 2024")
    axes[0].set_title("Source & Component Ablation (Out-of-Year 2024)", fontsize=11, fontweight="bold", pad=28)
    axes[0].set_xlim(0, 105)
    axes[0].grid(axis="x", linestyle="--", alpha=0.5)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.5, frameon=True)

    loyo_block = results["loyo_unseen_years"]
    loyo_m = loyo_cutoff if loyo_cutoff in loyo_block else list(loyo_block.keys())[-1]
    years = sorted(loyo_block[loyo_m]["per_year"].keys())

    ltae_means = [loyo_block[loyo_m]["per_year"][yr]["ltae_f1_mean"] * 100 for yr in years]
    ltae_stds = [loyo_block[loyo_m]["per_year"][yr]["ltae_f1_std"] * 100 for yr in years]
    rf_means = [loyo_block[loyo_m]["per_year"][yr]["rf_f1_mean"] * 100 for yr in years]
    rf_stds = [loyo_block[loyo_m]["per_year"][yr]["rf_f1_std"] * 100 for yr in years]
    x_labels = [YEAR_CLIMATE_TAGS.get(int(yr), str(yr)) for yr in years]

    has_2024 = False
    if "full_xmodal_ltae" in ablation_data and loyo_m in ablation_data["full_xmodal_ltae"]:
        ltae_means.append(ablation_data["full_xmodal_ltae"][loyo_m]["test_2024_f1_mean"] * 100)
        ltae_stds.append(ablation_data["full_xmodal_ltae"][loyo_m]["test_2024_f1_std"] * 100)
        rf_24 = results.get("rf_test_2024_ref", {}).get(loyo_m, {})
        rf_means.append(rf_24.get("f1_mean", 0.0) * 100)
        rf_stds.append(rf_24.get("f1_std", 0.0) * 100)
        x_labels.append(YEAR_CLIMATE_TAGS[2024])
        has_2024 = True

    x_pos = np.arange(len(x_labels))
    w = 0.35
    axes[1].bar(
        x_pos - w / 2, ltae_means, width=w, yerr=ltae_stds, capsize=3, color="#1F4E79", label="XModal-Diffusion-LTAE (R1)"
    )
    axes[1].bar(
        x_pos + w / 2, rf_means, width=w, yerr=rf_stds, capsize=3, color="#D9534F", label="Baseline: Random Forest (R1)"
    )
    if has_2024:
        axes[1].axvline(len(x_labels) - 1.5, color="#555555", linestyle=":", linewidth=1.3)

    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(x_labels, fontsize=8.8)
    axes[1].set_ylabel(f"Macro-F1 (%) at {loyo_m} Cutoff")
    axes[1].set_title(f"Unseen-Year Generalization: LOYO + 2024 ({loyo_m})", fontsize=11, fontweight="bold", pad=28)
    axes[1].set_ylim(0, 105)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.5, frameon=True)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix_m08(y_true: List[int], y_pred: List[int], output_path: Path) -> Dict[str, Any]:
    labels = sorted(np.unique(np.concatenate([y_true, y_pred])).tolist())
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm.astype(np.float32), row_sums, out=np.zeros_like(cm, dtype=np.float32), where=row_sums > 0) * 100.0

    names = [f"{config.crop_names.get(c, str(c))}\n({c})" for c in labels]
    fig, ax = plt.subplots(figsize=(8.6, 6.8), dpi=300)
    im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row Recall (%)")

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(names, rotation=38, ha="right", fontsize=8.5)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlabel("Predicted Crop Class", fontsize=10, fontweight="bold")
    ax.set_ylabel("True Crop Class (2024 Season)", fontsize=10, fontweight="bold")
    ax.set_title("XModal-Diffusion-LTAE Confusion Matrix — Unseen 2024 (August M08)", fontsize=11, fontweight="bold")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = int(cm[i, j])
            if count > 0:
                color = "white" if cm_pct[i, j] >= 55.0 else "black"
                ax.text(j, i, f"{count}\n({cm_pct[i, j]:.0f}%)", ha="center", va="center", color=color, fontsize=7.5)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

    confusions = []
    for i, true_c in enumerate(labels):
        for j, pred_c in enumerate(labels):
            if i != j and cm[i, j] > 0:
                confusions.append(
                    {
                        "true_code": int(true_c),
                        "true_name": config.crop_names.get(true_c, str(true_c)),
                        "pred_code": int(pred_c),
                        "pred_name": config.crop_names.get(pred_c, str(pred_c)),
                        "count": int(cm[i, j]),
                    }
                )
    confusions.sort(key=lambda d: d["count"], reverse=True)
    return {"labels": labels, "matrix_counts": cm.tolist(), "top_confusions": confusions[:8]}


def run_ablation_and_loyo_suite(
    ablation_months: Sequence[int] = (5, 7, 8, 10),
    loyo_months: Sequence[int] = (5, 10),
    device_override: Optional[str] = None,
    epochs: int = 70,
    batch_size: int = 16,
    lr: float = 2e-3,
    weight_decay: float = 2e-2,
    loyo_folds: int = 5,
    csv_output_path: Optional[Path] = None,
    json_output_path: Optional[Path] = None,
    fig_output_path: Optional[Path] = None,
    cm_output_path: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Path, Path, Path]:
    device = get_execution_device(device_override)
    print(f"[Device Selection] Engine actively assigned to: {device}")

    data_cache = load_or_build_cache()
    train_recs = data_cache["train"]
    test_recs = data_cache["test"]

    baseline_json = config.baseline_metrics_path
    if not baseline_json.exists():
        baseline_json = Path("docs/cp2_metrics.json")
    rf_ref = {}
    if baseline_json.exists():
        with open(baseline_json, "r") as f:
            bdata = json.load(f)
        for m in ablation_months:
            m_info = bdata["test_2024"]["R1_s1_s2"][str(m)]
            rf_ref[f"M{m:02d}"] = {"f1_mean": m_info["rf_macro_f1_mean"], "f1_std": m_info["rf_macro_f1_std"]}

    target_csv = csv_output_path or config.ablation_csv_path
    target_json = json_output_path or config.ablation_metrics_path
    target_fig = fig_output_path or config.ablation_figure_path
    target_cm = cm_output_path or config.confusion_figure_path
    target_json.parent.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Any] = {
        "ablation_2024": {},
        "loyo_unseen_years": {},
        "rf_test_2024_ref": rf_ref,
        "m08_error_analysis": {},
    }
    csv_rows: List[List[Any]] = []
    m08_consensus: Optional[Tuple[List[int], List[int]]] = None

    print("\n=== STAGE 1: Source & Component Ablation Study ===")
    for spec in ABLATION_SPECS:
        results["ablation_2024"][spec.name] = {}
        t0 = time.time()
        print(f"\n[Ablation Variant: {spec.label}] ({spec.modality}, fusion={spec.fusion_mode}, N_Q={spec.n_queries}, diff={spec.diff_weight}, loss={spec.loss_type})")

        for m in ablation_months:
            m_str = f"M{m:02d}"
            active_tr = [r for r in train_recs if np.any(r["months"] <= m)]
            active_te = [r for r in test_recs if np.any(r["months"] <= m)]

            res = _evaluate_ensemble_split(
                train_records=active_tr,
                eval_records=active_te,
                max_month=m,
                spec=spec,
                seeds=config.seeds,
                device=device,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                weight_decay=weight_decay,
                n_folds=5,
            )

            results["ablation_2024"][spec.name][m_str] = {
                "cv_f1_mean": res["cv_f1_mean"],
                "cv_f1_std": res["cv_f1_std"],
                "cv_oa_mean": res["cv_oa_mean"],
                "test_2024_f1_mean": res["eval_f1_mean"],
                "test_2024_f1_std": res["eval_f1_std"],
                "test_2024_oa_mean": res["eval_oa_mean"],
            }

            if spec.name == "full_xmodal_ltae" and m == 8:
                m08_consensus = (res["consensus_true"], res["consensus_pred"])

            for srow in res["per_seed"]:
                csv_rows.append(["Ablation_CV", m_str, spec.name, spec.modality, "2020-2023", srow["seed"], srow["cv_f1"], srow["cv_oa"]])
                csv_rows.append(["Ablation_Test2024", m_str, spec.name, spec.modality, "2024", srow["seed"], srow["eval_f1"], srow["eval_oa"]])

            print(
                f" -> {m_str} | CV F1: {res['cv_f1_mean']*100:5.1f}% ± {res['cv_f1_std']*100:3.1f}% "
                f"| Test 2024 F1: {res['eval_f1_mean']*100:5.1f}% ± {res['eval_f1_std']*100:3.1f}%"
            )

        print(f" [Completed {spec.name} in {time.time() - t0:.1f}s]")
        with open(target_json, "w") as f:
            json.dump(results, f, indent=2)

    print("\n=== STAGE 2: Leave-One-Year-Out (LOYO) Unseen-Year Evaluation ===")
    full_spec = ABLATION_SPECS[0]
    for m in loyo_months:
        m_str = f"M{m:02d}"
        active_recs = [r for r in train_recs if np.any(r["months"] <= m)]
        years = sorted(list({int(r["year"]) for r in active_recs}))

        rf_loyo = _evaluate_rf_loyo(train_recs, max_month=m, seeds=config.seeds)
        per_year_summary: Dict[str, Any] = {}

        print(f"\n[LOYO Cutoff {m_str}] Evaluating held-out years {years}...")
        for held_year in years:
            t_yr = time.time()
            tr_yr = [r for r in active_recs if int(r["year"]) != held_year]
            te_yr = [r for r in active_recs if int(r["year"]) == held_year]
            if len(te_yr) == 0 or len(tr_yr) == 0:
                continue

            ltae_res = _evaluate_ensemble_split(
                train_records=tr_yr,
                eval_records=te_yr,
                max_month=m,
                spec=full_spec,
                seeds=config.seeds,
                device=device,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                weight_decay=weight_decay,
                n_folds=loyo_folds,
            )

            rf_yr = rf_loyo[str(held_year)]
            per_year_summary[str(held_year)] = {
                "n_parcels": ltae_res["n_eval_parcels"],
                "ltae_f1_mean": ltae_res["eval_f1_mean"],
                "ltae_f1_std": ltae_res["eval_f1_std"],
                "ltae_oa_mean": ltae_res["eval_oa_mean"],
                "rf_f1_mean": rf_yr["f1_mean"],
                "rf_f1_std": rf_yr["f1_std"],
                "rf_oa_mean": rf_yr["oa_mean"],
            }

            for srow in ltae_res["per_seed"]:
                csv_rows.append(["LOYO", m_str, "full_xmodal_ltae", "s1_s2", str(held_year), srow["seed"], srow["eval_f1"], srow["eval_oa"]])
            for seed, rf_f1, rf_oa in zip(config.seeds, rf_yr["per_seed_f1"], rf_yr["per_seed_oa"]):
                csv_rows.append(["LOYO", m_str, "RandomForest_R1", "s1_s2", str(held_year), seed, rf_f1, rf_oa])

            print(
                f" -> Held-out {held_year} (n={ltae_res['n_eval_parcels']:3d}) | "
                f"L-TAE F1: {ltae_res['eval_f1_mean']*100:5.1f}% ± {ltae_res['eval_f1_std']*100:3.1f}% | "
                f"RF F1: {rf_yr['f1_mean']*100:5.1f}% ± {rf_yr['f1_std']*100:3.1f}% ({time.time() - t_yr:.1f}s)"
            )

        results["loyo_unseen_years"][m_str] = {
            "per_year": per_year_summary,
            "ltae_loyo_f1_mean": float(np.mean([v["ltae_f1_mean"] for v in per_year_summary.values()])),
            "rf_loyo_f1_mean": float(np.mean([v["rf_f1_mean"] for v in per_year_summary.values()])),
        }

        with open(target_json, "w") as f:
            json.dump(results, f, indent=2)

    if m08_consensus is not None:
        results["m08_error_analysis"] = plot_confusion_matrix_m08(m08_consensus[0], m08_consensus[1], target_cm)

    target_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(target_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experiment", "cutoff_month", "variant", "modality", "eval_year", "seed", "macro_f1", "accuracy"])
        writer.writerows(csv_rows)

    with open(target_json, "w") as f:
        json.dump(results, f, indent=2)

    plot_ablation_and_loyo(results, target_fig)
    return results, target_csv, target_fig, target_cm