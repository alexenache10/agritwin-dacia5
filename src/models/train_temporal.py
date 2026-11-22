import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset

from src.models.ltae import LTAE
from src.models.representations import load_or_build_cache
from src.utils.config import config


def get_execution_device() -> torch.device:
    return torch.device("cpu")


class SITSDataset(Dataset):
    def __init__(
        self,
        records: List[Dict[str, Any]],
        max_month: int = 10,
        modality: str = "raw",
        augment: bool = False,
    ):
        self.augment = augment
        self.samples = []
        for r in records:
            idx = np.where(r["months"] <= max_month)[0]
            if len(idx) == 0:
                continue
            seq = r["raw_seq"][idx] if modality == "raw" else r["bio_seq"][idx]
            self.samples.append(
                {
                    "x": torch.from_numpy(seq).float(),
                    "doy": torch.from_numpy(r["doys"][idx]).float(),
                    "y": int(r["target"]),
                    "parcel_uid": r["parcel_uid"],
                }
            )

        self.targets = [s["y"] for s in self.samples]
        unique_targets = sorted(list(set(self.targets)))
        self.target_to_idx = {t: i for i, t in enumerate(unique_targets)}
        self.idx_to_target = {i: t for t, i in self.target_to_idx.items()}

        for s in self.samples:
            s["label"] = self.target_to_idx[s["y"]]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        x = sample["x"].clone()
        doy = sample["doy"].clone()

        if self.augment:
            seq_len = x.shape[0]
            if seq_len > 4:
                keep_prob = np.random.uniform(0.85, 1.0)
                mask_keep = torch.rand(seq_len) < keep_prob
                if mask_keep.sum() > 2:
                    x = x[mask_keep]
                    doy = doy[mask_keep]

            doy_jitter = torch.randn_like(doy) * 1.5
            doy = torch.clamp(doy + doy_jitter, min=1.0, max=366.0)

            noise = torch.randn_like(x) * 0.01
            x = x + noise

        return {
            "x": x,
            "doy": doy,
            "y": sample["y"],
            "label": sample["label"],
            "parcel_uid": sample["parcel_uid"],
        }


def pad_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    lengths = [len(b["x"]) for b in batch]
    max_len = max(lengths)
    feat_dim = batch[0]["x"].shape[-1]

    x_padded = torch.zeros((len(batch), max_len, feat_dim), dtype=torch.float32)
    doy_padded = torch.zeros((len(batch), max_len), dtype=torch.float32)
    mask = torch.zeros((len(batch), max_len), dtype=torch.bool)
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    raw_targets = torch.tensor([b["y"] for b in batch], dtype=torch.long)

    for i, b in enumerate(batch):
        l = lengths[i]
        x_padded[i, :l] = b["x"]
        doy_padded[i, :l] = b["doy"]
        mask[i, :l] = True

    return {
        "x": x_padded,
        "doy": doy_padded,
        "mask": mask,
        "labels": labels,
        "raw_targets": raw_targets,
    }


def train_single_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int = 30,
) -> float:
    best_f1 = -1.0
    best_weights = None

    for _ in range(epochs):
        model.train()
        for batch in train_loader:
            x = batch["x"].to(device)
            doy = batch["doy"].to(device)
            mask = batch["mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            out = model(x, doy, mask)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()

        model.eval()
        all_preds, all_trues = [], []
        with torch.no_grad():
            for batch in val_loader:
                x = batch["x"].to(device)
                doy = batch["doy"].to(device)
                mask = batch["mask"].to(device)
                preds = model(x, doy, mask).argmax(dim=-1).cpu().numpy()
                all_preds.extend(preds)
                all_trues.extend(batch["labels"].numpy())

        f1 = f1_score(all_trues, all_preds, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_weights is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})

    return best_f1


def plot_benchmark_comparison(summary_results: dict, output_image_path: Path) -> None:
    months = ["M05", "M06", "M07", "M08", "M09", "M10"]
    labels = ["May", "Jun", "Jul", "Aug", "Sep", "Oct (Full)"]

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.0), dpi=300)

    cv_ltae = [summary_results["cv_5fold"][m]["ltae_f1_mean"] * 100 for m in months]
    cv_ltae_std = [summary_results["cv_5fold"][m]["ltae_f1_std"] * 100 for m in months]
    cv_rf = [summary_results["cv_5fold"][m]["rf_f1_mean"] * 100 for m in months]
    cv_rf_std = [summary_results["cv_5fold"][m]["rf_f1_std"] * 100 for m in months]

    x = np.arange(len(months))
    axes[0].plot(x, cv_ltae, marker="o", lw=2.4, color="#1F4E79", label="Model: L-TAE (Temporal Attention)")
    axes[0].fill_between(
        x,
        np.array(cv_ltae) - np.array(cv_ltae_std),
        np.array(cv_ltae) + np.array(cv_ltae_std),
        color="#1F4E79",
        alpha=0.15,
    )
    axes[0].plot(x, cv_rf, marker="s", lw=2.0, linestyle="--", color="#D9534F", label="Baseline: Random Forest (R1)")
    axes[0].fill_between(
        x,
        np.array(cv_rf) - np.array(cv_rf_std),
        np.array(cv_rf) + np.array(cv_rf_std),
        color="#D9534F",
        alpha=0.12,
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Macro-F1 (%)")
    axes[0].set_xlabel("Cutoff Month (2020-2023 Cohort)")
    axes[0].set_title("Parcel-Grouped 5-Fold CV: Method vs. Baseline", fontsize=11, fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="lower right", fontsize=8.5, frameon=True)

    t24_ltae = [summary_results["test_2024"][m]["ltae_f1_mean"] * 100 for m in months]
    t24_ltae_std = [summary_results["test_2024"][m]["ltae_f1_std"] * 100 for m in months]
    t24_rf = [summary_results["test_2024"][m]["rf_f1_mean"] * 100 for m in months]
    t24_rf_std = [summary_results["test_2024"][m]["rf_f1_std"] * 100 for m in months]

    w = 0.35
    axes[1].bar(
        x - w / 2,
        t24_ltae,
        width=w,
        yerr=t24_ltae_std,
        capsize=3,
        color="#1F4E79",
        label="Model: L-TAE (Deep Learning)",
    )
    axes[1].bar(
        x + w / 2,
        t24_rf,
        width=w,
        yerr=t24_rf_std,
        capsize=3,
        color="#D9534F",
        label="Baseline: Random Forest (R1)",
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Macro-F1 (%) on Unseen 2024")
    axes[1].set_xlabel("Cutoff Month (2024 Season)")
    axes[1].set_title("Out-of-Year Test (2024): Method vs. Baseline", fontsize=11, fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    axes[1].legend(loc="upper right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    output_image_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_image_path, bbox_inches="tight")
    plt.close(fig)


def run_temporal_benchmark(
    csv_output_path: Optional[Path] = None,
    json_output_path: Optional[Path] = None,
    fig_output_path: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Path, Path]:
    device = get_execution_device()
    print(f"[Device Selection] Engine actively assigned to: {device}")

    data_cache = load_or_build_cache()
    train_recs = data_cache["train"]
    test_recs = data_cache["test"]

    baseline_json = config.baseline_metrics_path
    if not baseline_json.exists():
        baseline_json = Path("docs/cp2_metrics.json")

    with open(baseline_json, "r") as f:
        baseline_data = json.load(f)

    csv_rows = []
    summary_results = {"cv_5fold": {}, "test_2024": {}}
    target_csv = csv_output_path or config.benchmark_csv_path
    target_json = json_output_path or config.temporal_metrics_path
    target_fig = fig_output_path or config.comparison_figure_path

    for m in [5, 6, 7, 8, 9, 10]:
        m_str = f"M{m:02d}"
        print(f"\n[Processing Cutoff {m_str}] Training L-TAE on CV 5-Fold & Out-of-Year 2024...")

        active_train_records = [r for r in train_recs if np.any(r["months"] <= m)]
        active_test_records = [r for r in test_recs if np.any(r["months"] <= m)]

        train_ds_clean = SITSDataset(active_train_records, max_month=m, modality="raw", augment=False)
        test_ds = SITSDataset(active_test_records, max_month=m, modality="raw", augment=False)

        labels_train = np.array(train_ds_clean.targets)
        unique_labels, counts = np.unique(labels_train, return_counts=True)
        weights = 1.0 / (counts.astype(np.float32) + 1e-5)
        weights = weights / weights.sum()
        class_weights_t = torch.tensor(weights, dtype=torch.float32).to(device)

        cv_ltae_f1s, cv_ltae_oas = [], []

        for seed in config.seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)

            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            fold_f1s, fold_oas = [], []

            for tr_idx, val_idx in skf.split(train_ds_clean.samples, labels_train):
                tr_sub = [active_train_records[i] for i in tr_idx]
                val_sub = [active_train_records[i] for i in val_idx]

                tr_ds_aug = SITSDataset(tr_sub, max_month=m, modality="raw", augment=True)
                val_ds_plain = SITSDataset(val_sub, max_month=m, modality="raw", augment=False)

                tr_ld = DataLoader(tr_ds_aug, batch_size=32, shuffle=True, collate_fn=pad_collate_fn, pin_memory=False)
                val_ld = DataLoader(val_ds_plain, batch_size=32, shuffle=False, collate_fn=pad_collate_fn, pin_memory=False)

                model = LTAE(in_channels=14, num_classes=len(unique_labels)).to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
                criterion = nn.CrossEntropyLoss(weight=class_weights_t)

                train_single_model(model, tr_ld, val_ld, criterion, optimizer, device, epochs=30)

                model.eval()
                p_list, t_list = [], []
                with torch.no_grad():
                    for batch in val_ld:
                        preds = model(batch["x"].to(device), batch["doy"].to(device), batch["mask"].to(device))
                        p_list.extend(preds.argmax(dim=-1).cpu().numpy())
                        t_list.extend(batch["labels"].numpy())

                fold_f1s.append(f1_score(t_list, p_list, average="macro", zero_division=0))
                fold_oas.append(accuracy_score(t_list, p_list))

            mean_seed_f1 = float(np.mean(fold_f1s))
            mean_seed_oa = float(np.mean(fold_oas))
            cv_ltae_f1s.append(mean_seed_f1)
            cv_ltae_oas.append(mean_seed_oa)

            csv_rows.append(["CV_2020-2023", m_str, "L-TAE", "Raw_14ch_Aug", seed, mean_seed_f1, mean_seed_oa])

            rf_f1 = baseline_data["cv_2020_2023"]["R1_s1_s2"][str(m)]["rf_macro_f1_mean"]
            rf_oa = baseline_data["cv_2020_2023"]["R1_s1_s2"][str(m)]["rf_oa_mean"]
            csv_rows.append(["CV_2020-2023", m_str, "RandomForest", "R1_Biophysical", seed, rf_f1, rf_oa])

        tr_full_aug_ds = SITSDataset(active_train_records, max_month=m, modality="raw", augment=True)
        tr_full_ld = DataLoader(tr_full_aug_ds, batch_size=32, shuffle=True, collate_fn=pad_collate_fn, pin_memory=False)

        t24_ltae_f1s, t24_ltae_oas = [], []
        for seed in config.seeds:
            torch.manual_seed(seed)
            model_eval = LTAE(in_channels=14, num_classes=len(unique_labels)).to(device)
            optimizer = torch.optim.AdamW(model_eval.parameters(), lr=1e-3, weight_decay=1e-2)
            criterion = nn.CrossEntropyLoss(weight=class_weights_t)

            for _ in range(30):
                model_eval.train()
                for batch in tr_full_ld:
                    optimizer.zero_grad()
                    out = model_eval(batch["x"].to(device), batch["doy"].to(device), batch["mask"].to(device))
                    loss = criterion(out, batch["labels"].to(device))
                    loss.backward()
                    optimizer.step()

            model_eval.eval()
            te_ld = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=pad_collate_fn, pin_memory=False)
            p_raw, t_raw = [], []
            with torch.no_grad():
                for batch in te_ld:
                    preds = model_eval(batch["x"].to(device), batch["doy"].to(device), batch["mask"].to(device))
                    pred_indices = preds.argmax(dim=-1).cpu().numpy()
                    for pi in pred_indices:
                        p_raw.append(train_ds_clean.idx_to_target[pi])
                    t_raw.extend(batch["raw_targets"].numpy())

            f1_24 = f1_score(t_raw, p_raw, average="macro", zero_division=0)
            oa_24 = accuracy_score(t_raw, p_raw)
            t24_ltae_f1s.append(f1_24)
            t24_ltae_oas.append(oa_24)

            csv_rows.append(["Test_2024", m_str, "L-TAE", "Raw_14ch_Aug", seed, f1_24, oa_24])

            rf_24_f1 = baseline_data["test_2024"]["R1_s1_s2"][str(m)]["rf_macro_f1_mean"]
            rf_24_oa = baseline_data["test_2024"]["R1_s1_s2"][str(m)]["rf_oa_mean"]
            csv_rows.append(["Test_2024", m_str, "RandomForest", "R1_Biophysical", seed, rf_24_f1, rf_24_oa])

        summary_results["cv_5fold"][m_str] = {
            "ltae_f1_mean": float(np.mean(cv_ltae_f1s)),
            "ltae_f1_std": float(np.std(cv_ltae_f1s)),
            "ltae_oa_mean": float(np.mean(cv_ltae_oas)),
            "rf_f1_mean": float(baseline_data["cv_2020_2023"]["R1_s1_s2"][str(m)]["rf_macro_f1_mean"]),
            "rf_f1_std": float(baseline_data["cv_2020_2023"]["R1_s1_s2"][str(m)]["rf_macro_f1_std"]),
            "rf_oa_mean": float(baseline_data["cv_2020_2023"]["R1_s1_s2"][str(m)]["rf_oa_mean"]),
        }

        summary_results["test_2024"][m_str] = {
            "ltae_f1_mean": float(np.mean(t24_ltae_f1s)),
            "ltae_f1_std": float(np.std(t24_ltae_f1s)),
            "ltae_oa_mean": float(np.mean(t24_ltae_oas)),
            "rf_f1_mean": float(baseline_data["test_2024"]["R1_s1_s2"][str(m)]["rf_macro_f1_mean"]),
            "rf_f1_std": float(baseline_data["test_2024"]["R1_s1_s2"][str(m)]["rf_macro_f1_std"]),
            "rf_oa_mean": float(baseline_data["test_2024"]["R1_s1_s2"][str(m)]["rf_oa_mean"]),
        }

        print(f" -> {m_str} finalizat | CV L-TAE F1: {np.mean(cv_ltae_f1s)*100:.1f}% | Test 2024 L-TAE F1: {np.mean(t24_ltae_f1s)*100:.1f}%")

    target_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(target_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["protocol", "cutoff_month", "model", "representation", "seed", "macro_f1", "accuracy"])
        writer.writerows(csv_rows)

    target_json.parent.mkdir(parents=True, exist_ok=True)
    with open(target_json, "w") as f:
        json.dump(summary_results, f, indent=2)

    plot_benchmark_comparison(summary_results, target_fig)

    return summary_results, target_csv, target_fig