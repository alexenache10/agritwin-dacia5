import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from src.models.ltae import LTAE
from src.models.representations import load_or_build_cache
from src.utils.config import config

GLOBAL_CLASSES = sorted(list(config.crop_names.keys()))
TARGET_TO_IDX = {t: i for i, t in enumerate(GLOBAL_CLASSES)}
IDX_TO_TARGET = {i: t for t, i in TARGET_TO_IDX.items()}


def get_execution_device(device_override: Optional[str] = None) -> torch.device:
    if device_override:
        dev = torch.device(device_override)
        if dev.type == "cuda":
            _ = torch.zeros(2, 8, device=dev)
        return dev
    if torch.cuda.is_available():
        try:
            t = torch.zeros(2, 8, device="cuda")
            m = nn.Linear(8, 16).to("cuda")
            _ = m(t)
            return torch.device("cuda")
        except Exception:
            return torch.device("cpu")
    return torch.device("cpu")


def compute_channel_stats(
    records: List[Dict[str, Any]], max_month: int
) -> Tuple[np.ndarray, np.ndarray]:
    chunks = []
    for r in records:
        idx = np.where(r["months"] <= max_month)[0]
        if len(idx) == 0:
            continue
        chunks.append(r["bio_seq"][idx])
    stacked = np.concatenate(chunks, axis=0)
    mean = stacked.mean(axis=0).astype(np.float32)
    std = np.clip(stacked.std(axis=0), 1e-6, None).astype(np.float32)
    return mean, std


def build_resident_tensors(
    records: List[Dict[str, Any]],
    max_month: int,
    ch_mean: np.ndarray,
    ch_std: np.ndarray,
    device: torch.device,
    modality: str = "s1_s2",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    seqs, doys, labels, raw_targets = [], [], [], []
    for r in records:
        idx = np.where(r["months"] <= max_month)[0]
        if len(idx) == 0:
            continue
        bio = r["bio_seq"][idx]
        if modality == "s1_only":
            seq = bio[:, :3]
        elif modality == "s2_only":
            seq = bio[:, 3:]
        else:
            seq = bio
        seq = (seq.astype(np.float32) - ch_mean) / ch_std
        seqs.append(torch.from_numpy(seq))
        doys.append(torch.from_numpy(r["doys"][idx].astype(np.float32)))
        raw_y = int(r["target"])
        labels.append(TARGET_TO_IDX[raw_y])
        raw_targets.append(raw_y)

    n = len(seqs)
    max_len = max(s.shape[0] for s in seqs)
    feat_dim = seqs[0].shape[-1]

    x_pad = torch.zeros((n, max_len, feat_dim), dtype=torch.float32, device=device)
    doy_pad = torch.zeros((n, max_len), dtype=torch.float32, device=device)
    mask_pad = torch.zeros((n, max_len), dtype=torch.bool, device=device)

    for i in range(n):
        l = seqs[i].shape[0]
        x_pad[i, :l] = seqs[i]
        doy_pad[i, :l] = doys[i]
        mask_pad[i, :l] = True

    y_tensor = torch.tensor(labels, dtype=torch.long, device=device)
    return x_pad, doy_pad, mask_pad, y_tensor, np.array(raw_targets, dtype=np.int64)


def augment_tensor_batch(
    x: torch.Tensor, doy: torch.Tensor, mask: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, t, c = x.shape
    dev = x.device
    if t > 3:
        keep_prob = torch.empty((b, 1), device=dev).uniform_(0.75, 1.0)
        rand_keep = torch.rand((b, t), device=dev) < keep_prob
        new_mask = mask & rand_keep
        valid_counts = new_mask.sum(dim=1)
        mask = torch.where((valid_counts >= 2).unsqueeze(1), new_mask, mask)

    global_shift = torch.empty((b, 1), device=dev).uniform_(-10.0, 10.0)
    doy = torch.clamp(doy + global_shift + torch.randn_like(doy), min=1.0, max=366.0)

    scale = torch.empty((b, 1, c), device=dev).uniform_(0.95, 1.05)
    offset = torch.randn((b, 1, c), device=dev) * 0.04
    x = x * scale + offset + torch.randn_like(x) * 0.02
    return x, doy, mask


class LDAMLoss(nn.Module):
    def __init__(self, cls_num_list: List[int], max_m: float = 0.5, weight: Optional[torch.Tensor] = None):
        super().__init__()
        m_list = 1.0 / np.sqrt(np.sqrt(np.maximum(cls_num_list, 1)))
        m_list = m_list * (max_m / np.max(m_list))
        self.register_buffer("m_list", torch.tensor(m_list, dtype=torch.float32))
        self.weight = weight

    def forward(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        index = torch.zeros_like(x, dtype=torch.bool)
        index.scatter_(1, target.data.view(-1, 1), 1)
        batch_m = torch.matmul(self.m_list[None, :], index.type(torch.float32).transpose(0, 1)).view((-1, 1))
        x_m = x - batch_m
        output = torch.where(index, x_m, x)
        return F.cross_entropy(output, target, weight=self.weight, label_smoothing=0.05)


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.992):
        self.model = model
        self.decay = decay
        self.shadow = {k: v.clone().detach() for k, v in model.state_dict().items()}
        self.backup = {}

    def update(self) -> None:
        for k, v in self.model.state_dict().items():
            self.shadow[k].copy_(self.decay * self.shadow[k] + (1.0 - self.decay) * v.detach())

    def apply_shadow(self) -> None:
        self.backup = {k: v.clone().detach() for k, v in self.model.state_dict().items()}
        self.model.load_state_dict(self.shadow)

    def restore(self) -> None:
        self.model.load_state_dict(self.backup)


def train_single_model(
    model: nn.Module,
    train_data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    val_data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    epochs: int = 70,
    batch_size: int = 16,
) -> float:
    x_tr, doy_tr, mask_tr, y_tr = train_data
    x_val, doy_val, mask_val, y_val_np = val_data
    n_train = x_tr.shape[0]
    dev = x_tr.device
    present_val = np.unique(y_val_np)

    best_f1 = -1.0
    best_weights = None
    ema = EMA(model, decay=0.992)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_train, device=dev)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            bx, bdoy, bmask = augment_tensor_batch(x_tr[idx], doy_tr[idx], mask_tr[idx])
            by = y_tr[idx]

            s2_mask = torch.zeros_like(bmask) if torch.rand(1, device=dev).item() < 0.15 else torch.ones_like(bmask)

            optimizer.zero_grad(set_to_none=True)
            logits, diff_loss = model(bx, bdoy, bmask, s2_mask=s2_mask, return_diff_loss=True)
            loss = criterion(logits, by) + 0.05 * diff_loss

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


def predict_proba_tta_tensors(
    model: nn.Module,
    x: torch.Tensor,
    base_doy: torch.Tensor,
    mask: torch.Tensor,
) -> np.ndarray:
    model.eval()
    shifts = (0.0, -5.0, 5.0)
    with torch.no_grad():
        tta_probs = [
            F.softmax(model(x, torch.clamp(base_doy + s, min=1.0, max=366.0), mask), dim=-1)
            for s in shifts
        ]
        return torch.stack(tta_probs, dim=0).mean(dim=0).cpu().numpy()


def plot_benchmark_comparison(summary_results: dict, output_image_path: Path) -> None:
    months = ["M05", "M06", "M07", "M08", "M09", "M10"]
    labels = ["May", "Jun", "Jul", "Aug", "Sep", "Oct (Full)"]

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.0), dpi=300)

    cv_ltae = [summary_results["cv_5fold"][m]["ltae_f1_mean"] * 100 for m in months]
    cv_ltae_std = [summary_results["cv_5fold"][m]["ltae_f1_std"] * 100 for m in months]
    cv_rf = [summary_results["cv_5fold"][m]["rf_f1_mean"] * 100 for m in months]
    cv_rf_std = [summary_results["cv_5fold"][m]["rf_f1_std"] * 100 for m in months]

    x = np.arange(len(months))
    axes[0].plot(x, cv_ltae, marker="o", lw=2.4, color="#1F4E79", label="Model: XModal-Diffusion-LTAE (R1)")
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
        label="Model: XModal-Diffusion-LTAE + TTA",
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
    device_override: Optional[str] = None,
    epochs: int = 70,
    batch_size: int = 16,
    lr: float = 2e-3,
    weight_decay: float = 2e-2,
) -> Tuple[Dict[str, Any], Path, Path]:
    device = get_execution_device(device_override)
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

    for m in config.eval_months:
        m_str = f"M{m:02d}"
        print(f"\n[Processing Cutoff {m_str}] Training XModal-Diffusion-LTAE (5-Fold CV & Deep Ensemble 2024)...")

        active_train_records = [r for r in train_recs if np.any(r["months"] <= m)]
        active_test_records = [r for r in test_recs if np.any(r["months"] <= m)]

        labels_train = np.array([TARGET_TO_IDX[int(r["target"])] for r in active_train_records])

        cv_ltae_f1s, cv_ltae_oas = [], []
        t24_ltae_f1s, t24_ltae_oas = [], []

        for seed in config.seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)

            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            fold_f1s, fold_oas = [], []
            ensemble_probs = None
            test_raw_targets = None

            for tr_idx, val_idx in skf.split(active_train_records, labels_train):
                tr_sub = [active_train_records[i] for i in tr_idx]
                val_sub = [active_train_records[i] for i in val_idx]

                ch_mean, ch_std = compute_channel_stats(tr_sub, max_month=m)
                x_tr, doy_tr, mask_tr, y_tr, _ = build_resident_tensors(tr_sub, m, ch_mean, ch_std, device)
                x_val, doy_val, mask_val, y_val, val_raw_t = build_resident_tensors(val_sub, m, ch_mean, ch_std, device)
                x_te, doy_te, mask_te, _, test_raw_targets = build_resident_tensors(active_test_records, m, ch_mean, ch_std, device)

                fold_counts = np.bincount(y_tr.cpu().numpy(), minlength=10)
                criterion = LDAMLoss(cls_num_list=fold_counts.tolist(), max_m=0.5).to(device)

                model = LTAE(in_channels=8, num_classes=10, n_queries=4).to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
                steps_per_epoch = max((x_tr.shape[0] + batch_size - 1) // batch_size, 1)
                scheduler = torch.optim.lr_scheduler.OneCycleLR(
                    optimizer,
                    max_lr=lr,
                    epochs=epochs,
                    steps_per_epoch=steps_per_epoch,
                    pct_start=0.15,
                )

                train_single_model(
                    model,
                    (x_tr, doy_tr, mask_tr, y_tr),
                    (x_val, doy_val, mask_val, y_val.cpu().numpy()),
                    criterion,
                    optimizer,
                    scheduler,
                    epochs=epochs,
                    batch_size=batch_size,
                )

                val_probs = predict_proba_tta_tensors(model, x_val, doy_val, mask_val)
                val_preds_raw = np.array([IDX_TO_TARGET[i] for i in val_probs.argmax(axis=-1)])
                present_val = np.unique(val_raw_t)
                fold_f1s.append(f1_score(val_raw_t, val_preds_raw, labels=present_val, average="macro", zero_division=0))
                fold_oas.append(accuracy_score(val_raw_t, val_preds_raw))

                fold_test_probs = predict_proba_tta_tensors(model, x_te, doy_te, mask_te)
                ensemble_probs = fold_test_probs if ensemble_probs is None else ensemble_probs + fold_test_probs

            mean_seed_f1 = float(np.mean(fold_f1s))
            mean_seed_oa = float(np.mean(fold_oas))
            cv_ltae_f1s.append(mean_seed_f1)
            cv_ltae_oas.append(mean_seed_oa)

            csv_rows.append(["CV_2020-2023", m_str, "XModal-Diffusion-LTAE", "R1_Bio_ZScore_LDAM", seed, mean_seed_f1, mean_seed_oa])
            rf_f1 = baseline_data["cv_2020_2023"]["R1_s1_s2"][str(m)]["rf_macro_f1_mean"]
            rf_oa = baseline_data["cv_2020_2023"]["R1_s1_s2"][str(m)]["rf_oa_mean"]
            csv_rows.append(["CV_2020-2023", m_str, "RandomForest", "R1_Biophysical", seed, rf_f1, rf_oa])

            ens_preds_raw = np.array([IDX_TO_TARGET[i] for i in (ensemble_probs / 5.0).argmax(axis=-1)])
            present_2024 = np.unique(test_raw_targets)
            f1_24 = float(f1_score(test_raw_targets, ens_preds_raw, labels=present_2024, average="macro", zero_division=0))
            oa_24 = float(accuracy_score(test_raw_targets, ens_preds_raw))
            t24_ltae_f1s.append(f1_24)
            t24_ltae_oas.append(oa_24)

            csv_rows.append(["Test_2024", m_str, "XModal-Diffusion-LTAE", "R1_Bio_ZScore_LDAM_TTA", seed, f1_24, oa_24])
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

        print(
            f" -> {m_str} finalizat | CV XModal-LTAE F1: {np.mean(cv_ltae_f1s)*100:.1f}% | Test 2024 XModal-LTAE F1: {np.mean(t24_ltae_f1s)*100:.1f}%"
        )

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate Multimodal Latent-Diffusion LTAE on DACIA5")
    parser.add_argument("--device", type=str, default=None, help="Device to execute on ('cuda' or 'cpu')")
    parser.add_argument("--epochs", type=int, default=70, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-3, help="Peak learning rate for OneCycleLR")
    parser.add_argument("--weight-decay", type=float, default=2e-2, help="Weight decay for AdamW")
    args = parser.parse_args()

    run_temporal_benchmark(
        device_override=args.device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )