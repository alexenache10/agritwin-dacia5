import argparse
from src.models.train_temporal import run_temporal_benchmark
from src.utils.config import config

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full CP3 benchmark: DL vs Random Forest")
    parser.add_argument("--device", type=str, default=None, help="Override execution device ('cuda' or 'cpu')")
    parser.add_argument("--epochs", type=int, default=70, help="Epoch count")
    args = parser.parse_args()

    print("Starting Benchmark: Temporal Attention Model (L-TAE) vs. Baseline (Random Forest)...")
    summary, csv_out, fig_out = run_temporal_benchmark(device_override=args.device, epochs=args.epochs)

    print("\n" + "=" * 92)
    print("BENCHMARK COMPARISON: L-TAE (Deep Learning) vs. Random Forest (Baseline)")
    print("=" * 92)
    print(f"{'Cutoff':<8} | {'CV 5-Fold: L-TAE (F1)':<22} | {'CV 5-Fold: RF (F1)':<20} | {'Test 2024: L-TAE (F1)':<22} | {'Test 2024: RF (F1)':<20}")
    print("-" * 92)

    for m in [f"M{i:02d}" for i in config.eval_months]:
        cv_l = f"{summary['cv_5fold'][m]['ltae_f1_mean']*100:5.1f}% ± {summary['cv_5fold'][m]['ltae_f1_std']*100:3.1f}%"
        cv_r = f"{summary['cv_5fold'][m]['rf_f1_mean']*100:5.1f}% ± {summary['cv_5fold'][m]['rf_f1_std']*100:3.1f}%"
        t_l = f"{summary['test_2024'][m]['ltae_f1_mean']*100:5.1f}% ± {summary['test_2024'][m]['ltae_f1_std']*100:3.1f}%"
        t_r = f"{summary['test_2024'][m]['rf_f1_mean']*100:5.1f}% ± {summary['test_2024'][m]['rf_f1_std']*100:3.1f}%"
        print(f"{m:<8} | {cv_l:<22} | {cv_r:<20} | {t_l:<22} | {t_r:<20}")

    print("=" * 92)
    print(f"Artifacts successfully generated:\n - CSV export: {csv_out}\n - Comparison plot: {fig_out}")