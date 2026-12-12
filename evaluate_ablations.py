import argparse

from src.models.ablation_eval import ABLATION_SPECS, run_ablation_and_loyo_suite

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run multimodal ablation study and LOYO evaluation on DACIA5")
    parser.add_argument("--device", type=str, default=None, help="Override execution device ('cuda' or 'cpu')")
    parser.add_argument("--epochs", type=int, default=70, help="Training epochs per fold")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size")
    parser.add_argument("--ablation-months", type=int, nargs="+", default=[5, 7, 8, 10], help="Cutoffs for ablation")
    parser.add_argument("--loyo-months", type=int, nargs="+", default=[5, 10], help="Cutoffs for LOYO evaluation")
    parser.add_argument("--loyo-folds", type=int, default=5, help="Internal ensemble folds per LOYO split")
    args = parser.parse_args()

    print("Starting Multimodal Ablation & Unseen-Year (LOYO) Evaluation...")
    results, csv_out, fig_out, cm_out = run_ablation_and_loyo_suite(
        ablation_months=tuple(args.ablation_months),
        loyo_months=tuple(args.loyo_months),
        device_override=args.device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        loyo_folds=args.loyo_folds,
    )

    m_keys = [f"M{m:02d}" for m in args.ablation_months]
    print("\n" + "=" * 96)
    print("ABLATION SUMMARY — OUT-OF-YEAR TEST 2024 (MACRO-F1 %)")
    print("=" * 96)
    header = f"{'Variant':<24} | " + " | ".join([f"{mk:<15}" for mk in m_keys])
    print(header)
    print("-" * 96)
    for spec in ABLATION_SPECS:
        vals = [
            f"{results['ablation_2024'][spec.name][mk]['test_2024_f1_mean']*100:5.1f}% ± {results['ablation_2024'][spec.name][mk]['test_2024_f1_std']*100:3.1f}%"
            for mk in m_keys
        ]
        print(f"{spec.label:<24} | " + " | ".join([f"{v:<15}" for v in vals]))

    print("\n" + "=" * 96)
    print("LOYO SUMMARY (2020-2023 HELD-OUT YEARS) — L-TAE vs. RANDOM FOREST (MACRO-F1 %)")
    print("=" * 96)
    for mk, block in results["loyo_unseen_years"].items():
        print(f"Cutoff {mk} -> Mean LOYO L-TAE: {block['ltae_loyo_f1_mean']*100:5.1f}% | Mean LOYO RF: {block['rf_loyo_f1_mean']*100:5.1f}%")
        for yr, metrics in block["per_year"].items():
            print(
                f"   Year {yr} (n={metrics['n_parcels']:3d}): "
                f"L-TAE {metrics['ltae_f1_mean']*100:5.1f}% ± {metrics['ltae_f1_std']*100:3.1f}% | "
                f"RF {metrics['rf_f1_mean']*100:5.1f}% ± {metrics['rf_f1_std']*100:3.1f}%"
            )

    if results.get("m08_error_analysis"):
        print("\nTop M08 (2024) Confusion Pairs:")
        for c in results["m08_error_analysis"]["top_confusions"][:5]:
            print(f"   True: {c['true_name']} ({c['true_code']}) -> Pred: {c['pred_name']} ({c['pred_code']}) | n={c['count']}")

    print("=" * 96)
    print(f"Artifacts generated:\n - CSV: {csv_out}\n - JSON: docs/ablation_metrics.json\n - Composite figure: {fig_out}\n - M08 confusion matrix: {cm_out}")