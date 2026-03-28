import json
import glob
import statistics
from pathlib import Path


def merge():
    merged = {
        "protocol": "true_kfold_fullranking",
        "dataset": "ml-1m",
        "k": 5,
        "evaluation_mode": "full",
        "seed": 42,
        "models": {}
    }

    files = sorted(glob.glob("results/true_kfold_*_fold*_results.json"))

    if not files:
        print("No result files found. Make sure all jobs completed.")
        return

    print(f"Found {len(files)} result files:")
    for f in files:
        print(f"  {f}")

    for filepath in files:
        with open(filepath) as f:
            data = json.load(f)

        model_name = data["model"]
        fold = data["fold"]
        metrics = data["metrics"]

        if model_name not in merged["models"]:
            merged["models"][model_name] = {"folds": []}

        merged["models"][model_name]["folds"].append({
            "fold": fold,
            "metrics": metrics
        })

    # Compute mean and std across folds per model
    metric_names = ["recall@10", "ndcg@10", "hit@10"]
    for model_name, model_data in merged["models"].items():
        # Sort by fold id
        model_data["folds"].sort(key=lambda x: x["fold"])

        mean = {}
        std = {}
        for metric in metric_names:
            values = [fold["metrics"][metric] for fold in model_data["folds"]]
            mean[metric] = round(statistics.mean(values), 4)
            std[metric] = round(statistics.stdev(values), 4) if len(values) > 1 else 0.0

        model_data["mean"] = mean
        model_data["std"] = std

    # Print summary table
    print(f"\n{'='*70}")
    print(f"{'TRUE K-FOLD FULL RANKING RESULTS (mean ± std)':^70}")
    print(f"{'='*70}")
    print(f"{'Model':<12} {'Recall@10':>18} {'NDCG@10':>18} {'Hit@10':>18}")
    print(f"{'-'*70}")
    for model, data in merged["models"].items():
        m = data["mean"]
        s = data["std"]
        print(
            f"{model:<12}"
            f"  {m['recall@10']:.4f} ± {s['recall@10']:.4f}"
            f"  {m['ndcg@10']:.4f} ± {s['ndcg@10']:.4f}"
            f"  {m['hit@10']:.4f} ± {s['hit@10']:.4f}"
        )
    print(f"{'='*70}")

    # Model ranking by mean NDCG@10
    merged["model_ranking"] = {
        "by_mean_ndcg@10": sorted(
            merged["models"].keys(),
            key=lambda m: merged["models"][m]["mean"]["ndcg@10"],
            reverse=True
        )
    }

    output_path = "results/true_kfold_fullranking_results.json"
    with open(output_path, "w") as f:
        json.dump(merged, f, indent=2)
    print(f"\nMerged results saved to {output_path}")


if __name__ == "__main__":
    merge()