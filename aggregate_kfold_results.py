#!/usr/bin/env python3
import json
from pathlib import Path
from collections import defaultdict
import statistics

"""
Aggregate k-fold individual fold results into a single results JSON.

Structure expected:
  results/
    kfold_{sampling}_individual_fold_results/
      kfold_{sampling}_{model}_fold{1-5}_results.json

Output:
  kfold_{sampling}_results.json with aggregated metrics and model ranking
"""
def load_fold_result(filepath):
    """Load a single fold result JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)

def extract_metrics(result_dict):
    """
    Extract metrics from a result dict.
    Returns: (model_name, metrics_dict)
    """
    model = result_dict.get("model")
    metrics = result_dict.get("metrics", {})
    return model, metrics

def aggregate_kfold(results_dir, sampling_strategy, output_dir="."):
    """
    Aggregate results from all 5 folds for a given sampling strategy.
    
    Args:
        results_dir: Path to results directory
        sampling_strategy: e.g., "uniform", "popularity", "fullranking"
        output_dir: Where to write the aggregated JSON
    
    Returns:
        Path to the output file
    """
    
    # Build the expected folder name
    fold_folder = f"kfold_{sampling_strategy}_individual_fold_results"
    fold_path = Path(results_dir) / fold_folder
    
    if not fold_path.exists():
        raise FileNotFoundError(f"Fold folder not found: {fold_path}")
    
    # Collect results by model
    model_metrics = defaultdict(lambda: defaultdict(list))
    
    # Expected pattern: kfold_{sampling}_{model}_fold{1-5}_results.json
    for fold_num in range(1, 6):
        # Find all model result files for this fold
        for json_file in fold_path.glob(f"*kfold_{sampling_strategy}_*_fold{fold_num}_results.json"):
            try:
                result = load_fold_result(json_file)
                model, metrics = extract_metrics(result)
                
                # Store metrics for this fold
                for metric_name, metric_value in metrics.items():
                    model_metrics[model][metric_name].append(metric_value)
                
            except Exception as e:
                print(f"Warning: Could not parse {json_file}: {e}")
    
    # Compute mean metrics for each model
    aggregated = {}
    for model in sorted(model_metrics.keys()):
        mean_metrics = {}
        for metric_name, values in model_metrics[model].items():
            if values:
                mean_metrics[metric_name] = round(statistics.mean(values), 4)
        
        aggregated[model] = {
            "model": model,
            "metrics": mean_metrics
        }
    
    # Compute model ranking by mean NDCG@10
    models_by_ndcg = []
    for model, data in aggregated.items():
        ndcg_value = data["metrics"].get("ndcg@10", 0)
        models_by_ndcg.append((model, ndcg_value))
    
    # Sort by NDCG descending (highest first)
    models_by_ndcg.sort(key=lambda x: x[1], reverse=True)
    ranking = [model for model, _ in models_by_ndcg]
    
    # Build output structure
    output_data = {
        "models": {},
        "model_ranking": {
            "by_mean_ndcg@10": ranking
        }
    }
    
    # Add each model's metrics
    for model in sorted(aggregated.keys()):
        output_data["models"][model] = aggregated[model]["metrics"]
    
    # Write aggregated results
    output_filename = f"kfold_{sampling_strategy}_results.json"
    output_filepath = Path(output_dir) / output_filename
    
    with open(output_filepath, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"[OK] Aggregated results written to {output_filepath}")
    print(f"  Models: {', '.join(sorted(aggregated.keys()))}")
    print(f"  Ranking (by NDCG@10): {' > '.join(ranking)}")
    
    return output_filepath
 
def main():
    """
    Main entry point. Looks for results/ directory and aggregates all sampling strategies.
    """
    results_dir = Path("results_uni100_eval")
    output_dir = Path(".")
    
    if not results_dir.exists():
        print(f"Error: {results_dir} directory not found")
        return
    
    # Find all unique sampling strategies by looking at folder names
    sampling_strategies = set()
    for item in results_dir.iterdir():
        if item.is_dir() and "individual_fold_results" in item.name:
            # Extract sampling strategy from folder name
            # Pattern: kfold_{sampling}_individual_fold_results
            parts = item.name.replace("kfold_", "").replace("_individual_fold_results", "")
            sampling_strategies.add(parts)
    
    if not sampling_strategies:
        print("No k-fold result folders found. Expected pattern: kfold_{sampling}_individual_fold_results/")
        return
    
    print(f"Found sampling strategies: {', '.join(sorted(sampling_strategies))}\n")
    
    for strategy in sorted(sampling_strategies):
        try:
            aggregate_kfold(results_dir, strategy, output_dir)
        except Exception as e:
            print(f"[ERROR] Error aggregating {strategy}: {e}")
        print()
 
if __name__ == "__main__":
    main()