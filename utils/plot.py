"""
Plotting utilities for ANN benchmark results.
"""
import matplotlib.pyplot as plt
import numpy as np
import json
import os
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Any


def load_results(raw_dir: str = 'raw') -> List[Dict[str, Any]]:
    """
    Load all results from results directory.

    Args:
        raw_dir: Path to raw results directory (JSON files)

    Returns:
        List of result dictionaries
    """
    results = []
    results_path = Path(raw_dir)

    if not results_path.exists():
        print(f"Results directory {raw_dir} not found!")
        return results

    for file in sorted(results_path.glob('*.json')):
        try:
            with open(file, 'r') as f:
                data = json.load(f)
                results.append(data)
        except Exception as e:
            print(f"Error loading {file}: {e}")

    return results


def plot_recall_qps(results: List[Dict[str, Any]], output_dir: str = 'figures',
                   dataset_filter: str = None):
    """
    Plot recall vs QPS.

    Args:
        results: List of result dictionaries
        output_dir: Directory to save plot
        dataset_filter: Filter by dataset name (optional)
    """
    if dataset_filter:
        results = [r for r in results if dataset_filter in r['dataset_name']]

    if not results:
        print(f"No results found for dataset: {dataset_filter}")
        return

    # Group by dataset
    datasets = sorted(set(r['dataset_name'] for r in results))

    for dataset in datasets:
        dataset_results = [r for r in results if r['dataset_name'] == dataset]

        fig, ax = plt.subplots(figsize=(10, 6))

        # Group by algorithm (algorithm_name now contains algo_key, e.g., faiss-ivfflat, cuvs-cagra)
        algo_groups = {}
        for r in dataset_results:
            algo_name = r['algorithm_name']
            if algo_name not in algo_groups:
                algo_groups[algo_name] = []
            algo_groups[algo_name].append(r)

        # Plot each algorithm
        colors = plt.cm.tab10(np.linspace(0, 1, len(algo_groups)))
        markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p']

        for (algo, points), color, marker in zip(algo_groups.items(), colors, markers):
            recalls = [p['recall'] for p in points]
            qps = [p['qps'] for p in points]

            # Sort by recall
            sorted_points = sorted(zip(recalls, qps), key=lambda x: x[0])
            recalls, qps = zip(*sorted_points) if sorted_points else ([], [])

            ax.scatter(recalls, qps, label=algo, color=color, marker=marker, s=100, alpha=0.8)
            ax.plot(recalls, qps, color=color, alpha=0.3, linewidth=1)

        ax.set_xlabel('Recall@10')
        ax.set_ylabel('QPS (Queries per Second)')
        ax.set_title(f'Recall vs QPS - {dataset}')
        ax.set_xlim(0.8, 1.01)
        # ax.set_xscale('logit')
        # ax.set_yscale('log')
        ax.legend()
        ax.grid(True, alpha=0.3)

        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f'{dataset}_recall_qps.png')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        print(f"  Saved {output_path}")


def plot_recall_latency(results: List[Dict[str, Any]], output_dir: str = 'figures',
                        dataset_filter: str = None):
    """
    Plot recall vs Latency.

    Args:
        results: List of result dictionaries
        output_dir: Directory to save plot
        dataset_filter: Filter by dataset name (optional)
    """
    if dataset_filter:
        results = [r for r in results if dataset_filter in r['dataset_name']]

    if not results:
        print(f"No results found for dataset: {dataset_filter}")
        return

    datasets = sorted(set(r['dataset_name'] for r in results))

    for dataset in datasets:
        dataset_results = [r for r in results if r['dataset_name'] == dataset]

        fig, ax = plt.subplots(figsize=(10, 6))

        # Group by algorithm (algorithm_name now contains algo_key, e.g., faiss-ivfflat, cuvs-cagra)
        algo_groups = {}
        for r in dataset_results:
            algo_name = r['algorithm_name']
            if algo_name not in algo_groups:
                algo_groups[algo_name] = []
            algo_groups[algo_name].append(r)

        colors = plt.cm.tab10(np.linspace(0, 1, len(algo_groups)))
        markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p']

        for (algo, points), color, marker in zip(algo_groups.items(), colors, markers):
            recalls = [p['recall'] for p in points]
            latencies = [p['latency_ms'] for p in points]

            # Sort by recall
            sorted_points = sorted(zip(recalls, latencies), key=lambda x: x[0])
            recalls, latencies = zip(*sorted_points) if sorted_points else ([], [])

            ax.scatter(recalls, latencies, label=algo, color=color, marker=marker, s=100, alpha=0.8)
            ax.plot(recalls, latencies, color=color, alpha=0.3, linewidth=1)

        ax.set_xlabel('Recall@10')
        ax.set_ylabel('Latency (ms)')
        ax.set_title(f'Recall vs Latency - {dataset}')
        # ax.set_xscale('logit')
        # ax.set_yscale('log')
        ax.legend()
        ax.grid(True, alpha=0.3)

        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f'{dataset}_recall_latency.png')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        print(f"  Saved {output_path}")


def plot_all(results: List[Dict[str, Any]], output_dir: str = 'figures'):
    """
    Generate all plots for benchmark results.

    Args:
        results: List of result dictionaries
        output_dir: Directory to save plots
    """
    if not results:
        print("No results found!")
        return

    print(f"Generating plots for {len(results)} results...")

    datasets = sorted(set(r['dataset_name'] for r in results))
    print(f"Datasets: {datasets}")

    for dataset in datasets:
        print(f"\n  {dataset}:")
        plot_recall_qps(results, output_dir, dataset)
        plot_recall_latency(results, output_dir, dataset)

    # Combined plot
    fig, ax = plt.subplots(figsize=(12, 8))

    # Group results by algorithm across all datasets (algorithm_name now contains algo_key)
    algo_groups = {}
    for r in results:
        algo_name = r['algorithm_name']
        if algo_name not in algo_groups:
            algo_groups[algo_name] = []
        algo_groups[algo_name].append(r)

    colors = plt.cm.tab10(np.linspace(0, 1, len(algo_groups)))
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h']

    for i, (algo, points) in enumerate(algo_groups.items()):
        color = plt.cm.tab10(i / len(algo_groups) if len(algo_groups) > 0 else 0)
        marker = markers[i % len(markers)]
        label = f"{algo}"
        recalls = [p['recall'] for p in points]
        qps = [p['qps'] for p in points]

        sorted_points = sorted(zip(recalls, qps), key=lambda x: x[0])
        recalls, qps = zip(*sorted_points) if sorted_points else ([], [])

        ax.scatter(recalls, qps, label=label, s=50, alpha=0.6, color=color, marker=marker)

        ax.set_xlabel('Recall@10')
        ax.set_ylabel('QPS (Queries per Second)')
        ax.set_title('Recall vs QPS - All Datasets')
        # ax.set_xscale('logit')
        # ax.set_yscale('log')
        ax.legend()
        ax.grid(True, alpha=0.3)

        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, 'all_datasets_recall_qps.png')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        print(f"\n  Saved combined plot: {output_path}")


if __name__ == '__main__':
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='Generate plots from ANN benchmark results'
    )
    parser.add_argument(
        '--raw-dir', '-r', type=str, default=None,
        help='Path to raw results directory (default: ./data/raw)'
    )
    parser.add_argument(
        '--output-dir', '-o', type=str, default=None,
        help='Path to output directory for plots (default: ./data/figures)'
    )
    parser.add_argument(
        '--script-dir', '-s', type=str, default=None,
        help='Path to script directory (for resolving relative paths)'
    )
    args = parser.parse_args()

    # Determine directories
    if args.script_dir:
        script_dir = Path(args.script_dir)
    else:
        script_dir = Path(__file__).parent

    if args.raw_dir:
        raw_dir = Path(args.raw_dir)
    else:
        # Default to ../data/raw from utils directory
        raw_dir = script_dir / '../data' / 'raw'

    if args.output_dir:
        figures_dir = Path(args.output_dir)
    else:
        # Default to ../data/figures from utils directory
        figures_dir = script_dir / '../data' / 'figures'

    print(f"Loading results from {raw_dir}...")
    results = load_results(str(raw_dir))
    print(f"Loaded {len(results)} results")

    plot_all(results, str(figures_dir))
