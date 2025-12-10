#!/usr/bin/env python
"""
Compare Pre-filtering vs Post-filtering vs Best IVFPQ vs Best IVFFlat

Analyzes:
- Pre-filtering: latency (mean, p50, p95, p99) - serves as ground truth
- Post-filtering: latency and recall@1, recall@5, recall@10, recall@20
- Best IVFPQ: best configuration by recall@10 from grid search
- Best IVFFlat: nprobe=55 configuration
"""

import json
import numpy as np
import os


def calculate_recall_at_k(ground_truth, predicted, k):
    """
    Calculate recall@k: proportion of ground truth top-k items found in predicted top-k
    """
    if len(ground_truth) == 0:
        return 0.0

    gt_top_k = set(ground_truth[:k])
    pred_top_k = set(predicted[:k])
    intersection = gt_top_k.intersection(pred_top_k)
    recall = len(intersection) / len(gt_top_k) if len(gt_top_k) > 0 else 0.0

    return recall


def main():
    print("=" * 80)
    print("PRE-FILTERING vs POST-FILTERING vs BEST IVFPQ vs BEST IVFFLAT")
    print("=" * 80)

    # Load query specifications
    print("\nLoading data files...")

    query_specs = None
    if os.path.exists('query_specifications_filtered.json'):
        with open('query_specifications_filtered.json', 'r') as f:
            query_specs = json.load(f)
        print(f"✓ Loaded {len(query_specs)} queries from query_specifications_filtered.json")
    else:
        print("⚠ query_specifications_filtered.json not found")

    # Load IVF-PQ grid results (for best by recall@10)
    grid_results = None
    best_ivfpq = None
    if os.path.exists('hybrid_search_grid_results.json'):
        with open('hybrid_search_grid_results.json', 'r') as f:
            grid_results = json.load(f)
        best_ivfpq = grid_results.get('best_by_recall')
        print(f"✓ Loaded IVF-PQ grid results - Best by Recall@10 found")
    else:
        print("⚠ hybrid_search_grid_results.json not found")

    # Load IVFFlat nprobe sweep results (for nprobe=55)
    ivfflat_results = None
    best_ivfflat = None
    if os.path.exists('hybrid_search_ivfflat_nprobe_sweep.json'):
        with open('hybrid_search_ivfflat_nprobe_sweep.json', 'r') as f:
            ivfflat_results = json.load(f)
        for result in ivfflat_results.get('results', []):
            if result.get('nprobe') == 55:
                best_ivfflat = result
                break
        print(f"✓ Loaded IVFFlat results - nprobe=55 found")
    else:
        print("⚠ hybrid_search_ivfflat_nprobe_sweep.json not found")

    if query_specs is None:
        print("\n❌ No query data found. Run the search methods first.")
        return

    # Extract pre-filtering and post-filtering metrics
    pre_filter_latencies = []
    post_filter_latencies = []
    post_recall_1, post_recall_5, post_recall_10, post_recall_20 = [], [], [], []

    for query_spec in query_specs:
        ground_truth = query_spec.get('ground_truth', [])

        if 'pre_filter_latency_ms' in query_spec:
            pre_filter_latencies.append(query_spec['pre_filter_latency_ms'])

        if 'post_filter_latency_ms' in query_spec:
            post_filter_latencies.append(query_spec['post_filter_latency_ms'])
            post_filter_results = query_spec.get('post_filter_top_20', [])
            if len(ground_truth) > 0 and len(post_filter_results) > 0:
                post_recall_1.append(calculate_recall_at_k(ground_truth, post_filter_results, 1))
                post_recall_5.append(calculate_recall_at_k(ground_truth, post_filter_results, 5))
                post_recall_10.append(calculate_recall_at_k(ground_truth, post_filter_results, 10))
                post_recall_20.append(calculate_recall_at_k(ground_truth, post_filter_results, 20))

    # ========================================
    # COMPARISON SUMMARY
    # ========================================
    print("\n" + "=" * 80)
    print("COMPARISON SUMMARY")
    print("=" * 80)

    # Latency comparison table
    print("\n┌───────────────────────────────┬──────────┬──────────┬──────────┬──────────┐")
    print("│ Method                        │ Mean(ms) │ P50(ms)  │ P95(ms)  │ P99(ms)  │")
    print("├───────────────────────────────┼──────────┼──────────┼──────────┼──────────┤")

    if len(pre_filter_latencies) > 0:
        print(f"│ Pre-filtering                 │ {np.mean(pre_filter_latencies):8.2f} │ {np.percentile(pre_filter_latencies, 50):8.2f} │ {np.percentile(pre_filter_latencies, 95):8.2f} │ {np.percentile(pre_filter_latencies, 99):8.2f} │")

    if len(post_filter_latencies) > 0:
        print(f"│ Post-filtering                │ {np.mean(post_filter_latencies):8.2f} │ {np.percentile(post_filter_latencies, 50):8.2f} │ {np.percentile(post_filter_latencies, 95):8.2f} │ {np.percentile(post_filter_latencies, 99):8.2f} │")

    if best_ivfpq:
        lat = best_ivfpq['latency_ms']
        print(f"│ Best IVFPQ (by Recall@10)     │ {lat['mean']:8.2f} │ {lat['p50']:8.2f} │ {lat['p95']:8.2f} │ {lat['p99']:8.2f} │")

    if best_ivfflat:
        lat = best_ivfflat['latency_ms']
        print(f"│ Best IVFFlat (nprobe=55)      │ {lat['mean']:8.2f} │ {lat['p50']:8.2f} │ {lat['p95']:8.2f} │ {lat['p99']:8.2f} │")

    print("└───────────────────────────────┴──────────┴──────────┴──────────┴──────────┘")

    # Recall comparison table
    print("\n┌───────────────────────────────┬──────────┬──────────┬──────────┬──────────┐")
    print("│ Method                        │ Recall@1 │ Recall@5 │ Recall@10│ Recall@20│")
    print("├───────────────────────────────┼──────────┼──────────┼──────────┼──────────┤")
    print("│ Pre-filtering                 │   1.0000 │   1.0000 │   1.0000 │   1.0000 │  (Ground Truth)")

    if len(post_recall_1) > 0:
        print(f"│ Post-filtering                │   {np.mean(post_recall_1):.4f} │   {np.mean(post_recall_5):.4f} │   {np.mean(post_recall_10):.4f} │   {np.mean(post_recall_20):.4f} │")

    if best_ivfpq:
        rec = best_ivfpq['recall']
        print(f"│ Best IVFPQ (by Recall@10)     │   {rec['recall_at_1']:.4f} │   {rec['recall_at_5']:.4f} │   {rec['recall_at_10']:.4f} │   {rec['recall_at_20']:.4f} │")

    if best_ivfflat:
        rec = best_ivfflat['recall']
        print(f"│ Best IVFFlat (nprobe=55)      │   {rec['recall_at_1']:.4f} │   {rec['recall_at_5']:.4f} │   {rec['recall_at_10']:.4f} │   {rec['recall_at_20']:.4f} │")

    print("└───────────────────────────────┴──────────┴──────────┴──────────┴──────────┘")

    # ========================================
    # METHOD CONFIGURATIONS
    # ========================================
    print("\n" + "=" * 80)
    print("METHOD CONFIGURATIONS")
    print("=" * 80)

    if best_ivfpq:
        print("\nBest IVFPQ (by Recall@10):")
        print(f"  Index Type: IVF-PQ (Product Quantization)")
        print(f"  Parameters:")
        print(f"    - nlist: {best_ivfpq['nlist']}")
        print(f"    - nprobe: {best_ivfpq['nprobe']}")
        print(f"    - m (subquantizers): {best_ivfpq['m']}")
        print(f"    - nbits: {best_ivfpq['nbits']}")
        print(f"    - search_k: {best_ivfpq['search_k']}")
        print(f"  Performance:")
        print(f"    - Recall@10: {best_ivfpq['recall']['recall_at_10']:.4f} ({best_ivfpq['recall']['recall_at_10']*100:.2f}%)")
        print(f"    - Mean Latency: {best_ivfpq['latency_ms']['mean']:.2f} ms")
        print(f"    - Index Size: {best_ivfpq['index_size_mb']:.2f} MB")
        print(f"    - Cluster Skip Rate: {best_ivfpq['cluster_filtering']['skip_rate']:.2f}%")

    if best_ivfflat:
        print("\nBest IVFFlat (nprobe=55):")
        print(f"  Index Type: IVFFlat (no quantization)")
        print(f"  Parameters:")
        print(f"    - nlist: {best_ivfflat['nlist']}")
        print(f"    - nprobe: {best_ivfflat['nprobe']}")
        print(f"    - search_k: {best_ivfflat['search_k']}")
        print(f"  Performance:")
        print(f"    - Recall@10: {best_ivfflat['recall']['recall_at_10']:.4f} ({best_ivfflat['recall']['recall_at_10']*100:.2f}%)")
        print(f"    - Mean Latency: {best_ivfflat['latency_ms']['mean']:.2f} ms")
        if ivfflat_results:
            print(f"    - Index Size: {ivfflat_results.get('index_info', {}).get('index_size_mb', 0):.2f} MB")
        print(f"    - Cluster Skip Rate: {best_ivfflat['cluster_filtering']['skip_rate']:.2f}%")

    # Speedup analysis
    print("\n" + "-" * 80)
    print("SPEEDUP vs PRE-FILTERING")
    print("-" * 80)
    if len(pre_filter_latencies) > 0:
        pre_mean = np.mean(pre_filter_latencies)

        if len(post_filter_latencies) > 0:
            speedup = pre_mean / np.mean(post_filter_latencies)
            print(f"  Post-filtering:           {speedup:.2f}x faster")

        if best_ivfpq:
            speedup = pre_mean / best_ivfpq['latency_ms']['mean']
            print(f"  Best IVFPQ (by Recall@10): {speedup:.2f}x faster")

        if best_ivfflat:
            speedup = pre_mean / best_ivfflat['latency_ms']['mean']
            print(f"  Best IVFFlat (nprobe=55):  {speedup:.2f}x faster")

    # ========================================
    # SAVE RESULTS
    # ========================================
    print("\n" + "=" * 80)
    print("SAVING RESULTS")
    print("=" * 80)

    def safe_stats(arr):
        if len(arr) == 0:
            return {'mean': None, 'p50': None, 'p95': None, 'p99': None}
        return {
            'mean': float(np.mean(arr)),
            'p50': float(np.percentile(arr, 50)),
            'p95': float(np.percentile(arr, 95)),
            'p99': float(np.percentile(arr, 99))
        }

    results = {
        'pre_filtering': {
            'num_queries': len(pre_filter_latencies),
            'latency_ms': safe_stats(pre_filter_latencies),
            'recall': {'recall_at_1': 1.0, 'recall_at_5': 1.0, 'recall_at_10': 1.0, 'recall_at_20': 1.0}
        },
        'post_filtering': {
            'num_queries': len(post_filter_latencies),
            'latency_ms': safe_stats(post_filter_latencies),
            'recall': {
                'recall_at_1': float(np.mean(post_recall_1)) if post_recall_1 else None,
                'recall_at_5': float(np.mean(post_recall_5)) if post_recall_5 else None,
                'recall_at_10': float(np.mean(post_recall_10)) if post_recall_10 else None,
                'recall_at_20': float(np.mean(post_recall_20)) if post_recall_20 else None
            }
        }
    }

    if best_ivfpq:
        results['best_ivfpq'] = {
            'parameters': {
                'index_type': 'IVF-PQ (Product Quantization)',
                'nlist': best_ivfpq['nlist'],
                'nprobe': best_ivfpq['nprobe'],
                'm': best_ivfpq['m'],
                'nbits': best_ivfpq['nbits'],
                'search_k': best_ivfpq['search_k']
            },
            'latency_ms': best_ivfpq['latency_ms'],
            'recall': best_ivfpq['recall'],
            'cluster_filtering': best_ivfpq['cluster_filtering'],
            'index_size_mb': best_ivfpq['index_size_mb']
        }

    if best_ivfflat:
        results['best_ivfflat'] = {
            'parameters': {
                'index_type': 'IVFFlat (no quantization)',
                'nlist': best_ivfflat['nlist'],
                'nprobe': best_ivfflat['nprobe'],
                'search_k': best_ivfflat['search_k']
            },
            'latency_ms': best_ivfflat['latency_ms'],
            'recall': best_ivfflat['recall'],
            'cluster_filtering': best_ivfflat['cluster_filtering'],
            'index_size_mb': ivfflat_results.get('index_info', {}).get('index_size_mb', 0) if ivfflat_results else 0
        }

    output_file = 'filtering_comparison.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"✓ Saved comparison results to: {output_file}")

    print("\n" + "=" * 80)
    print("COMPARISON COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
