#!/usr/bin/env python
"""
Plot IVFFlat Hybrid Search Grid Results

Creates a single image with 3 subplots for Recall@10:
- Grouped by nlist
- Grouped by nprobe
- Grouped by search_k
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

def main():
    # Load results
    with open('hybrid_search_ivfflat_grid_results.json', 'r') as f:
        data = json.load(f)

    results = data['results']

    # Create figure with 3 subplots (3 rows, 1 column)
    fig, axes = plt.subplots(3, 1, figsize=(8, 15))
    fig.suptitle('IVFFlat Hybrid Search: Latency vs Recall@10', fontsize=16, fontweight='bold')

    # =========================================================================
    # Plot 1: Grouped by nlist
    # =========================================================================
    results_by_nlist = defaultdict(list)
    for r in results:
        results_by_nlist[r['nlist']].append(r)
    for nlist in results_by_nlist:
        results_by_nlist[nlist].sort(key=lambda x: x['latency_ms']['mean'])

    colors_nlist = {50: '#e41a1c', 100: '#377eb8', 200: '#4daf4a', 500: '#984ea3'}
    markers_nlist = {50: 'o', 100: 's', 200: '^', 500: 'D'}

    ax1 = axes[0]
    for nlist in sorted(results_by_nlist.keys()):
        latencies = [r['latency_ms']['mean'] for r in results_by_nlist[nlist]]
        recalls = [r['recall']['recall_at_10'] * 100 for r in results_by_nlist[nlist]]
        ax1.plot(latencies, recalls,
                color=colors_nlist[nlist],
                marker=markers_nlist[nlist],
                markersize=7,
                linewidth=1.5,
                label=f'nlist={nlist}',
                alpha=0.8)

    ax1.set_xlabel('Mean Latency (ms)', fontsize=12)
    ax1.set_ylabel('Recall@10 (%)', fontsize=12)
    ax1.set_title('Grouped by nlist', fontsize=13, fontweight='bold')
    ax1.legend(loc='lower right', fontsize=10)
    ax1.grid(True, alpha=0.3)

    # =========================================================================
    # Plot 2: Grouped by nprobe
    # =========================================================================
    results_by_nprobe = defaultdict(list)
    for r in results:
        results_by_nprobe[r['nprobe']].append(r)
    for nprobe in results_by_nprobe:
        results_by_nprobe[nprobe].sort(key=lambda x: x['latency_ms']['mean'])

    colors_nprobe = {5: '#e41a1c', 10: '#377eb8', 20: '#4daf4a', 50: '#984ea3', 100: '#ff7f00'}
    markers_nprobe = {5: 'o', 10: 's', 20: '^', 50: 'D', 100: 'v'}

    ax2 = axes[1]
    for nprobe in sorted(results_by_nprobe.keys()):
        latencies = [r['latency_ms']['mean'] for r in results_by_nprobe[nprobe]]
        recalls = [r['recall']['recall_at_10'] * 100 for r in results_by_nprobe[nprobe]]
        ax2.plot(latencies, recalls,
                color=colors_nprobe[nprobe],
                marker=markers_nprobe[nprobe],
                markersize=7,
                linewidth=1.5,
                label=f'nprobe={nprobe}',
                alpha=0.8)

    ax2.set_xlabel('Mean Latency (ms)', fontsize=12)
    ax2.set_ylabel('Recall@10 (%)', fontsize=12)
    ax2.set_title('Grouped by nprobe', fontsize=13, fontweight='bold')
    ax2.legend(loc='lower right', fontsize=10)
    ax2.grid(True, alpha=0.3)

    # =========================================================================
    # Plot 3: Grouped by search_k
    # =========================================================================
    results_by_search_k = defaultdict(list)
    for r in results:
        results_by_search_k[r['search_k']].append(r)
    for sk in results_by_search_k:
        results_by_search_k[sk].sort(key=lambda x: x['latency_ms']['mean'])

    colors_sk = {500: '#e41a1c', 1000: '#377eb8', 2000: '#4daf4a'}
    markers_sk = {500: 'o', 1000: 's', 2000: '^'}

    ax3 = axes[2]
    for search_k in sorted(results_by_search_k.keys()):
        latencies = [r['latency_ms']['mean'] for r in results_by_search_k[search_k]]
        recalls = [r['recall']['recall_at_10'] * 100 for r in results_by_search_k[search_k]]
        ax3.plot(latencies, recalls,
                color=colors_sk[search_k],
                marker=markers_sk[search_k],
                markersize=7,
                linewidth=1.5,
                label=f'search_k={search_k}',
                alpha=0.8)

    ax3.set_xlabel('Mean Latency (ms)', fontsize=12)
    ax3.set_ylabel('Recall@10 (%)', fontsize=12)
    ax3.set_title('Grouped by search_k', fontsize=13, fontweight='bold')
    ax3.legend(loc='lower right', fontsize=10)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('hybrid_search_ivfflat_grid_recall10_plot.png', dpi=150, bbox_inches='tight')
    print("✓ Saved plot to: hybrid_search_ivfflat_grid_recall10_plot.png")

    # Print summary table
    print("\n" + "=" * 90)
    print("RESULTS SUMMARY (sorted by Recall@10)")
    print("=" * 90)
    print(f"{'nlist':>6} {'nprobe':>7} {'search_k':>9} {'Latency':>10} {'R@10':>8}")
    print("-" * 50)

    all_results = sorted(results, key=lambda x: x['recall']['recall_at_10'], reverse=True)
    for r in all_results[:15]:  # Top 15
        print(f"{r['nlist']:>6} {r['nprobe']:>7} {r['search_k']:>9} "
              f"{r['latency_ms']['mean']:>8.2f}ms "
              f"{r['recall']['recall_at_10']*100:>7.1f}%")

    plt.show()


if __name__ == "__main__":
    main()
