#!/usr/bin/env python
"""
Hybrid Search Parameter Grid Search

Evaluates different combinations of:
- nlist: Number of IVF clusters (partitions)
- nprobe: Number of clusters searched per query
- m (PQ code size): Number of PQ subvectors (compressed size = m bytes per vector)

Measures:
- Latency (mean, p50, p95, p99)
- Recall@1, @5, @10, @20
- Index training time
- Index memory usage

Usage:
  python hybrid_search_grid.py              # Start from beginning
  python hybrid_search_grid.py --resume     # Resume from checkpoint
  python hybrid_search_grid.py --start 39   # Start from iteration 39 (0-indexed: 38)
"""

import pickle
import json
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
import faiss
import time
from typing import Optional, List, Dict, Set
from collections import defaultdict
from tqdm import tqdm
from itertools import product
import os
import argparse

# Checkpoint file for resume functionality
CHECKPOINT_FILE = 'hybrid_search_grid_checkpoint.json'

# ============================================================================
# PARAMETER GRID
# ============================================================================

# Number of IVF clusters (nlist)
# More clusters = finer partitioning, potentially better recall but more training time
NLIST_VALUES = [50, 100, 200, 500]

# Clusters searched per query (nprobe)
# Higher = better recall but slower search
NPROBE_VALUES = [5, 10, 20, 50, 100]

# PQ code size (m = number of subvectors)
# Compressed vector size = m bytes (with nbits=8)
# Higher m = better precision but more memory
# Note: dimension must be divisible by m
M_VALUES = [8, 16, 32]

# Fixed parameters
NBITS = 8           # Bits per subvector (standard)
TOP_K = 20          # Final results to return
SEARCH_K = 1000     # Candidates to retrieve before filtering (same as post-filtering)

# ============================================================================
# Helper Classes (same as hybrid_search.py)
# ============================================================================

class MetadataSynopsis:
    """Stores metadata summaries for each FAISS cluster."""

    def __init__(self):
        self.cluster_price_range: Dict[int, tuple] = {}
        self.cluster_rating_range: Dict[int, tuple] = {}
        self.cluster_rating_number_range: Dict[int, tuple] = {}
        self.cluster_categories: Dict[int, Set[str]] = {}
        self.cluster_indices: Dict[int, List[int]] = {}

    def build(self, assignments: np.ndarray, products: List[dict]):
        cluster_prices = defaultdict(list)
        cluster_ratings = defaultdict(list)
        cluster_rating_numbers = defaultdict(list)
        cluster_categories = defaultdict(set)
        cluster_indices = defaultdict(list)

        for idx, cluster_id in enumerate(assignments):
            cluster_id = int(cluster_id)
            product = products[idx]
            cluster_indices[cluster_id].append(idx)

            price = product.get('price')
            if price is not None and price != '':
                try:
                    cluster_prices[cluster_id].append(float(price))
                except (ValueError, TypeError):
                    pass

            rating = product.get('average_rating')
            if rating is not None and rating != '':
                try:
                    cluster_ratings[cluster_id].append(float(rating))
                except (ValueError, TypeError):
                    pass

            rating_num = product.get('rating_number')
            if rating_num is not None and rating_num != '':
                try:
                    cluster_rating_numbers[cluster_id].append(float(rating_num))
                except (ValueError, TypeError):
                    pass

            category = product.get('main_category')
            if category is not None and category != '':
                cluster_categories[cluster_id].add(str(category))

        for cid, prices in cluster_prices.items():
            if prices:
                self.cluster_price_range[cid] = (min(prices), max(prices))

        for cid, ratings in cluster_ratings.items():
            if ratings:
                self.cluster_rating_range[cid] = (min(ratings), max(ratings))

        for cid, rating_nums in cluster_rating_numbers.items():
            if rating_nums:
                self.cluster_rating_number_range[cid] = (min(rating_nums), max(rating_nums))

        for cid, cats in cluster_categories.items():
            self.cluster_categories[cid] = cats

        for cid, indices in cluster_indices.items():
            self.cluster_indices[cid] = indices

    def cluster_matches_filters(self, cluster_id: int,
                                 category: Optional[str] = None,
                                 price_min: Optional[float] = None,
                                 price_max: Optional[float] = None,
                                 min_rating: Optional[float] = None,
                                 max_rating: Optional[float] = None,
                                 min_rating_number: Optional[float] = None,
                                 max_rating_number: Optional[float] = None) -> bool:
        if category is not None:
            cluster_cats = self.cluster_categories.get(cluster_id, set())
            if category not in cluster_cats:
                return False

        if price_min is not None or price_max is not None:
            price_range = self.cluster_price_range.get(cluster_id)
            if price_range is not None:
                cluster_min_price, cluster_max_price = price_range
                if price_min is not None and cluster_max_price < price_min:
                    return False
                if price_max is not None and cluster_min_price > price_max:
                    return False

        if min_rating is not None or max_rating is not None:
            rating_range = self.cluster_rating_range.get(cluster_id)
            if rating_range is not None:
                cluster_min_rating, cluster_max_rating = rating_range
                if min_rating is not None and cluster_max_rating < min_rating:
                    return False
                if max_rating is not None and cluster_min_rating > max_rating:
                    return False

        if min_rating_number is not None or max_rating_number is not None:
            rating_num_range = self.cluster_rating_number_range.get(cluster_id)
            if rating_num_range is not None:
                cluster_min_rn, cluster_max_rn = rating_num_range
                if min_rating_number is not None and cluster_max_rn < min_rating_number:
                    return False
                if max_rating_number is not None and cluster_min_rn > max_rating_number:
                    return False

        return True


def metadata_filter(products: List[dict],
                    category: Optional[str] = None,
                    price_min: Optional[float] = None,
                    price_max: Optional[float] = None,
                    min_rating: Optional[float] = None,
                    max_rating: Optional[float] = None,
                    min_rating_number: Optional[float] = None,
                    max_rating_number: Optional[float] = None) -> List[dict]:
    filtered = []
    for product in products:
        if category is not None:
            product_category = product.get('main_category', '')
            if not product_category or str(product_category) != str(category):
                continue

        if price_min is not None:
            product_price = product.get('price')
            if product_price is None or product_price == '':
                continue
            try:
                if float(product_price) < float(price_min):
                    continue
            except (ValueError, TypeError):
                continue

        if price_max is not None:
            product_price = product.get('price')
            if product_price is None or product_price == '':
                continue
            try:
                if float(product_price) > float(price_max):
                    continue
            except (ValueError, TypeError):
                continue

        if min_rating is not None:
            product_rating = product.get('average_rating')
            if product_rating is None or product_rating == '':
                continue
            try:
                if float(product_rating) < float(min_rating):
                    continue
            except (ValueError, TypeError):
                continue

        if max_rating is not None:
            product_rating = product.get('average_rating')
            if product_rating is None or product_rating == '':
                continue
            try:
                if float(product_rating) > float(max_rating):
                    continue
            except (ValueError, TypeError):
                continue

        if min_rating_number is not None:
            product_rating_num = product.get('rating_number')
            if product_rating_num is None or product_rating_num == '':
                continue
            try:
                if float(product_rating_num) < float(min_rating_number):
                    continue
            except (ValueError, TypeError):
                continue

        if max_rating_number is not None:
            product_rating_num = product.get('rating_number')
            if product_rating_num is None or product_rating_num == '':
                continue
            try:
                if float(product_rating_num) > float(max_rating_number):
                    continue
            except (ValueError, TypeError):
                continue

        filtered.append(product)
    return filtered


def calculate_recall_at_k(ground_truth: List[str], predicted: List[str], k: int) -> float:
    if len(ground_truth) == 0:
        return 0.0
    gt_top_k = set(ground_truth[:k])
    pred_top_k = set(predicted[:k])
    intersection = gt_top_k.intersection(pred_top_k)
    return len(intersection) / len(gt_top_k) if len(gt_top_k) > 0 else 0.0


def run_experiment(embeddings: np.ndarray,
                   products: List[dict],
                   query_specs: List[dict],
                   model: SentenceTransformer,
                   nlist: int,
                   nprobe: int,
                   m: int,
                   nbits: int = 8,
                   search_k: int = 1000) -> dict:
    """
    Run a single experiment with given parameters.

    Returns dict with metrics.
    """
    dimension = embeddings.shape[1]

    # Build index
    quantizer = faiss.IndexFlatL2(dimension)
    index = faiss.IndexIVFPQ(quantizer, dimension, nlist, m, nbits)

    # Train
    train_start = time.time()
    index.train(embeddings)
    train_time = time.time() - train_start

    # Add vectors
    add_start = time.time()
    index.add(embeddings)
    add_time = time.time() - add_start

    # Get cluster assignments and build synopsis
    _, assignments = quantizer.search(embeddings, 1)
    assignments = assignments.reshape(-1)

    synopsis = MetadataSynopsis()
    synopsis.build(assignments, products)

    # Set nprobe
    index.nprobe = nprobe

    # Run queries
    latencies = []
    recall_1, recall_5, recall_10, recall_20 = [], [], [], []
    clusters_searched_total = 0
    clusters_skipped_total = 0

    for query_spec in query_specs:
        start_time = time.time()

        # Encode query
        text_query = query_spec['text_query']
        query_vec = model.encode([text_query], convert_to_numpy=True).astype('float32')

        # Extract filters
        filters = query_spec.get('filters', {})
        category = filters.get('main_category')

        avg_rating_filter = filters.get('average_rating', {})
        min_rating = avg_rating_filter.get('min') if isinstance(avg_rating_filter, dict) else None
        max_rating = avg_rating_filter.get('max') if isinstance(avg_rating_filter, dict) else None

        rating_num_filter = filters.get('rating_number', {})
        min_rating_number = rating_num_filter.get('min') if isinstance(rating_num_filter, dict) else None
        max_rating_number = rating_num_filter.get('max') if isinstance(rating_num_filter, dict) else None

        price_filter = filters.get('price', {})
        price_min = price_filter.get('min') if isinstance(price_filter, dict) else None
        price_max = price_filter.get('max') if isinstance(price_filter, dict) else None

        # Get clusters to search
        _, cluster_ids = quantizer.search(query_vec, nprobe)
        cluster_ids = cluster_ids[0]

        clusters_to_search = []
        clusters_skipped = 0

        for cid in cluster_ids:
            if synopsis.cluster_matches_filters(
                cid, category=category, price_min=price_min, price_max=price_max,
                min_rating=min_rating, max_rating=max_rating,
                min_rating_number=min_rating_number, max_rating_number=max_rating_number
            ):
                clusters_to_search.append(cid)
            else:
                clusters_skipped += 1

        clusters_searched_total += len(clusters_to_search)
        clusters_skipped_total += clusters_skipped

        # Search
        k = min(search_k, index.ntotal)
        distances, indices = index.search(query_vec, k)

        # Get candidates and filter
        valid_indices = indices[0][indices[0] >= 0]
        candidates = [products[idx] for idx in valid_indices]

        filtered_products = metadata_filter(
            candidates, category=category, price_min=price_min, price_max=price_max,
            min_rating=min_rating, max_rating=max_rating,
            min_rating_number=min_rating_number, max_rating_number=max_rating_number
        )

        top_20_ids = [p['product_id'] for p in filtered_products[:20]]

        end_time = time.time()
        latencies.append((end_time - start_time) * 1000)

        # Calculate recall
        ground_truth = query_spec.get('ground_truth', [])
        if len(ground_truth) > 0 and len(top_20_ids) > 0:
            recall_1.append(calculate_recall_at_k(ground_truth, top_20_ids, 1))
            recall_5.append(calculate_recall_at_k(ground_truth, top_20_ids, 5))
            recall_10.append(calculate_recall_at_k(ground_truth, top_20_ids, 10))
            recall_20.append(calculate_recall_at_k(ground_truth, top_20_ids, 20))

    # Compute metrics
    total_clusters = clusters_searched_total + clusters_skipped_total
    skip_rate = clusters_skipped_total / total_clusters * 100 if total_clusters > 0 else 0

    return {
        'nlist': nlist,
        'nprobe': nprobe,
        'm': m,
        'nbits': nbits,
        'search_k': search_k,
        'train_time_s': train_time,
        'add_time_s': add_time,
        'index_size_mb': index.ntotal * m / (1024 * 1024),  # Approximate: m bytes per vector
        'latency_ms': {
            'mean': float(np.mean(latencies)),
            'p50': float(np.percentile(latencies, 50)),
            'p95': float(np.percentile(latencies, 95)),
            'p99': float(np.percentile(latencies, 99)),
            'min': float(np.min(latencies)),
            'max': float(np.max(latencies))
        },
        'recall': {
            'recall_at_1': float(np.mean(recall_1)) if recall_1 else 0.0,
            'recall_at_5': float(np.mean(recall_5)) if recall_5 else 0.0,
            'recall_at_10': float(np.mean(recall_10)) if recall_10 else 0.0,
            'recall_at_20': float(np.mean(recall_20)) if recall_20 else 0.0,
            'num_queries': len(recall_1)
        },
        'cluster_filtering': {
            'clusters_searched': clusters_searched_total,
            'clusters_skipped': clusters_skipped_total,
            'skip_rate': skip_rate
        }
    }


def save_checkpoint(results, current_idx, param_grid):
    """Save checkpoint for resume functionality."""
    checkpoint = {
        'results': results,
        'current_idx': current_idx,
        'param_grid': [(n, p, m) for n, p, m in param_grid],
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    }
    with open(CHECKPOINT_FILE, 'w') as f:
        json.dump(checkpoint, f, indent=2)
    print(f"  [Checkpoint saved at iteration {current_idx + 1}]")


def load_checkpoint():
    """Load checkpoint if exists."""
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, 'r') as f:
            return json.load(f)
    return None


def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Hybrid Search Parameter Grid Search')
    parser.add_argument('--resume', action='store_true', help='Resume from checkpoint')
    parser.add_argument('--start', type=int, default=0, help='Start from iteration N (1-indexed, so --start 39 starts at 39th experiment)')
    args = parser.parse_args()

    print("=" * 80)
    print("HYBRID SEARCH PARAMETER GRID SEARCH")
    print("=" * 80)

    # Check device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")

    # Load data
    print("\nLoading data...")
    with open('database_set.pkl', 'rb') as f:
        database_data = pickle.load(f)

    with open('query_set_with_specs_filtered.pkl', 'rb') as f:
        query_data = pickle.load(f)

    embeddings = database_data['embeddings'].astype('float32')
    products = database_data['json_data']
    query_specs = query_data['query_specifications']
    dimension = embeddings.shape[1]

    print(f"✓ Loaded {len(products)} products (dimension={dimension})")
    print(f"✓ Loaded {len(query_specs)} queries")

    # Load model
    print(f"\nLoading SentenceTransformer model...")
    model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
    print("✓ Model loaded")

    # Filter M values that divide dimension evenly
    valid_m_values = [m for m in M_VALUES if dimension % m == 0]
    print(f"\nValid M values for dimension {dimension}: {valid_m_values}")

    # Filter nlist values that have enough training data
    min_training_per_cluster = 39  # FAISS requirement
    valid_nlist_values = [n for n in NLIST_VALUES if len(embeddings) // n >= min_training_per_cluster]
    print(f"Valid nlist values for {len(embeddings)} vectors: {valid_nlist_values}")

    # Generate parameter grid
    param_grid = list(product(valid_nlist_values, NPROBE_VALUES, valid_m_values))

    # Filter out invalid combinations (nprobe > nlist)
    param_grid = [(nlist, nprobe, m) for nlist, nprobe, m in param_grid if nprobe <= nlist]

    print(f"\nTotal experiments: {len(param_grid)}")
    print("\nParameter Grid:")
    print(f"  nlist:  {valid_nlist_values}")
    print(f"  nprobe: {NPROBE_VALUES}")
    print(f"  m:      {valid_m_values}")
    print(f"  search_k: {SEARCH_K}")

    # Run experiments
    print("\n" + "=" * 80)
    print("RUNNING EXPERIMENTS")
    print("=" * 80)

    # Determine starting point
    results = []
    start_idx = 0

    # Check for resume from checkpoint
    if args.resume:
        checkpoint = load_checkpoint()
        if checkpoint:
            results = checkpoint['results']
            start_idx = checkpoint['current_idx'] + 1
            print(f"\n✓ Resuming from checkpoint at iteration {start_idx + 1}")
            print(f"  Previously completed: {len(results)} experiments")
        else:
            print("\n⚠ No checkpoint found, starting from beginning")

    # Or start from specific iteration
    elif args.start > 0:
        start_idx = args.start - 1  # Convert 1-indexed to 0-indexed
        print(f"\n✓ Starting from iteration {args.start}")

    if start_idx > 0:
        print(f"  Skipping iterations 1-{start_idx}")

    for i, (nlist, nprobe, m) in enumerate(param_grid):
        # Skip already completed experiments
        if i < start_idx:
            continue

        print(f"\n[{i+1}/{len(param_grid)}] nlist={nlist}, nprobe={nprobe}, m={m}")

        try:
            result = run_experiment(
                embeddings=embeddings,
                products=products,
                query_specs=query_specs,
                model=model,
                nlist=nlist,
                nprobe=nprobe,
                m=m,
                nbits=NBITS,
                search_k=SEARCH_K
            )
            results.append(result)

            print(f"  Train: {result['train_time_s']:.2f}s | "
                  f"Latency: {result['latency_ms']['mean']:.2f}ms | "
                  f"Recall@10: {result['recall']['recall_at_10']*100:.1f}%")

            # Save checkpoint after each successful experiment
            save_checkpoint(results, i, param_grid)

        except Exception as e:
            print(f"  ERROR: {e}")
            # Still save checkpoint on error
            save_checkpoint(results, i, param_grid)
            continue

    # Sort by recall@10 descending
    results_sorted_recall = sorted(results, key=lambda x: x['recall']['recall_at_10'], reverse=True)

    # Sort by latency ascending
    results_sorted_latency = sorted(results, key=lambda x: x['latency_ms']['mean'])

    # Print summary
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)

    # Best by recall
    print("\nTop 5 by Recall@10:")
    print("┌────────┬────────┬─────┬────────────┬────────────┬────────────┬────────────┐")
    print("│ nlist  │ nprobe │  m  │ Latency(ms)│ Recall@1   │ Recall@10  │ Recall@20  │")
    print("├────────┼────────┼─────┼────────────┼────────────┼────────────┼────────────┤")
    for r in results_sorted_recall[:5]:
        print(f"│ {r['nlist']:6} │ {r['nprobe']:6} │ {r['m']:3} │ {r['latency_ms']['mean']:10.2f} │ "
              f"{r['recall']['recall_at_1']*100:9.2f}% │ {r['recall']['recall_at_10']*100:9.2f}% │ "
              f"{r['recall']['recall_at_20']*100:9.2f}% │")
    print("└────────┴────────┴─────┴────────────┴────────────┴────────────┴────────────┘")

    # Best by latency
    print("\nTop 5 by Latency (fastest):")
    print("┌────────┬────────┬─────┬────────────┬────────────┬────────────┬────────────┐")
    print("│ nlist  │ nprobe │  m  │ Latency(ms)│ Recall@1   │ Recall@10  │ Recall@20  │")
    print("├────────┼────────┼─────┼────────────┼────────────┼────────────┼────────────┤")
    for r in results_sorted_latency[:5]:
        print(f"│ {r['nlist']:6} │ {r['nprobe']:6} │ {r['m']:3} │ {r['latency_ms']['mean']:10.2f} │ "
              f"{r['recall']['recall_at_1']*100:9.2f}% │ {r['recall']['recall_at_10']*100:9.2f}% │ "
              f"{r['recall']['recall_at_20']*100:9.2f}% │")
    print("└────────┴────────┴─────┴────────────┴────────────┴────────────┴────────────┘")

    # Best trade-off (highest recall with latency < 10ms)
    fast_results = [r for r in results if r['latency_ms']['mean'] < 10]
    if fast_results:
        best_tradeoff = max(fast_results, key=lambda x: x['recall']['recall_at_10'])
        print(f"\nBest Trade-off (latency < 10ms):")
        print(f"  nlist={best_tradeoff['nlist']}, nprobe={best_tradeoff['nprobe']}, m={best_tradeoff['m']}")
        print(f"  Latency: {best_tradeoff['latency_ms']['mean']:.2f}ms")
        print(f"  Recall@10: {best_tradeoff['recall']['recall_at_10']*100:.2f}%")

    # Save results
    print("\n" + "=" * 80)
    print("SAVING RESULTS")
    print("=" * 80)

    output = {
        'parameter_grid': {
            'nlist_values': valid_nlist_values,
            'nprobe_values': NPROBE_VALUES,
            'm_values': valid_m_values,
            'nbits': NBITS,
            'search_k': SEARCH_K
        },
        'dataset_info': {
            'num_products': len(products),
            'num_queries': len(query_specs),
            'dimension': dimension
        },
        'results': results,
        'best_by_recall': results_sorted_recall[0] if results_sorted_recall else None,
        'best_by_latency': results_sorted_latency[0] if results_sorted_latency else None
    }

    output_file = 'hybrid_search_grid_results.json'
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"✓ Saved results to: {output_file}")

    # Remove checkpoint file after successful completion
    if os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)
        print(f"✓ Removed checkpoint file: {CHECKPOINT_FILE}")

    print("\n" + "=" * 80)
    print("GRID SEARCH COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
