#!/usr/bin/env python
"""
IVFFlat Hybrid Search Parameter Grid Search

Explores the parameter space for IVFFlat (no quantization) hybrid search:
- nlist: Number of IVF clusters
- nprobe: Number of clusters searched per query
- search_k: Number of candidates to retrieve before filtering

Since IVFFlat doesn't use quantization (no m, nbits parameters), this grid
focuses on clustering parameters only. This gives the best possible recall
for clustering-based search at the cost of higher memory usage.

Measures:
- Latency (mean, p50, p95, p99)
- Recall@1, @5, @10, @20
- Index training time
- Index memory usage

Usage:
  python hybrid_search_ivfflat_grid.py              # Start from beginning
  python hybrid_search_ivfflat_grid.py --resume     # Resume from checkpoint
  python hybrid_search_ivfflat_grid.py --start 10   # Start from iteration 10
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
CHECKPOINT_FILE = 'hybrid_search_ivfflat_grid_checkpoint.json'

# ============================================================================
# PARAMETER GRID
# ============================================================================

# Number of IVF clusters (nlist)
# More clusters = finer partitioning, potentially better recall but more training time
NLIST_VALUES = [50, 100, 200, 500]

# Number of clusters to probe at query time (nprobe)
# More probes = better recall but higher latency
NPROBE_VALUES = [5, 10, 20, 50, 100]

# Number of candidates to retrieve before filtering
SEARCH_K_VALUES = [500, 1000, 2000]

# ============================================================================
# METADATA SYNOPSIS (same as hybrid_search_ivfflat.py)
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
                   query_embeddings: np.ndarray,
                   dimension: int,
                   nlist: int,
                   nprobe: int,
                   search_k: int) -> dict:
    """Run a single IVFFlat experiment with given parameters."""

    # Build IVFFlat index
    quantizer = faiss.IndexFlatL2(dimension)
    index = faiss.IndexIVFFlat(quantizer, dimension, nlist)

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

    # Calculate index size (IVFFlat stores full vectors)
    # Centroids: nlist * dimension * 4 bytes
    # Vectors: ntotal * dimension * 4 bytes
    # IDs: ntotal * 8 bytes
    centroids_bytes = nlist * dimension * 4
    vectors_bytes = index.ntotal * dimension * 4
    ids_bytes = index.ntotal * 8
    index_size_mb = (centroids_bytes + vectors_bytes + ids_bytes) / (1024 * 1024)

    # Run queries
    latencies = []
    recall_at_1 = []
    recall_at_5 = []
    recall_at_10 = []
    recall_at_20 = []
    clusters_searched_total = 0
    clusters_skipped_total = 0

    for i, query_spec in enumerate(query_specs):
        query_vec = query_embeddings[i:i+1].astype('float32')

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

        # Search timing
        start_time = time.time()

        # Get clusters to search
        _, cluster_ids = quantizer.search(query_vec, nprobe)
        cluster_ids = cluster_ids[0]

        clusters_to_search = []
        clusters_skipped = 0
        for cid in cluster_ids:
            if synopsis.cluster_matches_filters(
                cid,
                category=category,
                price_min=price_min,
                price_max=price_max,
                min_rating=min_rating,
                max_rating=max_rating,
                min_rating_number=min_rating_number,
                max_rating_number=max_rating_number
            ):
                clusters_to_search.append(cid)
            else:
                clusters_skipped += 1

        clusters_searched_total += len(clusters_to_search)
        clusters_skipped_total += clusters_skipped

        if not clusters_to_search:
            latency_ms = (time.time() - start_time) * 1000
            latencies.append(latency_ms)
            continue

        # FAISS search
        actual_search_k = min(search_k, index.ntotal)
        distances, indices = index.search(query_vec, actual_search_k)

        # Get candidates
        valid_indices = indices[0][indices[0] >= 0]
        candidates = [products[idx] for idx in valid_indices]

        # Post-filter
        filtered_products = metadata_filter(
            candidates,
            category=category,
            price_min=price_min,
            price_max=price_max,
            min_rating=min_rating,
            max_rating=max_rating,
            min_rating_number=min_rating_number,
            max_rating_number=max_rating_number
        )

        latency_ms = (time.time() - start_time) * 1000
        latencies.append(latency_ms)

        # Get predictions
        predicted = [p['product_id'] for p in filtered_products[:20]]
        ground_truth = query_spec.get('ground_truth', [])

        if len(ground_truth) > 0 and len(predicted) > 0:
            recall_at_1.append(calculate_recall_at_k(ground_truth, predicted, 1))
            recall_at_5.append(calculate_recall_at_k(ground_truth, predicted, 5))
            recall_at_10.append(calculate_recall_at_k(ground_truth, predicted, 10))
            recall_at_20.append(calculate_recall_at_k(ground_truth, predicted, 20))

    # Calculate skip rate
    total_clusters = clusters_searched_total + clusters_skipped_total
    skip_rate = (clusters_skipped_total / total_clusters * 100) if total_clusters > 0 else 0

    return {
        'nlist': nlist,
        'nprobe': nprobe,
        'search_k': search_k,
        'train_time_s': train_time,
        'add_time_s': add_time,
        'index_size_mb': index_size_mb,
        'latency_ms': {
            'mean': float(np.mean(latencies)),
            'p50': float(np.percentile(latencies, 50)),
            'p95': float(np.percentile(latencies, 95)),
            'p99': float(np.percentile(latencies, 99)),
            'min': float(np.min(latencies)),
            'max': float(np.max(latencies))
        },
        'recall': {
            'recall_at_1': float(np.mean(recall_at_1)) if recall_at_1 else 0.0,
            'recall_at_5': float(np.mean(recall_at_5)) if recall_at_5 else 0.0,
            'recall_at_10': float(np.mean(recall_at_10)) if recall_at_10 else 0.0,
            'recall_at_20': float(np.mean(recall_at_20)) if recall_at_20 else 0.0,
            'num_queries': len(recall_at_1)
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
        'param_grid': [(n, p, s) for n, p, s in param_grid],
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
    parser = argparse.ArgumentParser(description='IVFFlat Hybrid Search Parameter Grid Search')
    parser.add_argument('--resume', action='store_true', help='Resume from checkpoint')
    parser.add_argument('--start', type=int, default=0, help='Start from iteration N (1-indexed)')
    args = parser.parse_args()

    print("=" * 80)
    print("IVFFlat HYBRID SEARCH PARAMETER GRID SEARCH")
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

    print(f"✓ Loaded {len(products)} products with {dimension}-dim embeddings")
    print(f"✓ Loaded {len(query_specs)} queries")

    # Load sentence transformer for query encoding
    print(f"\nLoading SentenceTransformer model on {device}...")
    model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
    print("✓ Model loaded")

    # Pre-compute query embeddings
    print("\nPre-computing query embeddings...")
    query_texts = [qs['text_query'] for qs in query_specs]
    query_embeddings = model.encode(query_texts, convert_to_numpy=True, show_progress_bar=True)
    print(f"✓ Encoded {len(query_texts)} queries")

    # Build parameter grid
    param_grid = list(product(NLIST_VALUES, NPROBE_VALUES, SEARCH_K_VALUES))

    # Filter out invalid combinations (nprobe > nlist makes no sense)
    param_grid = [(n, p, s) for n, p, s in param_grid if p <= n]

    print(f"\nParameter grid ({len(param_grid)} combinations):")
    print(f"  nlist:    {NLIST_VALUES}")
    print(f"  nprobe:   {NPROBE_VALUES}")
    print(f"  search_k: {SEARCH_K_VALUES}")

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
        start_idx = args.start - 1
        print(f"\n✓ Starting from iteration {args.start}")

    if start_idx > 0:
        print(f"  Skipping iterations 1-{start_idx}")

    for i, (nlist, nprobe, search_k) in enumerate(param_grid):
        # Skip already completed experiments
        if i < start_idx:
            continue

        print(f"\n[{i+1}/{len(param_grid)}] nlist={nlist}, nprobe={nprobe}, search_k={search_k}")

        try:
            result = run_experiment(
                embeddings=embeddings,
                products=products,
                query_specs=query_specs,
                query_embeddings=query_embeddings,
                dimension=dimension,
                nlist=nlist,
                nprobe=nprobe,
                search_k=search_k
            )
            results.append(result)

            print(f"  Train: {result['train_time_s']:.2f}s | "
                  f"Index: {result['index_size_mb']:.1f}MB | "
                  f"Latency: {result['latency_ms']['mean']:.2f}ms | "
                  f"Recall@10: {result['recall']['recall_at_10']*100:.1f}%")

            # Save checkpoint after each successful experiment
            save_checkpoint(results, i, param_grid)

        except Exception as e:
            print(f"  ERROR: {e}")
            save_checkpoint(results, i, param_grid)
            continue

    # Sort by recall@10 descending
    results_sorted_recall = sorted(results, key=lambda x: x['recall']['recall_at_10'], reverse=True)

    # Sort by latency ascending
    results_sorted_latency = sorted(results, key=lambda x: x['latency_ms']['mean'])

    # Print summary
    print("\n" + "=" * 80)
    print("TOP 10 BY RECALL@10")
    print("=" * 80)
    print(f"{'nlist':>6} {'nprobe':>7} {'search_k':>9} {'Latency':>10} {'R@1':>7} {'R@5':>7} {'R@10':>7} {'R@20':>7} {'Size':>8}")
    print("-" * 80)
    for r in results_sorted_recall[:10]:
        print(f"{r['nlist']:>6} {r['nprobe']:>7} {r['search_k']:>9} "
              f"{r['latency_ms']['mean']:>8.2f}ms "
              f"{r['recall']['recall_at_1']*100:>6.1f}% "
              f"{r['recall']['recall_at_5']*100:>6.1f}% "
              f"{r['recall']['recall_at_10']*100:>6.1f}% "
              f"{r['recall']['recall_at_20']*100:>6.1f}% "
              f"{r['index_size_mb']:>6.1f}MB")

    print("\n" + "=" * 80)
    print("TOP 10 BY LATENCY (fastest)")
    print("=" * 80)
    print(f"{'nlist':>6} {'nprobe':>7} {'search_k':>9} {'Latency':>10} {'R@1':>7} {'R@5':>7} {'R@10':>7} {'R@20':>7} {'Size':>8}")
    print("-" * 80)
    for r in results_sorted_latency[:10]:
        print(f"{r['nlist']:>6} {r['nprobe']:>7} {r['search_k']:>9} "
              f"{r['latency_ms']['mean']:>8.2f}ms "
              f"{r['recall']['recall_at_1']*100:>6.1f}% "
              f"{r['recall']['recall_at_5']*100:>6.1f}% "
              f"{r['recall']['recall_at_10']*100:>6.1f}% "
              f"{r['recall']['recall_at_20']*100:>6.1f}% "
              f"{r['index_size_mb']:>6.1f}MB")

    # Save results
    print("\n" + "=" * 80)
    print("SAVING RESULTS")
    print("=" * 80)

    output = {
        'parameter_grid': {
            'nlist_values': NLIST_VALUES,
            'nprobe_values': NPROBE_VALUES,
            'search_k_values': SEARCH_K_VALUES,
            'index_type': 'IVFFlat (no quantization)'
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

    output_file = 'hybrid_search_ivfflat_grid_results.json'
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"✓ Saved results to: {output_file}")

    # Remove checkpoint file after successful completion
    if os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)
        print(f"✓ Removed checkpoint file: {CHECKPOINT_FILE}")

    print("\n" + "=" * 80)
    print("IVFFlat GRID SEARCH COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
