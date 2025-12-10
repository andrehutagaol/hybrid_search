#!/usr/bin/env python
"""
IVFFlat Hybrid Search - nprobe Sweep

Fixed parameters:
- nlist = 500
- search_k = 2000

Sweep nprobe from 50 to 100 to find optimal recall/latency tradeoff.

Starting point (from grid search):
  nlist=500, nprobe=50, search_k=2000
  Train: 17.09s | Index: 202.4MB | Latency: 6.20ms | Recall@10: 97.2%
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
import os

# Fixed parameters
NLIST = 500
SEARCH_K = 2000

# Sweep nprobe from 50 to 100
NPROBE_VALUES = [50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]

# ============================================================================
# METADATA SYNOPSIS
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
        from collections import defaultdict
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


def run_nprobe_experiment(index, quantizer, synopsis, products, query_specs,
                          query_embeddings, nprobe, search_k) -> dict:
    """Run experiment with a specific nprobe value (reusing trained index)."""

    # Set nprobe
    index.nprobe = nprobe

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
        'nlist': NLIST,
        'nprobe': nprobe,
        'search_k': search_k,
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


def main():
    print("=" * 80)
    print("IVFFlat HYBRID SEARCH - nprobe SWEEP (50 to 100)")
    print("=" * 80)
    print(f"\nFixed parameters: nlist={NLIST}, search_k={SEARCH_K}")
    print(f"Sweeping nprobe: {NPROBE_VALUES}")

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

    # Build IVFFlat index ONCE (reuse for all nprobe values)
    print("\n" + "=" * 80)
    print(f"BUILDING IVFFlat INDEX (nlist={NLIST})")
    print("=" * 80)

    quantizer = faiss.IndexFlatL2(dimension)
    index = faiss.IndexIVFFlat(quantizer, dimension, NLIST)

    # Train
    print("Training IVFFlat index...")
    train_start = time.time()
    index.train(embeddings)
    train_time = time.time() - train_start
    print(f"✓ Training completed in {train_time:.2f}s")

    # Add vectors
    print("Adding vectors...")
    add_start = time.time()
    index.add(embeddings)
    add_time = time.time() - add_start
    print(f"✓ Added {index.ntotal} vectors in {add_time:.2f}s")

    # Get cluster assignments and build synopsis
    print("Building metadata synopsis...")
    _, assignments = quantizer.search(embeddings, 1)
    assignments = assignments.reshape(-1)
    synopsis = MetadataSynopsis()
    synopsis.build(assignments, products)
    print(f"✓ Built synopsis for {len(synopsis.cluster_indices)} clusters")

    # Calculate index size
    centroids_bytes = NLIST * dimension * 4
    vectors_bytes = index.ntotal * dimension * 4
    ids_bytes = index.ntotal * 8
    index_size_mb = (centroids_bytes + vectors_bytes + ids_bytes) / (1024 * 1024)
    print(f"✓ Index size: {index_size_mb:.1f} MB")

    # Run nprobe sweep
    print("\n" + "=" * 80)
    print("RUNNING nprobe SWEEP")
    print("=" * 80)

    results = []

    for nprobe in NPROBE_VALUES:
        print(f"\n[nprobe={nprobe}] Running queries...")

        result = run_nprobe_experiment(
            index=index,
            quantizer=quantizer,
            synopsis=synopsis,
            products=products,
            query_specs=query_specs,
            query_embeddings=query_embeddings,
            nprobe=nprobe,
            search_k=SEARCH_K
        )
        results.append(result)

        print(f"  Latency: {result['latency_ms']['mean']:.2f}ms | "
              f"Recall@10: {result['recall']['recall_at_10']*100:.2f}%")

    # Print summary table
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    print(f"\n{'nprobe':>7} {'Latency':>10} {'P95':>10} {'R@1':>8} {'R@5':>8} {'R@10':>8} {'R@20':>8}")
    print("-" * 70)
    for r in results:
        print(f"{r['nprobe']:>7} "
              f"{r['latency_ms']['mean']:>8.2f}ms "
              f"{r['latency_ms']['p95']:>8.2f}ms "
              f"{r['recall']['recall_at_1']*100:>7.2f}% "
              f"{r['recall']['recall_at_5']*100:>7.2f}% "
              f"{r['recall']['recall_at_10']*100:>7.2f}% "
              f"{r['recall']['recall_at_20']*100:>7.2f}%")

    # Find best by recall
    best_recall = max(results, key=lambda x: x['recall']['recall_at_10'])
    best_latency = min(results, key=lambda x: x['latency_ms']['mean'])

    print(f"\nBest by Recall@10: nprobe={best_recall['nprobe']} "
          f"(Recall@10={best_recall['recall']['recall_at_10']*100:.2f}%, "
          f"Latency={best_recall['latency_ms']['mean']:.2f}ms)")

    print(f"Best by Latency: nprobe={best_latency['nprobe']} "
          f"(Latency={best_latency['latency_ms']['mean']:.2f}ms, "
          f"Recall@10={best_latency['recall']['recall_at_10']*100:.2f}%)")

    # Save results
    print("\n" + "=" * 80)
    print("SAVING RESULTS")
    print("=" * 80)

    output = {
        'description': 'IVFFlat nprobe sweep from 50 to 100',
        'fixed_parameters': {
            'nlist': NLIST,
            'search_k': SEARCH_K,
            'index_type': 'IVFFlat (no quantization)'
        },
        'index_info': {
            'train_time_s': train_time,
            'add_time_s': add_time,
            'index_size_mb': index_size_mb
        },
        'dataset_info': {
            'num_products': len(products),
            'num_queries': len(query_specs),
            'dimension': dimension
        },
        'nprobe_values': NPROBE_VALUES,
        'results': results,
        'best_by_recall': best_recall,
        'best_by_latency': best_latency
    }

    output_file = 'hybrid_search_ivfflat_nprobe_sweep.json'
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"✓ Saved results to: {output_file}")

    print("\n" + "=" * 80)
    print("nprobe SWEEP COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
