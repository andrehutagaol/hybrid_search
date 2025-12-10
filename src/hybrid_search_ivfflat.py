#!/usr/bin/env python
"""
Hybrid Search with IVFFlat (No Quantization) and Metadata Synopses

This version uses IVFFlat instead of IVF-PQ, meaning embeddings are NOT quantized.
This gives the best possible recall for clustering-based search, at the cost of
higher memory usage (full vectors stored instead of compressed codes).

Logic:
PHASE 1 - Index Construction:
1. Build IVFFlat index with configurable nlist (number of clusters)
2. Train the index on database vectors (learns k-means centroids)
3. Add vectors to the index (stored as full float32 vectors)

PHASE 2 - Metadata Synopses:
4. Get cluster assignments for each vector
5. Build metadata summaries per cluster (price range, rating range, categories, etc.)

PHASE 3 - Query Time Hybrid Search:
6. Convert query text to vector
7. Identify nearest clusters (nprobe)
8. Metadata-based cluster filtering (skip clusters that don't match filters)
9. Query FAISS on remaining clusters
10. Post-filter individual results
11. Return top-20 matches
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
import argparse

# Check if GPU is available for FAISS
GPU_AVAILABLE = hasattr(faiss, 'StandardGpuResources')
if GPU_AVAILABLE:
    try:
        res = faiss.StandardGpuResources()
        GPU_AVAILABLE = True
    except Exception:
        GPU_AVAILABLE = False


class MetadataSynopsis:
    """Stores metadata summaries for each FAISS cluster."""

    def __init__(self):
        self.cluster_price_range: Dict[int, tuple] = {}  # cid -> (min, max)
        self.cluster_rating_range: Dict[int, tuple] = {}  # cid -> (min, max)
        self.cluster_rating_number_range: Dict[int, tuple] = {}  # cid -> (min, max)
        self.cluster_categories: Dict[int, Set[str]] = {}  # cid -> set of categories
        self.cluster_indices: Dict[int, List[int]] = {}  # cid -> list of vector indices

    def build(self, assignments: np.ndarray, products: List[dict]):
        """
        Build metadata synopses from cluster assignments and product data.

        Args:
            assignments: Array of cluster IDs for each vector
            products: List of product dictionaries with metadata
        """
        # Group products by cluster
        cluster_prices = defaultdict(list)
        cluster_ratings = defaultdict(list)
        cluster_rating_numbers = defaultdict(list)
        cluster_categories = defaultdict(set)
        cluster_indices = defaultdict(list)

        for idx, cluster_id in enumerate(assignments):
            cluster_id = int(cluster_id)
            product = products[idx]
            cluster_indices[cluster_id].append(idx)

            # Price
            price = product.get('price')
            if price is not None and price != '':
                try:
                    cluster_prices[cluster_id].append(float(price))
                except (ValueError, TypeError):
                    pass

            # Average rating
            rating = product.get('average_rating')
            if rating is not None and rating != '':
                try:
                    cluster_ratings[cluster_id].append(float(rating))
                except (ValueError, TypeError):
                    pass

            # Rating number
            rating_num = product.get('rating_number')
            if rating_num is not None and rating_num != '':
                try:
                    cluster_rating_numbers[cluster_id].append(float(rating_num))
                except (ValueError, TypeError):
                    pass

            # Category
            category = product.get('main_category')
            if category is not None and category != '':
                cluster_categories[cluster_id].add(str(category))

        # Build range summaries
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
        """
        Check if a cluster could potentially contain matching products.
        Returns True if the cluster might have matching products (should be searched).
        Returns False if the cluster can be safely skipped.
        """
        # Category filter - skip cluster if it doesn't contain the required category
        if category is not None:
            cluster_cats = self.cluster_categories.get(cluster_id, set())
            if category not in cluster_cats:
                return False

        # Price range filter
        if price_min is not None or price_max is not None:
            price_range = self.cluster_price_range.get(cluster_id)
            if price_range is None:
                # No price data in cluster - might still have matching products with null price
                # Be conservative and include the cluster
                pass
            else:
                cluster_min_price, cluster_max_price = price_range
                # Skip if cluster's max price is below our min requirement
                if price_min is not None and cluster_max_price < price_min:
                    return False
                # Skip if cluster's min price is above our max requirement
                if price_max is not None and cluster_min_price > price_max:
                    return False

        # Rating range filter
        if min_rating is not None or max_rating is not None:
            rating_range = self.cluster_rating_range.get(cluster_id)
            if rating_range is None:
                pass
            else:
                cluster_min_rating, cluster_max_rating = rating_range
                if min_rating is not None and cluster_max_rating < min_rating:
                    return False
                if max_rating is not None and cluster_min_rating > max_rating:
                    return False

        # Rating number range filter
        if min_rating_number is not None or max_rating_number is not None:
            rating_num_range = self.cluster_rating_number_range.get(cluster_id)
            if rating_num_range is None:
                pass
            else:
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
    """
    Post-filter individual products based on metadata.
    """
    filtered = []

    for product in products:
        # Check category
        if category is not None:
            product_category = product.get('main_category', '')
            if not product_category or str(product_category) != str(category):
                continue

        # Check price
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

        # Check average rating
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

        # Check rating number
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


class HybridSearchEngineIVFFlat:
    """
    Hybrid search engine combining IVFFlat (no quantization) with metadata synopses.

    Key difference from IVF-PQ:
    - IVFFlat stores full vectors (no compression/quantization)
    - Higher memory usage but better recall
    - Best possible performance for clustering-based search
    """

    def __init__(self, dimension: int, nlist: int = 100, nprobe: int = 10, use_gpu: bool = True):
        """
        Initialize the hybrid search engine with IVFFlat.

        Args:
            dimension: Dimensionality of vectors
            nlist: Number of clusters (IVF centroids)
            nprobe: Number of clusters to search at query time
            use_gpu: Whether to use GPU acceleration (if available)
        """
        self.dimension = dimension
        self.nlist = nlist
        self.nprobe = nprobe
        self.use_gpu = use_gpu and GPU_AVAILABLE
        self.gpu_resources = None

        # Build IVFFlat index (CPU first, then optionally move to GPU)
        # IVFFlat = IVF + Flat (no quantization, full vectors stored)
        self.quantizer = faiss.IndexFlatL2(dimension)
        self.index = faiss.IndexIVFFlat(self.quantizer, dimension, nlist)
        self.gpu_index = None  # Will be set after training if using GPU

        # Metadata synopses
        self.synopsis = MetadataSynopsis()

        # Store references
        self.products: List[dict] = []
        self.assignments: np.ndarray = None
        self.is_trained = False

    def train(self, vectors: np.ndarray):
        """Train the IVFFlat index (learns k-means centroids)."""
        vectors_float32 = vectors.astype('float32')
        self.index.train(vectors_float32)
        self.is_trained = True

    def add(self, vectors: np.ndarray, products: List[dict]):
        """
        Add vectors and products to the index.
        Also builds metadata synopses.
        """
        if not self.is_trained:
            raise RuntimeError("Index must be trained before adding vectors")

        vectors_float32 = vectors.astype('float32')
        self.index.add(vectors_float32)
        self.products = products

        # Get cluster assignments for each vector
        _, assignments = self.quantizer.search(vectors_float32, 1)
        self.assignments = assignments.reshape(-1)

        # Build metadata synopses
        self.synopsis.build(self.assignments, products)

        # Move index to GPU after adding vectors (if GPU is available)
        if self.use_gpu:
            self._move_to_gpu()

    def _move_to_gpu(self):
        """Move the FAISS index to GPU for faster search."""
        if not GPU_AVAILABLE:
            print("Warning: GPU not available, using CPU")
            return

        try:
            self.gpu_resources = faiss.StandardGpuResources()
            # Use default GPU (device 0)
            self.gpu_index = faiss.index_cpu_to_gpu(self.gpu_resources, 0, self.index)
            print("✓ FAISS index moved to GPU")
        except Exception as e:
            print(f"Warning: Failed to move index to GPU: {e}")
            self.gpu_index = None
            self.use_gpu = False

    def _get_search_index(self):
        """Get the appropriate index for searching (GPU if available, else CPU)."""
        if self.use_gpu and self.gpu_index is not None:
            return self.gpu_index
        return self.index

    def get_index_size_mb(self):
        """Calculate approximate index size in MB."""
        # IVFFlat stores:
        # - Centroids: nlist * dimension * 4 bytes (float32)
        # - Vectors: ntotal * dimension * 4 bytes (float32)
        # - IDs: ntotal * 8 bytes (int64)
        centroids_bytes = self.nlist * self.dimension * 4
        vectors_bytes = self.index.ntotal * self.dimension * 4
        ids_bytes = self.index.ntotal * 8
        total_bytes = centroids_bytes + vectors_bytes + ids_bytes
        return total_bytes / (1024 * 1024)

    def search(self, query_vec: np.ndarray,
               k: int = 20,
               search_k: int = 1000,
               category: Optional[str] = None,
               price_min: Optional[float] = None,
               price_max: Optional[float] = None,
               min_rating: Optional[float] = None,
               max_rating: Optional[float] = None,
               min_rating_number: Optional[float] = None,
               max_rating_number: Optional[float] = None) -> tuple:
        """
        Perform hybrid search with metadata filtering.

        Args:
            query_vec: Query embedding vector
            k: Number of final results to return
            search_k: Number of candidates to retrieve before filtering
            category: Category filter
            price_min/price_max: Price range filter
            min_rating/max_rating: Rating range filter
            min_rating_number/max_rating_number: Rating count range filter

        Returns:
            tuple: (filtered_products, search_stats)
        """
        query_vec = query_vec.astype('float32').reshape(1, -1)

        # Get the appropriate index (GPU or CPU)
        search_index = self._get_search_index()

        # Set nprobe for cluster search
        search_index.nprobe = self.nprobe

        # Get clusters that would be searched
        _, cluster_ids = self.quantizer.search(query_vec, self.nprobe)
        cluster_ids = cluster_ids[0]

        # Filter clusters based on metadata synopses
        clusters_to_search = []
        clusters_skipped = 0

        for cid in cluster_ids:
            if self.synopsis.cluster_matches_filters(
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

        # If all clusters are filtered out, return empty
        if not clusters_to_search:
            return [], {
                'clusters_searched': 0,
                'clusters_skipped': clusters_skipped,
                'candidates_before_filter': 0,
                'candidates_after_filter': 0
            }

        # Search with search_k candidates (configurable for better recall)
        actual_search_k = min(search_k, search_index.ntotal)

        # FAISS search
        distances, indices = search_index.search(query_vec, actual_search_k)

        # Get candidate products
        valid_indices = indices[0][indices[0] >= 0]  # Filter out -1 (no result)
        candidates = [self.products[idx] for idx in valid_indices]

        # Post-filter individual results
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

        # Return top-k
        top_k_products = filtered_products[:k]

        stats = {
            'clusters_searched': len(clusters_to_search),
            'clusters_skipped': clusters_skipped,
            'candidates_before_filter': len(candidates),
            'candidates_after_filter': len(filtered_products)
        }

        return top_k_products, stats


def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='Hybrid Search with IVFFlat (No Quantization) and Metadata Synopses',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--nlist', type=int, default=100,
                        help='Number of IVF clusters')
    parser.add_argument('--nprobe', type=int, default=10,
                        help='Number of clusters to search at query time')
    parser.add_argument('--search_k', type=int, default=1000,
                        help='Number of candidates to retrieve before filtering')
    parser.add_argument('--top_k', type=int, default=20,
                        help='Number of final results to return')
    parser.add_argument('--use_gpu', action='store_true',
                        help='Use GPU for FAISS (disabled by default due to cuBLAS issues)')
    args = parser.parse_args()

    print("=" * 80)
    print("HYBRID SEARCH (IVFFlat + METADATA SYNOPSES) - NO QUANTIZATION")
    print("=" * 80)

    # Parameters from command line
    NLIST = args.nlist
    NPROBE = args.nprobe
    SEARCH_K = args.search_k
    TOP_K = args.top_k
    USE_GPU = args.use_gpu

    # Check GPU availability
    torch_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    faiss_device = 'GPU' if (USE_GPU and GPU_AVAILABLE) else 'CPU'
    print(f"\nPyTorch device: {torch_device}")
    print(f"FAISS device: {faiss_device}")
    print(f"FAISS GPU available: {GPU_AVAILABLE}")
    print(f"Parameters: nlist={NLIST}, nprobe={NPROBE}, search_k={SEARCH_K}, top_k={TOP_K}")
    print(f"\nNote: IVFFlat stores FULL vectors (no quantization)")
    print("      This gives best recall but uses more memory than IVF-PQ")

    # Load data
    print("\nLoading data...")
    with open('database_set.pkl', 'rb') as f:
        database_data = pickle.load(f)

    with open('query_set_with_specs_filtered.pkl', 'rb') as f:
        query_data = pickle.load(f)

    print(f"✓ Loaded database: {len(database_data['json_data'])} products")
    print(f"✓ Loaded queries: {len(query_data['query_specifications'])} queries")

    # Get embeddings
    embeddings = database_data['embeddings'].astype('float32')
    dimension = embeddings.shape[1]
    print(f"✓ Embedding dimension: {dimension}")

    # Load sentence transformer model
    print(f"\nLoading SentenceTransformer model on {torch_device}...")
    model = SentenceTransformer('all-MiniLM-L6-v2', device=torch_device)
    print("✓ Model loaded")

    # PHASE 1: Build IVFFlat Index
    print("\n" + "=" * 80)
    print("PHASE 1: Building IVFFlat Index (No Quantization)")
    print("=" * 80)

    # Adjust nlist if we have fewer vectors
    actual_nlist = min(NLIST, len(embeddings) // 39)  # FAISS requires at least 39 training vectors per cluster
    if actual_nlist < NLIST:
        print(f"Adjusted nlist from {NLIST} to {actual_nlist} based on dataset size")
        NLIST = actual_nlist

    search_engine = HybridSearchEngineIVFFlat(
        dimension=dimension,
        nlist=NLIST,
        nprobe=NPROBE,
        use_gpu=USE_GPU
    )

    print("Training IVFFlat index (k-means clustering)...")
    train_start = time.time()
    search_engine.train(embeddings)
    train_time = time.time() - train_start
    print(f"✓ Training completed in {train_time:.2f}s")

    # PHASE 2: Add vectors and build metadata synopses
    print("\n" + "=" * 80)
    print("PHASE 2: Adding vectors and building metadata synopses")
    print("=" * 80)

    add_start = time.time()
    search_engine.add(embeddings, database_data['json_data'])
    add_time = time.time() - add_start
    print(f"✓ Added {search_engine.index.ntotal} vectors in {add_time:.2f}s")
    print(f"✓ Built metadata synopses for {len(search_engine.synopsis.cluster_indices)} clusters")

    # Index size
    index_size_mb = search_engine.get_index_size_mb()
    print(f"✓ Index size: {index_size_mb:.2f} MB (full vectors, no compression)")

    # Print synopsis statistics
    print("\nMetadata Synopsis Statistics:")
    print(f"  Clusters with price data: {len(search_engine.synopsis.cluster_price_range)}")
    print(f"  Clusters with rating data: {len(search_engine.synopsis.cluster_rating_range)}")
    print(f"  Clusters with category data: {len(search_engine.synopsis.cluster_categories)}")

    # PHASE 3: Query Time Hybrid Search
    print("\n" + "=" * 80)
    print("PHASE 3: Processing queries with hybrid search")
    print("=" * 80)

    # Pre-compute all query embeddings first (to separate encoding time from search time)
    print("\nPre-computing query embeddings...")
    query_texts = [qs['text_query'] for qs in query_data['query_specifications']]
    encode_start = time.time()
    query_embeddings = model.encode(query_texts, convert_to_numpy=True, show_progress_bar=True)
    encode_time = time.time() - encode_start
    print(f"✓ Encoded {len(query_texts)} queries in {encode_time:.2f}s ({encode_time/len(query_texts)*1000:.2f}ms per query)")

    results = []
    total_clusters_skipped = 0
    total_clusters_searched = 0

    print("\nProcessing queries (search only, encoding pre-computed)...")
    for i, query_spec in enumerate(tqdm(query_data['query_specifications'], desc="Processing queries", unit="query")):

        # Start timing (search only, not encoding)
        start_time = time.time()

        # Use pre-computed embedding
        query_embedding = query_embeddings[i:i+1]

        # 2. Extract filter parameters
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

        # 3. Perform hybrid search
        filtered_products, stats = search_engine.search(
            query_embedding,
            k=TOP_K,
            search_k=SEARCH_K,
            category=category,
            price_min=price_min,
            price_max=price_max,
            min_rating=min_rating,
            max_rating=max_rating,
            min_rating_number=min_rating_number,
            max_rating_number=max_rating_number
        )

        # Get top-20 product IDs
        top_20_product_ids = [p['product_id'] for p in filtered_products[:20]]

        # End timing
        end_time = time.time()
        latency_ms = (end_time - start_time) * 1000

        total_clusters_skipped += stats['clusters_skipped']
        total_clusters_searched += stats['clusters_searched']

        result = {
            'query_id': query_spec['product_id'],
            'top_20_product_ids': top_20_product_ids,
            'hybrid_latency_ms': latency_ms,
            'clusters_searched': stats['clusters_searched'],
            'clusters_skipped': stats['clusters_skipped'],
            'candidates_before_filter': stats['candidates_before_filter'],
            'candidates_after_filter': stats['candidates_after_filter']
        }
        results.append(result)

    # Save results
    print("\n" + "=" * 80)
    print("Saving results...")
    print("=" * 80)

    # Update query specifications with results
    for query_spec, result in zip(query_data['query_specifications'], results):
        query_spec['hybrid_ivfflat_top_20'] = result['top_20_product_ids']
        query_spec['hybrid_ivfflat_latency_ms'] = result['hybrid_latency_ms']
        query_spec['hybrid_ivfflat_clusters_searched'] = result['clusters_searched']
        query_spec['hybrid_ivfflat_clusters_skipped'] = result['clusters_skipped']

    # Save updated query specifications
    output_file = 'query_specifications_hybrid_ivfflat.json'
    with open(output_file, 'w') as f:
        json.dump(query_data['query_specifications'], f, indent=2)
    print(f"✓ Saved updated query specifications to: {output_file}")

    # Statistics
    print("\n" + "=" * 80)
    print("Statistics")
    print("=" * 80)

    latencies = [r['hybrid_latency_ms'] for r in results]
    clusters_searched = [r['clusters_searched'] for r in results]
    clusters_skipped = [r['clusters_skipped'] for r in results]
    candidates_after = [r['candidates_after_filter'] for r in results]

    print(f"\nTotal queries: {len(results)}")

    print(f"\nLatency (ms):")
    print(f"  Mean: {np.mean(latencies):.2f}")
    print(f"  Median: {np.median(latencies):.2f}")
    print(f"  Min: {np.min(latencies):.2f}")
    print(f"  Max: {np.max(latencies):.2f}")
    print(f"  P50: {np.percentile(latencies, 50):.2f}")
    print(f"  P95: {np.percentile(latencies, 95):.2f}")
    print(f"  P99: {np.percentile(latencies, 99):.2f}")

    print(f"\nCluster filtering effectiveness:")
    print(f"  Total clusters probed: {sum(clusters_searched) + sum(clusters_skipped)}")
    print(f"  Clusters searched: {sum(clusters_searched)}")
    print(f"  Clusters skipped: {sum(clusters_skipped)}")
    skip_rate = sum(clusters_skipped) / (sum(clusters_searched) + sum(clusters_skipped)) * 100 if (sum(clusters_searched) + sum(clusters_skipped)) > 0 else 0
    print(f"  Skip rate: {skip_rate:.1f}%")

    print(f"\nResults after filtering:")
    print(f"  Mean: {np.mean(candidates_after):.1f}")
    print(f"  Median: {np.median(candidates_after):.1f}")
    print(f"  Min: {np.min(candidates_after):.0f}")
    print(f"  Max: {np.max(candidates_after):.0f}")

    queries_with_less_than_20 = sum(1 for r in results if r['candidates_after_filter'] < 20)
    print(f"\nQueries with <20 results after filtering: {queries_with_less_than_20} ({queries_with_less_than_20/len(results)*100:.1f}%)")

    # Calculate Recall@K (Hit@K) evaluation
    print("\n" + "=" * 80)
    print("RECALL EVALUATION (vs Ground Truth)")
    print("=" * 80)

    def calculate_recall_at_k(ground_truth: List[str], predicted: List[str], k: int) -> float:
        """Calculate recall@k: proportion of ground truth top-k items found in predicted top-k"""
        if len(ground_truth) == 0:
            return 0.0
        gt_top_k = set(ground_truth[:k])
        pred_top_k = set(predicted[:k])
        intersection = gt_top_k.intersection(pred_top_k)
        return len(intersection) / len(gt_top_k) if len(gt_top_k) > 0 else 0.0

    recall_at_1 = []
    recall_at_5 = []
    recall_at_10 = []
    recall_at_20 = []
    queries_with_ground_truth = 0

    for query_spec, result in zip(query_data['query_specifications'], results):
        ground_truth = query_spec.get('ground_truth', [])
        predicted = result['top_20_product_ids']

        if len(ground_truth) > 0 and len(predicted) > 0:
            recall_at_1.append(calculate_recall_at_k(ground_truth, predicted, 1))
            recall_at_5.append(calculate_recall_at_k(ground_truth, predicted, 5))
            recall_at_10.append(calculate_recall_at_k(ground_truth, predicted, 10))
            recall_at_20.append(calculate_recall_at_k(ground_truth, predicted, 20))
            queries_with_ground_truth += 1

    if len(recall_at_1) > 0:
        print(f"\nRecall metrics ({queries_with_ground_truth} queries with ground truth):")
        print(f"  Recall@1:  {np.mean(recall_at_1):.4f} ({np.mean(recall_at_1)*100:.2f}%)")
        print(f"  Recall@5:  {np.mean(recall_at_5):.4f} ({np.mean(recall_at_5)*100:.2f}%)")
        print(f"  Recall@10: {np.mean(recall_at_10):.4f} ({np.mean(recall_at_10)*100:.2f}%)")
        print(f"  Recall@20: {np.mean(recall_at_20):.4f} ({np.mean(recall_at_20)*100:.2f}%)")

        print(f"\nRecall Distribution:")
        print(f"  Recall@1  - Min: {np.min(recall_at_1):.4f}, Max: {np.max(recall_at_1):.4f}, Median: {np.median(recall_at_1):.4f}")
        print(f"  Recall@5  - Min: {np.min(recall_at_5):.4f}, Max: {np.max(recall_at_5):.4f}, Median: {np.median(recall_at_5):.4f}")
        print(f"  Recall@10 - Min: {np.min(recall_at_10):.4f}, Max: {np.max(recall_at_10):.4f}, Median: {np.median(recall_at_10):.4f}")
        print(f"  Recall@20 - Min: {np.min(recall_at_20):.4f}, Max: {np.max(recall_at_20):.4f}, Median: {np.median(recall_at_20):.4f}")

        perfect_recall_10 = sum(1 for r in recall_at_10 if r == 1.0)
        print(f"\n  Queries with perfect Recall@10: {perfect_recall_10}/{len(recall_at_10)} ({perfect_recall_10/len(recall_at_10)*100:.1f}%)")
    else:
        print("\n⚠ No ground truth available. Run pre_filtering.py first to generate ground truth.")

    # Summary comparison
    print("\n" + "=" * 80)
    print("SUMMARY: IVFFlat (No Quantization)")
    print("=" * 80)
    print(f"  Index Type: IVFFlat (full vectors, no compression)")
    print(f"  Parameters: nlist={NLIST}, nprobe={NPROBE}, search_k={SEARCH_K}")
    print(f"  Index Size: {index_size_mb:.2f} MB")
    print(f"  Mean Latency: {np.mean(latencies):.2f} ms")
    if len(recall_at_10) > 0:
        print(f"  Recall@10: {np.mean(recall_at_10):.4f} ({np.mean(recall_at_10)*100:.2f}%)")

    print("\n" + "=" * 80)
    print("HYBRID SEARCH (IVFFlat) COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
