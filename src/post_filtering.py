#!/usr/bin/env python
"""
Post-filtering Search

Logic:
1. Transform text_query using SentenceTransformer
2. Find top-k (default 1000) embeddings using FAISS IndexHNSWFlat with efSearch
3. Apply metadata filter on the top-k results
4. Return top-20 products after filtering
5. Record latency
"""

import pickle
import json
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
import faiss
import time
from typing import Optional, List
from tqdm import tqdm

def metadata_filter(products: List[dict],
                    category: Optional[str] = None,
                    price_min: Optional[float] = None,
                    price_max: Optional[float] = None,
                    min_rating: Optional[float] = None,
                    max_rating: Optional[float] = None,
                    min_rating_number: Optional[float] = None,
                    max_rating_number: Optional[float] = None) -> List[dict]:
    """
    Filter products based on metadata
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


def main():
    print("=" * 80)
    print("POST-FILTERING SEARCH")
    print("=" * 80)

    # Parameters
    TOP_K = 1000  # Number of candidates to retrieve before filtering
    EF_SEARCH = 200  # efSearch parameter for HNSW
    M = 32  # Number of connections per layer in HNSW

    # Check GPU availability
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    print(f"Parameters: top_k={TOP_K}, efSearch={EF_SEARCH}, M={M}")

    # Load data
    print("\nLoading data...")
    with open('database_set.pkl', 'rb') as f:
        database_data = pickle.load(f)

    with open('query_set_with_specs_filtered.pkl', 'rb') as f:
        query_data = pickle.load(f)

    print(f"✓ Loaded database: {len(database_data['json_data'])} products")
    print(f"✓ Loaded queries: {len(query_data['query_specifications'])} queries")

    # Load sentence transformer model
    print(f"\nLoading SentenceTransformer model on {device}...")
    model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
    print("✓ Model loaded")

    # Build HNSW index
    print("\nBuilding HNSW index...")
    dimension = database_data['embeddings'].shape[1]
    index = faiss.IndexHNSWFlat(dimension, M)
    index.hnsw.efSearch = EF_SEARCH

    # Add embeddings to index
    embeddings_float32 = database_data['embeddings'].astype('float32')
    index.add(embeddings_float32)
    print(f"✓ HNSW index built with {index.ntotal} vectors")

    # Process each query
    print("\n" + "=" * 80)
    print("Processing queries...")
    print("=" * 80)

    results = []

    for query_spec in tqdm(query_data['query_specifications'], desc="Processing queries", unit="query"):

        # Start timing
        start_time = time.time()

        # 1. Transform text_query using SentenceTransformer
        text_query = query_spec['text_query']
        query_embedding = model.encode([text_query], convert_to_numpy=True)

        # 2. Find top-k embeddings using HNSW
        k = min(TOP_K, index.ntotal)
        distances, indices = index.search(query_embedding.astype('float32'), k)

        # Get top-k products
        top_k_positions = indices[0]
        top_k_products = [database_data['json_data'][pos] for pos in top_k_positions]

        # 3. Apply metadata filter
        filters = query_spec.get('filters', {})

        # Extract filter parameters
        category = filters.get('main_category')

        # Average rating
        avg_rating_filter = filters.get('average_rating', {})
        min_rating = avg_rating_filter.get('min') if isinstance(avg_rating_filter, dict) else None
        max_rating = avg_rating_filter.get('max') if isinstance(avg_rating_filter, dict) else None

        # Rating number
        rating_num_filter = filters.get('rating_number', {})
        min_rating_number = rating_num_filter.get('min') if isinstance(rating_num_filter, dict) else None
        max_rating_number = rating_num_filter.get('max') if isinstance(rating_num_filter, dict) else None

        # Price
        price_filter = filters.get('price', {})
        price_min = price_filter.get('min') if isinstance(price_filter, dict) else None
        price_max = price_filter.get('max') if isinstance(price_filter, dict) else None

        # Filter top-k products
        filtered_products = metadata_filter(
            top_k_products,
            category=category,
            price_min=price_min,
            price_max=price_max,
            min_rating=min_rating,
            max_rating=max_rating,
            min_rating_number=min_rating_number,
            max_rating_number=max_rating_number
        )

        # 4. Get top-20 products
        top_20_products = filtered_products[:20]
        top_20_product_ids = [p['product_id'] for p in top_20_products]

        # End timing
        end_time = time.time()
        latency_ms = (end_time - start_time) * 1000

        result = {
            'query_id': query_spec['product_id'],
            'top_k_count': len(top_k_products),
            'filtered_count': len(filtered_products),
            'top_20_product_ids': top_20_product_ids,
            'post_filter_latency_ms': latency_ms
        }
        results.append(result)

    # Save results
    print("\n" + "=" * 80)
    print("Saving results...")
    print("=" * 80)

    # Update query specifications with results
    for query_spec, result in zip(query_data['query_specifications'], results):
        query_spec['post_filter_top_20'] = result['top_20_product_ids']
        query_spec['post_filter_latency_ms'] = result['post_filter_latency_ms']
        query_spec['post_filter_filtered_count'] = result['filtered_count']

    # Save updated query specifications
    output_file = 'query_specifications_filtered.json'
    with open(output_file, 'w') as f:
        json.dump(query_data['query_specifications'], f, indent=2)
    print(f"✓ Saved updated query specifications to: {output_file}")

    # Save updated pickle
    output_pkl = 'query_set_with_specs_filtered.pkl'
    with open(output_pkl, 'wb') as f:
        pickle.dump(query_data, f)
    print(f"✓ Saved updated query set to: {output_pkl}")

    # Statistics
    print("\n" + "=" * 80)
    print("Statistics")
    print("=" * 80)

    latencies = [r['post_filter_latency_ms'] for r in results]
    filtered_counts = [r['filtered_count'] for r in results]

    print(f"\nTotal queries: {len(results)}")
    print(f"\nLatency (ms):")
    print(f"  Mean: {np.mean(latencies):.2f}")
    print(f"  Median: {np.median(latencies):.2f}")
    print(f"  Min: {np.min(latencies):.2f}")
    print(f"  Max: {np.max(latencies):.2f}")
    print(f"  P95: {np.percentile(latencies, 95):.2f}")

    print(f"\nFiltered count (after metadata filter on top-{TOP_K}):")
    print(f"  Mean: {np.mean(filtered_counts):.1f}")
    print(f"  Median: {np.median(filtered_counts):.1f}")
    print(f"  Min: {np.min(filtered_counts):.0f}")
    print(f"  Max: {np.max(filtered_counts):.0f}")

    queries_with_less_than_20 = sum(1 for r in results if r['filtered_count'] < 20)
    print(f"\nQueries with <20 results after filtering: {queries_with_less_than_20} ({queries_with_less_than_20/len(results)*100:.1f}%)")

    print("\n" + "=" * 80)
    print("POST-FILTERING SEARCH COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    main()
