#!/usr/bin/env python
"""
Pre-filtering Baseline Search

Logic:
1. Transform text_query using SentenceTransformer
2. Filter metadata using full scan
3. Brute-force search on filtered embeddings using FAISS
4. Record latency and top-20 results as ground truth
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

def metadata_select(df: pd.DataFrame,
                    category: Optional[str] = None,
                    price_min: Optional[float] = None,
                    price_max: Optional[float] = None,
                    min_rating: Optional[float] = None,
                    max_rating: Optional[float] = None,
                    min_rating_number: Optional[float] = None,
                    max_rating_number: Optional[float] = None) -> List[int]:
    """
    Full scan metadata filter
    """
    mask = pd.Series([True] * len(df), index=df.index)

    if category is not None:
        mask &= df.get("main_category", pd.Series([""] * len(df))).fillna("").astype(str) == str(category)

    if price_min is not None:
        mask &= pd.to_numeric(df.get("price", pd.Series([np.nan] * len(df))), errors='coerce') >= float(price_min)

    if price_max is not None:
        mask &= pd.to_numeric(df.get("price", pd.Series([np.nan] * len(df))), errors='coerce') <= float(price_max)

    if min_rating is not None:
        mask &= pd.to_numeric(df.get("average_rating", pd.Series([np.nan] * len(df))), errors='coerce') >= float(min_rating)

    if max_rating is not None:
        mask &= pd.to_numeric(df.get("average_rating", pd.Series([np.nan] * len(df))), errors='coerce') <= float(max_rating)

    if min_rating_number is not None:
        mask &= pd.to_numeric(df.get("rating_number", pd.Series([np.nan] * len(df))), errors='coerce') >= float(min_rating_number)

    if max_rating_number is not None:
        mask &= pd.to_numeric(df.get("rating_number", pd.Series([np.nan] * len(df))), errors='coerce') <= float(max_rating_number)

    return df.index[mask].tolist()


def main():
    print("=" * 80)
    print("PRE-FILTERING BASELINE SEARCH")
    print("=" * 80)

    # Check GPU availability
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")

    # Load data
    print("\nLoading data...")
    with open('database_set.pkl', 'rb') as f:
        database_data = pickle.load(f)

    with open('query_set_with_specs.pkl', 'rb') as f:
        query_data = pickle.load(f)

    print(f"✓ Loaded database: {len(database_data['json_data'])} products")
    print(f"✓ Loaded queries: {len(query_data['query_specifications'])} queries")

    # Create DataFrame for metadata filtering
    df_database = pd.DataFrame(database_data['json_data'])
    df_database.index = database_data['indices']  # Use original indices

    # Load sentence transformer model
    print(f"\nLoading SentenceTransformer model on {device}...")
    model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
    print("✓ Model loaded")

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

        # 2. Filter metadata using full scan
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

        # Apply metadata filter
        filtered_indices = metadata_select(
            df_database,
            category=category,
            price_min=price_min,
            price_max=price_max,
            min_rating=min_rating,
            max_rating=max_rating,
            min_rating_number=min_rating_number,
            max_rating_number=max_rating_number
        )

        if len(filtered_indices) == 0:
            # No results after filtering
            end_time = time.time()
            latency_ms = (end_time - start_time) * 1000

            result = {
                'query_id': query_spec['product_id'],
                'filtered_count': 0,
                'top_20_product_ids': [],
                'pre_filter_latency_ms': latency_ms
            }
            results.append(result)
            continue

        # 3. Brute-force search on filtered embeddings using FAISS
        # Get filtered embeddings
        # Map filtered_indices to positions in database_data['embeddings']
        index_to_position = {orig_idx: pos for pos, orig_idx in enumerate(database_data['indices'])}
        filtered_positions = [index_to_position[idx] for idx in filtered_indices if idx in index_to_position]

        if len(filtered_positions) == 0:
            end_time = time.time()
            latency_ms = (end_time - start_time) * 1000

            result = {
                'query_id': query_spec['product_id'],
                'filtered_count': 0,
                'top_20_product_ids': [],
                'pre_filter_latency_ms': latency_ms
            }
            results.append(result)
            continue

        filtered_embeddings = database_data['embeddings'][filtered_positions]

        # Build FAISS index (brute force - Flat L2)
        dimension = filtered_embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(filtered_embeddings.astype('float32'))

        # Search for top-20
        k = min(20, len(filtered_positions))
        distances, indices = index.search(query_embedding.astype('float32'), k)

        # Map back to product IDs
        top_20_positions = [filtered_positions[i] for i in indices[0]]
        top_20_product_ids = [database_data['json_data'][pos]['product_id'] for pos in top_20_positions]

        # End timing
        end_time = time.time()
        latency_ms = (end_time - start_time) * 1000

        result = {
            'query_id': query_spec['product_id'],
            'filtered_count': len(filtered_indices),
            'top_20_product_ids': top_20_product_ids,
            'pre_filter_latency_ms': latency_ms
        }
        results.append(result)

    # Save results
    print("\n" + "=" * 80)
    print("Saving results...")
    print("=" * 80)

    # Update query specifications with results
    for query_spec, result in zip(query_data['query_specifications'], results):
        query_spec['ground_truth'] = result['top_20_product_ids']
        query_spec['pre_filter_latency_ms'] = result['pre_filter_latency_ms']
        query_spec['filtered_count'] = result['filtered_count']

    # Save updated query specifications
    output_file = 'query_specifications.json'
    with open(output_file, 'w') as f:
        json.dump(query_data['query_specifications'], f, indent=2)
    print(f"✓ Saved updated query specifications to: {output_file}")

    # Save updated pickle
    output_pkl = 'query_set_with_specs.pkl'
    with open(output_pkl, 'wb') as f:
        pickle.dump(query_data, f)
    print(f"✓ Saved updated query set to: {output_pkl}")

    # Statistics
    print("\n" + "=" * 80)
    print("Statistics")
    print("=" * 80)

    latencies = [r['pre_filter_latency_ms'] for r in results]
    filtered_counts = [r['filtered_count'] for r in results]

    print(f"\nTotal queries: {len(results)}")
    print(f"\nLatency (ms):")
    print(f"  Mean: {np.mean(latencies):.2f}")
    print(f"  Median: {np.median(latencies):.2f}")
    print(f"  Min: {np.min(latencies):.2f}")
    print(f"  Max: {np.max(latencies):.2f}")
    print(f"  P95: {np.percentile(latencies, 95):.2f}")

    print(f"\nFiltered count:")
    print(f"  Mean: {np.mean(filtered_counts):.1f}")
    print(f"  Median: {np.median(filtered_counts):.1f}")
    print(f"  Min: {np.min(filtered_counts):.0f}")
    print(f"  Max: {np.max(filtered_counts):.0f}")

    queries_with_no_results = sum(1 for r in results if r['filtered_count'] == 0)
    print(f"\nQueries with no results after filtering: {queries_with_no_results} ({queries_with_no_results/len(results)*100:.1f}%)")

    print("\n" + "=" * 80)
    print("PRE-FILTERING BASELINE SEARCH COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    main()
