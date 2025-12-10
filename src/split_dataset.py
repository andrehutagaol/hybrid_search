#!/usr/bin/env python
"""
Split dataset into 10% query and 90% database sets
"""

import numpy as np
from data_loader import DataSet
from sklearn.model_selection import train_test_split
import pickle
import json
import torch

def main():
    print("=" * 80)
    print("DATASET SPLITTING: 10% Query, 90% Database")
    print("=" * 80)

    # Check GPU availability
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")

    # Load dataset
    print("\nLoading dataset...")
    dataset = DataSet(directory="data/", num=150000, device=device)

    total_size = len(dataset.json_data)
    print(f"✓ Loaded {total_size} products")
    print(f"✓ Embedding shape: {dataset.vector_embeddings.shape}")

    # Set random seed for reproducibility
    np.random.seed(42)

    # Split indices
    print("\n" + "=" * 80)
    print("Splitting dataset...")
    print("=" * 80)

    indices = np.arange(total_size)

    # 5000 for queries, rest for database
    query_size = 5000
    query_indices, database_indices = train_test_split(
        indices,
        train_size=query_size,
        random_state=42,
        shuffle=True
    )

    print(f"\nTotal dataset size: {total_size}")
    print(f"Query set size: {len(query_indices)} ({len(query_indices)/total_size*100:.2f}%)")
    print(f"Database set size: {len(database_indices)} ({len(database_indices)/total_size*100:.1f}%)")

    # Split data
    query_data = {
        'json_data': [dataset.json_data[i] for i in query_indices],
        'embeddings': dataset.vector_embeddings[query_indices],
        'indices': query_indices
    }

    database_data = {
        'json_data': [dataset.json_data[i] for i in database_indices],
        'embeddings': dataset.vector_embeddings[database_indices],
        'indices': database_indices
    }

    # Save splits
    print("\n" + "=" * 80)
    print("Saving splits...")
    print("=" * 80)

    # Save query set
    query_file = "query_set.pkl"
    with open(query_file, 'wb') as f:
        pickle.dump(query_data, f)
    print(f"✓ Saved query set to: {query_file}")
    print(f"  - {len(query_data['json_data'])} products")
    print(f"  - Embeddings shape: {query_data['embeddings'].shape}")

    # Save database set
    database_file = "database_set.pkl"
    with open(database_file, 'wb') as f:
        pickle.dump(database_data, f)
    print(f"\n✓ Saved database set to: {database_file}")
    print(f"  - {len(database_data['json_data'])} products")
    print(f"  - Embeddings shape: {database_data['embeddings'].shape}")

    # Save as JSON for inspection (optional, without embeddings)
    query_json_file = "query_set.json"
    with open(query_json_file, 'w') as f:
        json.dump(query_data['json_data'], f, indent=2)
    print(f"\n✓ Saved query metadata to: {query_json_file}")

    database_json_file = "database_set.json"
    with open(database_json_file, 'w') as f:
        json.dump(database_data['json_data'], f, indent=2)
    print(f"✓ Saved database metadata to: {database_json_file}")

    # Calculate and save category statistics
    print("\n" + "=" * 80)
    print("Calculating category statistics...")
    print("=" * 80)

    import pandas as pd

    def calculate_stats(series):
        """Calculate statistics for a numeric column"""
        numeric_series = pd.to_numeric(series, errors='coerce')
        clean_series = numeric_series.dropna()

        if len(clean_series) == 0:
            return None

        return {
            'count': int(len(clean_series)),
            'mean': float(clean_series.mean()),
            'std': float(clean_series.std()),
            'min': float(clean_series.min()),
            'p5': float(clean_series.quantile(0.05)),
            'p25': float(clean_series.quantile(0.25)),
            'p50': float(clean_series.quantile(0.50)),
            'p75': float(clean_series.quantile(0.75)),
            'p95': float(clean_series.quantile(0.95)),
            'max': float(clean_series.max())
        }

    df = pd.DataFrame(dataset.json_data)
    categories_list = df['main_category'].unique()

    category_stats = {}
    for category in categories_list:
        category_df = df[df['main_category'] == category]

        category_stats[category] = {
            'count': len(category_df),
            'average_rating': calculate_stats(category_df['average_rating']),
            'rating_number': calculate_stats(category_df['rating_number']),
            'price': calculate_stats(category_df['price'])
        }

    # Save category statistics
    stats_file = "category_statistics.json"
    with open(stats_file, 'w') as f:
        json.dump(category_stats, f, indent=2)
    print(f"✓ Saved category statistics to: {stats_file}")

    # Verify splits
    print("\n" + "=" * 80)
    print("Verification")
    print("=" * 80)

    # Load and verify
    with open(query_file, 'rb') as f:
        loaded_query = pickle.load(f)
    with open(database_file, 'rb') as f:
        loaded_database = pickle.load(f)

    print(f"\n✓ Query set loaded successfully")
    print(f"  - Products: {len(loaded_query['json_data'])}")
    print(f"  - Embeddings: {loaded_query['embeddings'].shape}")

    print(f"\n✓ Database set loaded successfully")
    print(f"  - Products: {len(loaded_database['json_data'])}")
    print(f"  - Embeddings: {loaded_database['embeddings'].shape}")

    # Check no overlap
    query_set = set(query_indices)
    database_set = set(database_indices)
    overlap = query_set.intersection(database_set)

    if len(overlap) == 0:
        print(f"\n✓ No overlap between query and database sets")
    else:
        print(f"\n✗ WARNING: {len(overlap)} overlapping indices found!")

    print("\n" + "=" * 80)
    print("SPLITTING COMPLETE")
    print("=" * 80)

    print("\nFiles created:")
    print(f"  1. {query_file} - Query set with embeddings (pickle)")
    print(f"  2. {database_file} - Database set with embeddings (pickle)")
    print(f"  3. {query_json_file} - Query metadata only (JSON)")
    print(f"  4. {database_json_file} - Database metadata only (JSON)")
    print(f"  5. {stats_file} - Category statistics (JSON)")

    print("\nTo load the splits in your code:")
    print("```python")
    print("import pickle")
    print("with open('query_set.pkl', 'rb') as f:")
    print("    query_data = pickle.load(f)")
    print("with open('database_set.pkl', 'rb') as f:")
    print("    database_data = pickle.load(f)")
    print("```")

if __name__ == "__main__":
    main()
