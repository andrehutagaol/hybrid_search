#!/usr/bin/env python
"""
Filter Query Specifications by Selectivity Distribution

Creates a subset of 500 queries with target distribution:
- 20% Low selectivity (60-100% match): 100 queries
- 35% Medium selectivity (20-40% match): 175 queries
- 30% High selectivity (5-20% match): 150 queries
- 15% Very High selectivity (<5% match): 75 queries
"""

import pickle
import json
import random

def categorize_selectivity(match_percentage: float) -> str:
    """Categorize query selectivity based on match percentage"""
    if match_percentage > 60:
        return "Low (>60% match)"
    elif 20 <= match_percentage <= 60:
        return "Medium (20-60% match)"
    elif 5 <= match_percentage < 20:
        return "High (5-20% match)"
    else:  # < 5%
        return "Very High (<5% match)"

def main():
    print("=" * 80)
    print("FILTERING QUERIES BY SELECTIVITY DISTRIBUTION")
    print("=" * 80)

    # Target distribution
    target_distribution = {
        "Low (>60% match)": 100,
        "Medium (20-60% match)": 175,
        "High (5-20% match)": 150,
        "Very High (<5% match)": 75
    }

    total_queries = sum(target_distribution.values())

    print(f"\nTarget distribution ({total_queries} queries):")
    for category, count in target_distribution.items():
        percentage = (count / total_queries) * 100
        print(f"  {category}: {count} queries ({percentage:.0f}%)")

    # Set random seed
    random.seed(42)

    # Load database to get total size
    print("\nLoading database...")
    with open('database_set.pkl', 'rb') as f:
        database_data = pickle.load(f)

    total_database_size = len(database_data['json_data'])
    print(f"✓ Total database size: {total_database_size} products")

    # Load query specifications
    print("\nLoading query specifications...")
    with open('query_specifications.json', 'r') as f:
        all_query_specs = json.load(f)

    print(f"✓ Loaded {len(all_query_specs)} query specifications")

    # Categorize all queries by selectivity
    print("\nCategorizing queries by selectivity...")
    queries_by_category = {
        "Low (>60% match)": [],
        "Medium (20-60% match)": [],
        "High (5-20% match)": [],
        "Very High (<5% match)": []
    }

    for query_spec in all_query_specs:
        filtered_count = query_spec.get('filtered_count', 0)
        match_percentage = (filtered_count / total_database_size) * 100 if total_database_size > 0 else 0

        selectivity_category = categorize_selectivity(match_percentage)
        queries_by_category[selectivity_category].append(query_spec)

    # Print current distribution
    print("\nCurrent distribution:")
    for category, queries in queries_by_category.items():
        percentage = (len(queries) / len(all_query_specs)) * 100
        print(f"  {category}: {len(queries)} queries ({percentage:.1f}%)")

    # Sample queries from each category
    print("\n" + "=" * 80)
    print("Sampling queries...")
    print("=" * 80)

    selected_queries = []

    for category, target_count in target_distribution.items():
        available_queries = queries_by_category[category]

        if len(available_queries) < target_count:
            print(f"\n⚠ Warning: {category} has only {len(available_queries)} queries, need {target_count}")
            print(f"  Taking all {len(available_queries)} available queries")
            selected = available_queries
        else:
            # Randomly sample target_count queries
            selected = random.sample(available_queries, target_count)
            print(f"\n✓ {category}: Selected {len(selected)}/{len(available_queries)} queries")

        selected_queries.extend(selected)

    # Shuffle the final list
    random.shuffle(selected_queries)

    print(f"\n✓ Total selected queries: {len(selected_queries)}")

    # Save filtered query specifications
    print("\n" + "=" * 80)
    print("Saving filtered query specifications...")
    print("=" * 80)

    output_file = 'query_specifications_filtered.json'
    with open(output_file, 'w') as f:
        json.dump(selected_queries, f, indent=2)
    print(f"✓ Saved filtered query specifications to: {output_file}")

    # Load query_set_with_specs.pkl and update it
    print("\nUpdating query set pickle file...")
    with open('query_set_with_specs.pkl', 'rb') as f:
        query_data = pickle.load(f)

    # Update with filtered specifications
    query_data['query_specifications'] = selected_queries

    # Also filter json_data and embeddings to match selected queries
    selected_product_ids = {q['product_id'] for q in selected_queries}

    # Find indices of selected products
    selected_indices = []
    selected_json_data = []

    for i, product in enumerate(query_data['json_data']):
        if product['product_id'] in selected_product_ids:
            selected_indices.append(i)
            selected_json_data.append(product)

    # Update query_data
    query_data['json_data'] = selected_json_data
    query_data['embeddings'] = query_data['embeddings'][selected_indices]
    query_data['indices'] = query_data['indices'][selected_indices]

    output_pkl = 'query_set_with_specs_filtered.pkl'
    with open(output_pkl, 'wb') as f:
        pickle.dump(query_data, f)
    print(f"✓ Saved filtered query set to: {output_pkl}")

    # Final statistics
    print("\n" + "=" * 80)
    print("FINAL DISTRIBUTION")
    print("=" * 80)

    final_distribution = {}
    for query_spec in selected_queries:
        filtered_count = query_spec.get('filtered_count', 0)
        match_percentage = (filtered_count / total_database_size) * 100 if total_database_size > 0 else 0
        selectivity_category = categorize_selectivity(match_percentage)

        if selectivity_category not in final_distribution:
            final_distribution[selectivity_category] = 0
        final_distribution[selectivity_category] += 1

    print(f"\nActual distribution ({len(selected_queries)} queries):")
    for category in target_distribution.keys():
        count = final_distribution.get(category, 0)
        target = target_distribution[category]
        percentage = (count / len(selected_queries)) * 100
        print(f"  {category}: {count} queries ({percentage:.1f}%) - Target: {target}")

    print("\n" + "=" * 80)
    print("FILTERING COMPLETE")
    print("=" * 80)

    print(f"\nFiles created:")
    print(f"  - {output_file} (500 queries with target distribution)")
    print(f"  - {output_pkl} (updated query set pickle)")

if __name__ == "__main__":
    main()
