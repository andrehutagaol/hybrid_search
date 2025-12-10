#!/usr/bin/env python
"""
Query Selectivity Analysis

Analyzes query selectivity by comparing filtered_count with total database size.
Groups queries into selectivity buckets:
- Low (60-80% match)
- Medium (20-40% match)
- High (5-15% match)
- Very High (<5% match)
"""

import pickle
import json
import pandas as pd

def categorize_selectivity(match_percentage: float) -> str:
    """
    Categorize query selectivity based on match percentage
    """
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
    print("QUERY SELECTIVITY ANALYSIS")
    print("=" * 80)

    # Load data
    print("\nLoading data...")
    with open('database_set.pkl', 'rb') as f:
        database_data = pickle.load(f)

    with open('query_specifications_filtered.json', 'r') as f:
        query_specs = json.load(f)

    total_database_size = len(database_data['json_data'])
    print(f"✓ Total database size: {total_database_size} products")
    print(f"✓ Total queries: {len(query_specs)} queries")

    # Analyze each query
    print("\nAnalyzing query selectivity...")

    results = []
    for query_spec in query_specs:
        filtered_count = query_spec.get('filtered_count', 0)
        match_percentage = (filtered_count / total_database_size) * 100 if total_database_size > 0 else 0

        selectivity_category = categorize_selectivity(match_percentage)

        result = {
            'query_id': query_spec['product_id'],
            'filtered_count': filtered_count,
            'total_count': total_database_size,
            'match_percentage': match_percentage,
            'selectivity_category': selectivity_category
        }
        results.append(result)

    # Convert to DataFrame for analysis
    df = pd.DataFrame(results)

    # Group by selectivity category
    print("\n" + "=" * 80)
    print("SELECTIVITY DISTRIBUTION")
    print("=" * 80)

    selectivity_counts = df['selectivity_category'].value_counts().sort_index()

    # Define order for categories
    category_order = [
        "Very High (<5% match)",
        "High (5-20% match)",
        "Medium (20-60% match)",
        "Low (>60% match)"
    ]

    print("\nQuery count by selectivity category:")
    print("-" * 80)
    for category in category_order:
        count = selectivity_counts.get(category, 0)
        percentage = (count / len(results)) * 100 if len(results) > 0 else 0
        print(f"{category:30s}: {count:4d} queries ({percentage:5.1f}%)")

    # Statistics by selectivity category
    print("\n" + "=" * 80)
    print("STATISTICS BY SELECTIVITY CATEGORY")
    print("=" * 80)

    for category in category_order:
        if category not in df['selectivity_category'].values:
            continue

        category_df = df[df['selectivity_category'] == category]

        print(f"\n{category}")
        print("-" * 80)
        print(f"  Count: {len(category_df)} queries")
        print(f"  Match percentage:")
        print(f"    Mean:   {category_df['match_percentage'].mean():6.2f}%")
        print(f"    Median: {category_df['match_percentage'].median():6.2f}%")
        print(f"    Min:    {category_df['match_percentage'].min():6.2f}%")
        print(f"    Max:    {category_df['match_percentage'].max():6.2f}%")
        print(f"  Filtered count:")
        print(f"    Mean:   {category_df['filtered_count'].mean():8.1f}")
        print(f"    Median: {category_df['filtered_count'].median():8.1f}")
        print(f"    Min:    {category_df['filtered_count'].min():8.0f}")
        print(f"    Max:    {category_df['filtered_count'].max():8.0f}")

    # Save results
    print("\n" + "=" * 80)
    print("SAVING RESULTS")
    print("=" * 80)

    output_file = 'query_selectivity_analysis.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"✓ Saved analysis results to: {output_file}")

    # Save summary statistics
    summary = {
        'total_queries': len(results),
        'total_database_size': total_database_size,
        'selectivity_distribution': {
            category: {
                'count': int(selectivity_counts.get(category, 0)),
                'percentage': float((selectivity_counts.get(category, 0) / len(results)) * 100)
            }
            for category in category_order
        },
        'statistics_by_category': {}
    }

    for category in category_order:
        if category not in df['selectivity_category'].values:
            continue

        category_df = df[df['selectivity_category'] == category]

        summary['statistics_by_category'][category] = {
            'count': int(len(category_df)),
            'match_percentage': {
                'mean': float(category_df['match_percentage'].mean()),
                'median': float(category_df['match_percentage'].median()),
                'min': float(category_df['match_percentage'].min()),
                'max': float(category_df['match_percentage'].max())
            },
            'filtered_count': {
                'mean': float(category_df['filtered_count'].mean()),
                'median': float(category_df['filtered_count'].median()),
                'min': int(category_df['filtered_count'].min()),
                'max': int(category_df['filtered_count'].max())
            }
        }

    summary_file = 'query_selectivity_summary.json'
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"✓ Saved summary statistics to: {summary_file}")

    print("\n" + "=" * 80)
    print("QUERY SELECTIVITY ANALYSIS COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    main()
