#!/usr/bin/env python
"""
Generate query specifications for the query set
"""

import pickle
import json
import numpy as np
import random

def main():
    print("=" * 80)
    print("GENERATING QUERY SPECIFICATIONS")
    print("=" * 80)

    # Set random seed for reproducibility
    random.seed(42)
    np.random.seed(42)

    # Load query set
    print("\nLoading query set...")
    with open('query_set.pkl', 'rb') as f:
        query_data = pickle.load(f)

    # Load category statistics
    print("Loading category statistics...")
    with open('category_statistics.json', 'r') as f:
        category_stats = json.load(f)

    print(f"✓ Loaded {len(query_data['json_data'])} queries")
    print(f"✓ Loaded statistics for {len(category_stats)} categories")

    # Generate query specifications
    print("\n" + "=" * 80)
    print("Generating query specifications...")
    print("=" * 80)

    queries_with_filters = []

    for idx, product in enumerate(query_data['json_data']):
        # Build text query (title + description + details)
        text_parts = []

        if product.get('title'):
            text_parts.append(str(product['title']))

        if product.get('description'):
            if isinstance(product['description'], list):
                text_parts.append(' '.join(str(d) for d in product['description']))
            else:
                text_parts.append(str(product['description']))

        if product.get('details'):
            if isinstance(product['details'], dict):
                details_text = ' '.join(f"{k}: {v}" for k, v in product['details'].items())
                text_parts.append(details_text)
            elif isinstance(product['details'], list):
                text_parts.append(' '.join(str(d) for d in product['details']))
            else:
                text_parts.append(str(product['details']))

        text_query = ' '.join(text_parts)

        # Get category
        category = product.get('main_category', 'Unknown')

        # Get category stats
        cat_stats = category_stats.get(category, {})

        # Initialize query filters
        query_spec = {
            'product_id': product.get('product_id'),
            'text_query': text_query,
            'filters': {}
        }

        # Main category filter (optional, 40% chance, skip if null/Unknown)
        if random.random() < 0.4 and category and category != 'Unknown' and category != '':
            query_spec['filters']['main_category'] = category

        # Average rating filter (optional, 40% chance, skip if null)
        if random.random() < 0.4 and product.get('average_rating') is not None and product.get('average_rating') != '':
            rating = product['average_rating']
            rating_stats = cat_stats.get('average_rating')

            if rating_stats and rating_stats.get('min') is not None:
                # Create range based on product's rating and category stats
                stat_min = rating_stats['min']
                stat_max = rating_stats['max']
                p25 = rating_stats['p25']
                p75 = rating_stats['p75']

                # Determine range type
                if rating <= p25:
                    # Low rating - use >= rating or <= rating
                    if random.random() < 0.5:
                        query_spec['filters']['average_rating'] = {'min': rating}
                    else:
                        query_spec['filters']['average_rating'] = {'max': min(rating, p75)}
                elif rating >= p75:
                    # High rating - use >= rating or <= rating
                    if random.random() < 0.7:
                        query_spec['filters']['average_rating'] = {'min': max(rating, p25)}
                    else:
                        query_spec['filters']['average_rating'] = {'max': rating}
                else:
                    # Mid rating - create range around it
                    min_val = max(stat_min, rating - 0.5)
                    max_val = min(stat_max, rating + 0.5)
                    query_spec['filters']['average_rating'] = {'min': min_val, 'max': max_val}

        # Rating number filter (optional, 40% chance, skip if null)
        if random.random() < 0.4 and product.get('rating_number') is not None and product.get('rating_number') != '':
            rating_num = product['rating_number']
            rating_num_stats = cat_stats.get('rating_number')

            if rating_num_stats and rating_num_stats.get('min') is not None:
                stat_min = rating_num_stats['min']
                stat_max = rating_num_stats['max']
                p25 = rating_num_stats['p25']
                p75 = rating_num_stats['p75']

                # Determine range type
                if rating_num <= p25:
                    # Low rating count
                    if random.random() < 0.5:
                        query_spec['filters']['rating_number'] = {'min': rating_num}
                    else:
                        query_spec['filters']['rating_number'] = {'max': min(rating_num, p75)}
                elif rating_num >= p75:
                    # High rating count
                    if random.random() < 0.7:
                        query_spec['filters']['rating_number'] = {'min': max(rating_num, p25)}
                    else:
                        query_spec['filters']['rating_number'] = {'max': rating_num}
                else:
                    # Mid rating count
                    min_val = max(stat_min, rating_num * 0.5)
                    max_val = min(stat_max, rating_num * 1.5)
                    query_spec['filters']['rating_number'] = {'min': min_val, 'max': max_val}

        # Price filter (optional, 40% chance, skip if null)
        if random.random() < 0.4 and product.get('price') is not None and product.get('price') != '':
            price = product['price']
            price_stats = cat_stats.get('price')

            if price_stats and price_stats.get('min') is not None:
                stat_min = price_stats['min']
                stat_max = price_stats['max']
                p5 = price_stats['p5']
                p25 = price_stats['p25']
                p75 = price_stats['p75']
                p95 = price_stats['p95']

                # Determine range type based on product price vs category stats
                if price < p5:
                    # Very low price - use >= price or create range from price
                    if random.random() < 0.6:
                        query_spec['filters']['price'] = {'min': price}
                    else:
                        query_spec['filters']['price'] = {'max': min(price * 2, p25)}
                elif price > p95:
                    # Very high price - use <= price or create range to price
                    if random.random() < 0.6:
                        query_spec['filters']['price'] = {'max': price}
                    else:
                        query_spec['filters']['price'] = {'min': max(price * 0.5, p75)}
                elif price <= p25:
                    # Low price
                    if random.random() < 0.5:
                        query_spec['filters']['price'] = {'min': price, 'max': p75}
                    else:
                        query_spec['filters']['price'] = {'max': p25}
                elif price >= p75:
                    # High price
                    if random.random() < 0.5:
                        query_spec['filters']['price'] = {'min': p25, 'max': price}
                    else:
                        query_spec['filters']['price'] = {'min': p75}
                else:
                    # Mid price - create range around it
                    range_pct = random.uniform(0.2, 0.5)
                    min_val = max(stat_min, price * (1 - range_pct))
                    max_val = min(stat_max, price * (1 + range_pct))
                    query_spec['filters']['price'] = {'min': min_val, 'max': max_val}

        queries_with_filters.append(query_spec)

        # Print sample queries
        if idx < 5:
            print(f"\nSample Query {idx + 1}:")
            print(f"  Product ID: {query_spec['product_id']}")
            print(f"  Text Query: {query_spec['text_query'][:80]}...")
            print(f"  Filters:")
            for filter_name, filter_value in query_spec['filters'].items():
                if isinstance(filter_value, dict):
                    print(f"    {filter_name}: {filter_value}")
                else:
                    print(f"    {filter_name}: {filter_value}")

    # Save queries with filters
    print("\n" + "=" * 80)
    print("Saving query specifications...")
    print("=" * 80)

    # Save as JSON
    queries_file = "query_specifications.json"
    with open(queries_file, 'w') as f:
        json.dump(queries_with_filters, f, indent=2)
    print(f"✓ Saved query specifications to: {queries_file}")

    # Update query_set.pkl to include query specifications
    query_data['query_specifications'] = queries_with_filters

    query_pkl_file = "query_set_with_specs.pkl"
    with open(query_pkl_file, 'wb') as f:
        pickle.dump(query_data, f)
    print(f"✓ Saved updated query set to: {query_pkl_file}")

    # Statistics
    print("\n" + "=" * 80)
    print("Query Filter Statistics")
    print("=" * 80)

    total_queries = len(queries_with_filters)
    category_filters = sum(1 for q in queries_with_filters if 'main_category' in q['filters'])
    rating_filters = sum(1 for q in queries_with_filters if 'average_rating' in q['filters'])
    rating_num_filters = sum(1 for q in queries_with_filters if 'rating_number' in q['filters'])
    price_filters = sum(1 for q in queries_with_filters if 'price' in q['filters'])

    print(f"\nTotal queries: {total_queries}")
    print(f"Queries with main_category filter: {category_filters} ({category_filters/total_queries*100:.1f}%)")
    print(f"Queries with average_rating filter: {rating_filters} ({rating_filters/total_queries*100:.1f}%)")
    print(f"Queries with rating_number filter: {rating_num_filters} ({rating_num_filters/total_queries*100:.1f}%)")
    print(f"Queries with price filter: {price_filters} ({price_filters/total_queries*100:.1f}%)")

    print("\n" + "=" * 80)
    print("QUERY GENERATION COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    main()
