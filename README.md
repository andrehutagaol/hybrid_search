# Hybrid Vector Search with Metadata Synopses

A final project part of the CS 6400 Database Systems Concepts and Design course at Georgia Tech

## Project Overview

This project addresses a common product search scenario on e-commerce platforms like Amazon: users want to find products using both **free-text descriptions** and **metadata filters**. For example, a user might search for *"a tumbler that has flowers motive in it"* while also filtering by category (Home & Kitchen), minimum rating (4+ stars), and price range ($10-$30).

Traditional approaches either:
- Filter by metadata first, then search text (slow for broad filters)
- Search by text similarity first, then filter (may miss relevant results)

We implement and benchmark three approaches for this **filtered vector similarity search** problem:

1. **Pre-filtering (Baseline)**: Filter metadata first, then perform brute-force vector search on filtered subset
2. **Post-filtering (Baseline)**: Find top-k similar vectors first using HNSW, then filter by metadata
3. **Hybrid Search (Our Approach)**: Combine IVF/IVF-PQ clustering with metadata synopses for cluster-level pruning

The hybrid approach uses **metadata synopses** - per-cluster summaries of min/max values for numeric attributes (price, rating, rating_number) and category sets - to skip entire clusters that cannot contain matching results, achieving similar recall to pre-filtering with significantly lower latency.

## Dataset

Uses the [Amazon Product Dataset](https://amazon-reviews-2023.github.io/) with the following attributes:
- **Text**: title, description, details (embedded using `all-MiniLM-L6-v2`)
- **Metadata filters**: main_category, average_rating, rating_number, price

## Pipeline

### Step 1: Load and Embed Data

```bash
python data_loader.py
```

**[data_loader.py](src/data_loader.py)** - Loads Amazon product metadata and generates vector embeddings.

- Reads product JSON files from the `data/` directory
- Extracts key attributes: title, description, details, category, rating, price
- Combines text fields and encodes using SentenceTransformer (`all-MiniLM-L6-v2`)
- Outputs embeddings as numpy arrays (384-dimensional vectors)

### Step 2: Split Dataset

```bash
python split_dataset.py
```

**[split_dataset.py](src/split_dataset.py)** - Splits data into query (10%) and database (90%) sets.

- Creates 5,000 query products and ~145,000 database products
- Saves embeddings and metadata as pickle files
- Generates category statistics (min/max/percentiles for each attribute)
- Ensures no overlap between query and database sets

**Output files:**
- `query_set.pkl` - Query embeddings and metadata
- `database_set.pkl` - Database embeddings and metadata
- `category_statistics.json` - Per-category statistics for filter generation

### Step 3: Generate Query Specifications

```bash
python generate_queries.py
```

**[generate_queries.py](src/generate_queries.py)** - Generates filter specifications for each query.

- Creates realistic filter combinations based on category statistics
- Each filter has ~40% probability of being applied
- Filter types:
  - `main_category`: Exact match (e.g., "Electronics")
  - `average_rating`: Range filter (e.g., min: 4.0, max: 5.0)
  - `rating_number`: Range filter (e.g., min: 100)
  - `price`: Range filter (e.g., min: 10.0, max: 50.0)

**Output:** `query_specifications.json`, `query_set_with_specs.pkl`

### Step 4: Run Baseline - Pre-filtering

```bash
python pre_filtering.py
```

**[pre_filtering.py](src/pre_filtering.py)** - Pre-filtering baseline search.

**Algorithm:**
1. Encode text query using SentenceTransformer
2. Full-scan metadata filter on entire database
3. Build FAISS Flat (brute-force) index on filtered embeddings
4. Return top-20 results

**Characteristics:**
- Exact results (ground truth)
- Slow for low-selectivity filters
- Fast for high-selectivity filters that eliminate most data

**Output:** Updates `query_specifications.json` with `ground_truth` (top-20 product IDs) and `pre_filter_latency_ms`

### Step 5: Run Baseline - Post-filtering

```bash
python post_filtering.py
```

**[post_filtering.py](src/post_filtering.py)** - Post-filtering baseline search using HNSW.

**Algorithm:**
1. Build HNSW index on all database embeddings (one-time)
2. For each query:
   - Encode text query
   - Retrieve top-1000 candidates using HNSW (efSearch=200, M=32)
   - Apply metadata filters to candidates
   - Return top-20 filtered results

**Characteristics:**
- Fast approximate nearest neighbor search
- May miss results if top-k doesn't include matching items
- Independent of filter selectivity

**Parameters:**
- `TOP_K = 1000` - Candidates before filtering
- `EF_SEARCH = 200` - HNSW search expansion factor
- `M = 32` - HNSW connections per layer

### Step 6: Run Hybrid Search (IVF-PQ with Grid Search)

```bash
python hybrid_search_grid.py [--resume] [--start N]
```

**[hybrid_search_grid.py](src/hybrid_search_grid.py)** - Hybrid search with IVF-PQ and parameter tuning.

**Algorithm:**
1. Build IVF-PQ index (clustering + product quantization)
2. Compute cluster assignments for all vectors
3. Build metadata synopses per cluster:
   - Price range: (min, max)
   - Rating range: (min, max)
   - Rating count range: (min, max)
   - Categories: set of category names
4. At query time:
   - Find nearest `nprobe` clusters
   - **Cluster pruning**: Skip clusters whose metadata ranges don't overlap with query filters
   - Search remaining clusters
   - Post-filter individual results

**Parameter Grid:**
- `nlist`: [50, 100, 200, 500] - Number of IVF clusters
- `nprobe`: [5, 10, 20, 50, 100] - Clusters searched per query
- `m`: [8, 16, 32] - PQ subvector count (compressed size = m bytes)

**Output:** `hybrid_search_grid_results.json` with latency and recall metrics for each configuration

### Step 7: Run Hybrid Search (IVFFlat - No Quantization)

```bash
python hybrid_search_ivfflat.py --nlist 100 --nprobe 10 --search_k 1000
```

**[hybrid_search_ivfflat.py](src/hybrid_search_ivfflat.py)** - Hybrid search with IVFFlat (full vectors, no compression).

Same algorithm as IVF-PQ but stores full float32 vectors instead of compressed codes:
- Higher memory usage
- Better recall (no quantization error)
- Best possible recall for clustering-based search

**Parameters:**
- `--nlist`: Number of IVF clusters (default: 100)
- `--nprobe`: Clusters to search (default: 10)
- `--search_k`: Candidates before filtering (default: 1000)
- `--use_gpu`: Enable GPU acceleration for FAISS

## Metadata Synopses

The key innovation is **cluster-level metadata filtering**. Each cluster stores a synopsis:

```python
class MetadataSynopsis:
    cluster_price_range: Dict[int, tuple]      # cid -> (min_price, max_price)
    cluster_rating_range: Dict[int, tuple]     # cid -> (min_rating, max_rating)
    cluster_rating_number_range: Dict[int, tuple]
    cluster_categories: Dict[int, Set[str]]    # cid -> {"Electronics", "Books", ...}
```

**Cluster Pruning Logic:**
- Category filter: Skip if category not in cluster's category set
- Range filters: Skip if cluster's range doesn't overlap query range
  - e.g., if query requires `price >= 100` but cluster's max price is 50, skip the cluster

## Evaluation Metrics

- **Latency**: Mean, median, P95, P99 query time (ms)
- **Recall@K**: Proportion of ground truth top-K items found in predicted top-K
  - Recall@1, Recall@5, Recall@10, Recall@20
- **Cluster Skip Rate**: Percentage of clusters pruned by metadata synopses

## Dependencies

```
numpy
pandas
torch
sentence-transformers
faiss-cpu  # or faiss-gpu
scikit-learn
tqdm
```

## Project Structure

```
src/
├── data_loader.py              # Load data and generate embeddings
├── split_dataset.py            # Split into query/database sets
├── generate_queries.py         # Generate filter specifications
├── pre_filtering.py            # Baseline: filter first, then search
├── post_filtering.py           # Baseline: search first, then filter
├── hybrid_search_grid.py       # Our approach: IVF-PQ + metadata synopses
├── hybrid_search_ivfflat.py    # Our approach: IVFFlat + metadata synopses
├── data/                       # Amazon product metadata (not included)
├── *.pkl                       # Serialized datasets and embeddings
└── *.json                      # Query specifications and results
```

## Results

**See [`results_summary.ipynb`](src/results_summary.ipynb) for a complete analysis with visualizations.**

Key findings:
- Hybrid search achieves comparable recall to pre-filtering with significantly lower latency
- Metadata synopses enable 10-30% cluster skip rate depending on filter selectivity