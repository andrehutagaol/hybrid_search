import numpy as np
from sentence_transformers import SentenceTransformer
import json
import os
import torch

class DataSet:
    # currently unused, but may be useful in future?
    categories = [
        'All_Beauty', 'Amazon_Fashion', 'Appliances', 'Arts_Crafts_and_Sewing',
        'Automotive', 'Baby_Products', 'Beauty_and_Personal_Care', 'Books',
        'CDs_and_Vinyl', 'Cell_Phones_and_Accesssories', 'Clothing_Shoes_and_Jewelry',
        'Digital_Music', 'Electronics', 'Gift_Cards', 'Grocery_and_Gourmet_Food',
        'Handmade_Products', 'Health_and_Household', 'Health_and_Personal_Care',
        'Home_and_Kitchen', 'Industrial_and_Scientific', 'Kindle_Store',
        'Magazine_Subscriptions', 'Movies_and_TV', 'Musical_Instruments',
        'Office_Products', 'Patio_Lawn_and_Garden', 'Pet_Supplies', 'Software',
        'Sports_and_Outdoors', 'Subscription_Boxes', 'Tools_and_Home_Improvement',
        'Toys_and_Games', 'Video_Games', 'Unknown']

    # the keys that we care about
    keep_keys = (
        'title', 'description', 'details', 'main_category', 'average_rating',
        'rating_number', 'price'
        )

    """
    @param directory should contain metadata (product data) for all categories
    @param num desired total number of vector embeddings across all categories
    """
    # directory should contain data for all categories
    def __init__(self, directory, num, transformer_model = "all-MiniLM-L6-v2", device=None):
        # Set device (GPU if available, else CPU)
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        print(f"Using device: {self.device}")

        # for now, just take an equal amt of points from each category
        target_category_size = num // len(os.listdir(directory))

        json_data = []
        for category_file in os.listdir(directory):
            cat_count = 0
            path = os.path.join(directory, category_file)
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    # move on to next category if got desired number of pts
                    if (cat_count > target_category_size):
                        cat_count = 0
                        break

                    line = line.strip()
                    if not line:
                        continue

                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError as e:
                        print(f"Skipping {f}: invalid JSON ({e})")
                        continue

                    # get only the keys we care about
                    target_data = {k: entry.get(k) for k in self.keep_keys}
                    # Only require title to be present (other fields can be None/empty)
                    if target_data.get('title'):
                        # Assign unique integer product_id (0 to n-1)
                        target_data['product_id'] = len(json_data)
                        json_data.append(target_data)
                        cat_count += 1

        self.json_data = json_data

        # transformation to vector embeddings
        # combine title, description, and details into text for embedding
        texts = []
        for item in json_data:
            text_parts = []

            # Add title
            if item.get('title'):
                text_parts.append(str(item['title']))

            # Add description (could be a list or string)
            if item.get('description'):
                if isinstance(item['description'], list):
                    text_parts.append(' '.join(str(d) for d in item['description']))
                else:
                    text_parts.append(str(item['description']))

            # Add details (could be a dict, list, or string)
            if item.get('details'):
                if isinstance(item['details'], dict):
                    # Join key-value pairs from details dict
                    details_text = ' '.join(f"{k}: {v}" for k, v in item['details'].items())
                    text_parts.append(details_text)
                elif isinstance(item['details'], list):
                    text_parts.append(' '.join(str(d) for d in item['details']))
                else:
                    text_parts.append(str(item['details']))

            # Combine all text parts
            combined_text = ' '.join(text_parts)
            texts.append(combined_text)

        self.model = SentenceTransformer(transformer_model, device=self.device)
        self.vector_embeddings = self.model.encode(
            texts,
            batch_size = 32,
            show_progress_bar = True,
            convert_to_numpy = True
        )