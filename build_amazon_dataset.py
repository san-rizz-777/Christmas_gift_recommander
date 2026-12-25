"""Build 3000 real, distinct products from Amazon Reviews 2023 metadata. No API key.

Run:  pip install pandas huggingface_hub
      python build_amazon.py      -> gifts_amazon.csv
"""
import json

import pandas as pd
from huggingface_hub import HfFileSystem

fs = HfFileSystem()
FOLDER = "datasets/McAuley-Lab/Amazon-Reviews-2023/raw/meta_categories"
CATEGORIES = [
    "Toys_and_Games", "Arts_Crafts_and_Sewing", "Handmade_Products", "Patio_Lawn_and_Garden",
    "Grocery_and_Gourmet_Food", "Office_Products", "Sports_and_Outdoors", "Video_Games",
    "Musical_Instruments", "Pet_Supplies",
]
PER_CATEGORY = 300
USD_TO_INR = 90  # rough assumption, change if needed

seen, rows = set(), []
for category in CATEGORIES:
    count = 0
    path = fs.glob(f"{FOLDER}/*{category}.jsonl")[0]
    data = fs.open(path, "r", encoding="utf-8")  # reads in chunks, not the whole file
    for line in data:
        item = json.loads(line)
        title = (item.get("title") or "").strip()
        about = " ".join((item.get("description") or []) + (item.get("features") or []))
        try:
            price = float(item.get("price"))
        except (TypeError, ValueError):
            continue

        key = " ".join(title.lower().split()[:4])  # skips near-identical listings
        popular = (item.get("rating_number") or 0) >= 50 and (item.get("average_rating") or 0) >= 4
        if not (popular and title and len(about) > 80 and 3 <= price <= 150) or key in seen:
            continue

        seen.add(key)
        name = title[:80]
        tags = ", ".join(item.get("categories") or []) or category.replace("_", " ")
        rows.append({"name": name, "description": f"{title}. {about}"[:400],
                     "price": round(price * USD_TO_INR, -1), "tags": tags.lower()})
        count += 1
        if count == PER_CATEGORY:
            break
    data.close()
    print(f"{category}: {count}")
    pd.DataFrame(rows).drop_duplicates("name").to_csv("gifts_amazon.csv", index=False)

print(f"Saved {pd.DataFrame(rows).name.nunique()} gifts to gifts_amazon.csv")