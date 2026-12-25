"""Label only the top results of both methods (pooling). Run: python pool_label.py
Needs GEMINI_API_KEY. Writes data/label_gifts.csv.
Progress is saved in data/label_progress.json, so rerun after a failure to continue.
"""
import json
import os
import time

import pandas as pd
from google import genai
from google.genai import errors, types
from sentence_transformers import SentenceTransformer, util

from utils import cosine_sim, df, tf_idf
from dotenv import load_dotenv

load_dotenv()

# The 20 queries from your existing label file
queries = pd.read_csv("data/label_gifts.csv")["query"].unique()

model = SentenceTransformer("all-MiniLM-L6-v2")
texts = df["text"].tolist()
embeddings = model.encode(texts)
tfidf_vectors = [tf_idf(t) for t in texts]
client = genai.Client()


def top(scores, k=20):
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]


PROGRESS = "data/label_progress.json"
done = {}
if os.path.exists(PROGRESS):
    with open(PROGRESS) as f:
        done = json.load(f)


def ask(prompt, attempts=5):
    for attempt in range(attempts):
        try:
            response = client.models.generate_content(
                model="gemini-3.8-flash",
                contents=prompt,
                config=types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MEDIUM),
                                                   response_mime_type= "application/json"),
            )
            return json.loads(response.text)
        except (errors.APIError, json.JSONDecodeError, TypeError) as error:
            if attempt == attempts - 1:
                raise SystemExit(f"Stopped: {error}\nProgress is saved. Run again later.")
            wait = 30 * (attempt + 1)
            print(f"Request failed, retrying in {wait}s")
            time.sleep(wait)


for query in queries:
    if query in done:
        continue
    q = tf_idf(query)
    pool = sorted(set(top([cosine_sim(q, v) for v in tfidf_vectors]))
                  | set(top(util.cos_sim(model.encode(query), embeddings)[0].tolist())))
    catalog = "\n".join(f"{i}. {texts[i][:300]}" for i in pool)
    picks = ask(f"Gifts:\n{catalog}\n\nPerson: {query}\n"
                "Return only a JSON array of the numbers of the gifts that clearly suit this person.")

    done[query] = [df["name"].iloc[i] for i in picks if i in pool]
    with open(PROGRESS, "w") as f:
        json.dump(done, f, indent=2)
    print(f"{len(done[query]):2d} of {len(pool)}  {query}")
    time.sleep(10)

rows = [{"query": query, "gift_name": name} for query in queries for name in done[query]]
pd.DataFrame(rows).to_csv("data/label_gifts.csv", index=False)
print(f"Done: {len(rows)} labels saved")