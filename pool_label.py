"""Label only the top results of both methods (pooling). Run: python pool_label.py
Needs GEMINI_API_KEY. Writes data/label_gifts.csv.
"""
import json
import time

import pandas as pd
from google import genai
from sentence_transformers import SentenceTransformer, util
from google.genai import types
from utils import cosine_sim, df, tf_idf

# The 20 queries from your existing label file
queries = pd.read_csv("data/label_gifts.csv")["query"].unique()

model = SentenceTransformer("all-MiniLM-L6-v2")
texts = df["text"].tolist()
embeddings = model.encode(texts)
tfidf_vectors = [tf_idf(t) for t in texts]
client = genai.Client()


def top(scores, k=20):
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]


rows = []
for query in queries:
    q = tf_idf(query)
    pool = sorted(set(top([cosine_sim(q, v) for v in tfidf_vectors]))
                  | set(top(util.cos_sim(model.encode(query), embeddings)[0].tolist())))
    catalog = "\n".join(f"{i}. {texts[i][:300]}" for i in pool)
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=(f"Gifts:\n{catalog}\n\nPerson: {query}\n"
                  "Return only a JSON array of the numbers of the gifts that clearly suit this person."),
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    good = [i for i in json.loads(response.text) if i in pool]
    rows += [{"query": query, "gift_name": df["name"].iloc[i]} for i in good]
    print(f"{len(good):2d} of {len(pool)}  {query}")
    time.sleep(10)

pd.DataFrame(rows).to_csv("data/label_gifts.csv", index=False)