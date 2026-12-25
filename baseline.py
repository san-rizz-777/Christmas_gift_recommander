# This file is for simple initial benchmark based on the two methods of tf-idf and cosine_similarity.

from utils import tf_idf, precision_at_k, cosine_sim
import pandas as pd
from sentence_transformers import SentenceTransformer, util


# Simple quries for the test
queries = [
    "dad who loves gardening",
    "mom who enjoys cooking new dishes",
    "teenager who plays video games",
    "friend who reads mystery novels",
    "brother who goes to the gym daily",
    "sister who likes painting and crafts",
    "colleague who travels often for work",
    "child who loves building things",
    "grandmother who likes a cosy evening at home",
    "friend who is always listening to music",
    "wife who needs to relax after stressful days",
    "husband who loves gadgets",
    "college student moving into a hostel",
    "neighbour who likes decorating the house",
    "kid who is curious about science and space",
    "uncle who loves making tea and coffee",
    "someone who wants to start journaling",
    "cousin who enjoys board games with family",
    "dad who loves gardening but hates gadgets",
    "friend who does not like reading but loves the outdoors",
]

# Loading the model to embed
model = SentenceTransformer("all-MiniLM-L6-v2")

gifts = pd.read_csv('data/gifts_clean.csv')
labels = pd.read_csv('data/label_gifts.csv')
tests = {q: set(group["gift_name"]) for q, group in labels.groupby("query")}

gifts['text'] = gifts['description'] + " " + "tags:- " + gifts['tags']

# Embed the gifts
gift_vectors = model.encode(gifts['text'].tolist())

# Get the tf-idf values in all documents
g_v = [tf_idf(doc) for doc in gifts['text'].tolist()]

# To recommed the top k by cosine_similarity
# To recommend the top k based on embeddings
def recommend_embed(query: str, k: int = 5):
    scores = util.cos_sim(model.encode(query), gift_vectors)[0].tolist()
    return gifts.assign(score=scores).nlargest(k, 'score')

# To recommand top k based on tf-idf scores
def recommend(query: str, k: int=5):
    q = tf_idf(query)

    scores = [cosine_sim(q, g) for g in g_v]
    return gifts.assign(score=scores).nlargest(k, 'score')

def evaluate(method) -> float:
    scores = [precision_at_k(method(q)['name'].tolist(), good) for q, good in tests.items()]
    return sum(scores) / len(scores)

"""
print("TF-IDF:", evaluate(recommend))
print("Embeddings:", evaluate(recommend_embed))
for q, good in tests.items():
    t = precision_at_k(recommend(q)['name'].tolist(), good)
    e = precision_at_k(recommend_embed(q)['name'].tolist(), good)
    print(f"{t:.1f}  {e:.1f}  {q}")
"""

for query, good in tests.items():
    for _, gift in recommend_embed(query).iterrows():
        if gift['name'] not in good:
            if input(f"\n{query} -> {gift['name']}  good? (y/n) ").strip().lower() == "y":
                good.add(gift['name'])

rows = [(q, n) for q, names in tests.items() for n in names]
pd.DataFrame(rows, columns=["query", "gift_name"]).to_csv("data/label_gifts.csv", index=False)

print("TF-IDF:", evaluate(recommend))
print("BGE:", evaluate(recommend_embed))