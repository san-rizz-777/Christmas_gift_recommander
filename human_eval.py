"""Blind human verification: MiniLM vs BGE. Run: python human_eval.py
Answers are saved after each query to data/human_eval.csv. Type q to stop; rerun to continue.
"""
import os
import random
from math import comb

import pandas as pd
from sentence_transformers import SentenceTransformer, util

RESULTS = "data/human_eval.csv"
MODELS = {"MiniLM": "all-MiniLM-L6-v2", "BGE": "BAAI/bge-small-en-v1.5"}
QUERIES = """aunt who loves baking|nephew who likes football|grandfather who enjoys fishing
niece who loves drawing|boss who drinks a lot of coffee|flatmate who does yoga
brother learning the guitar|sister who loves her cat|dad who enjoys barbecue
mom who likes knitting|friend who goes camping|child who loves dinosaurs
teenager who likes science experiments|teacher who loves stationery|neighbour with a new puppy
cousin who plays video games|girlfriend who likes candles|husband who cycles to work
colleague who works from home|grandmother who loves birds|toddler who likes colourful toys
friend who bakes bread|uncle who plays chess|someone who just moved house
student who takes lots of notes|wife who grows herbs|kid who likes puzzles
friend who sings karaoke|dad who fixes things at home|mom who loves tea""".replace("\n", "|").split("|")

gifts = pd.read_csv("data/gifts_clean.csv").fillna("")
texts = (gifts["description"] + " " + gifts["tags"]).tolist()
models = {name: SentenceTransformer(path) for name, path in MODELS.items()}
vectors = {name: model.encode(texts) for name, model in models.items()}

saved = pd.read_csv(RESULTS).to_dict("records") if os.path.exists(RESULTS) else []
done = {row["query"] for row in saved}


def top5(name, query):
    scores = util.cos_sim(models[name].encode(query), vectors[name])[0].tolist()
    best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:5]
    return [gifts["name"].iloc[i] for i in best]


for number, query in enumerate(QUERIES, 1):
    if query in done:
        continue
    order = random.sample(list(models), 2)  # hidden, so you can't favour a model
    lists = [top5(name, query) for name in order]
    print(f"\n=== {number}/{len(QUERIES)}: {query} ===")
    for label, items in zip("AB", lists):
        print(f"\nList {label}:")
        for item in items:
            print("   ", item)
    choice = ""
    while choice not in ("a", "b", "t", "q"):
        choice = input("Better list? a / b / t (tie) / q (quit): ").strip().lower()
    if choice == "q":
        break
    winner = {"a": order[0], "b": order[1], "t": "tie"}[choice]
    saved.append({"query": query, "winner": winner,
                  order[0]: " ; ".join(lists[0]), order[1]: " ; ".join(lists[1])})
    pd.DataFrame(saved).to_csv(RESULTS, index=False)

wins = {name: sum(row["winner"] == name for row in saved) for name in [*MODELS, "tie"]}
print(f"\nResults after {len(saved)} queries: {wins}")
decided = wins["MiniLM"] + wins["BGE"]
if decided:
    top = max(wins["MiniLM"], wins["BGE"])
    p = min(1.0, 2 * sum(comb(decided, k) for k in range(top, decided + 1)) / 2 ** decided)
    print(f"Chance of a split this uneven if both were equal: {p:.3f}")
    print("Clear difference" if p < 0.05 else "Not enough evidence that either is better")