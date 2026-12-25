# 🎅 Santa's Gift Finder

A content-based gift recommender. Describe a person ("dad who loves gardening") and it retrieves matching gifts by semantic similarity, with no user history or ratings.

**Live demo:**- https://christmasgiftrecommander-kaizwcyyo4jnoh7sweakek.streamlit.app/

## 🏆 Highlights

- **+40% Precision@5:** embeddings scored 0.49 against 0.35 for a from-scratch TF-IDF baseline (165 gifts, 20 queries)
- **2:1 human preference:** in a blind test, `bge-small-en-v1.5` was preferred over `all-MiniLM-L6-v2` on 14 queries to 7, with 9 ties
- **Real product data:** built a pipeline on `McAuley-Lab/Amazon-Reviews-2023` across 10 product categories
- **End to end:** data collection, cleaning, feature engineering, modelling, evaluation and deployment

## 🔢 In numbers

| |                                                        |
|---|--------------------------------------------------------|
| Retrieval approaches built | 3 (TF-IDF, MiniLM, BGE)                                |
| Embedding size | 384 dimensions                                         |
| Hand-curated starting set | 165 gifts                                              |
| Current catalogue | 3000 gifts                                             |
| Amazon categories | 10, up to 300 products each                            |
| Junk products removed in the first cleaning pass | 194                                                    |
| Engineered features | 4                                                      |
| Blind test | 30 queries, 60 ranked lists, 300 recommendations shown |

## 🛠️ What I built

1. **Baseline:** TF-IDF and cosine similarity written from scratch.
2. **Semantic retrieval:** Sentence Transformer embeddings with cosine ranking.
3. **Data pipeline:** streamed Amazon metadata and filtered to 50+ ratings, 4+ stars and prices of $3–150.
4. **Feature engineering:** `age_group`, `interests`, `category` and `price_band`.
5. **Evaluation:** Precision@5 with AI-assisted pooled labelling (Gemini), pooling the top 20 of each method, with checkpointing and retries.
6. **Human verification:** a blind A/B test with shuffled model order and resumable results.
7. **Deployment:** an interactive app on Streamlit Community Cloud.

## 🧠 How it works

```text
query → BGE embedding → cosine similarity → filters → top-k gifts
```

Gift vectors are computed once and cached. The recommender is content-based, so it needs no user history or ratings.

## ✨ App features

- Price, age group and category filters, plus words to avoid
- Wishlist with running total and download
- "Surprise me" slot-machine reveal, mystery presents, snow and interactive characters

## 📁 Structure

```text
├── app.py                    # Streamlit app
├── utils.py                  # TF-IDF, cosine similarity, precision@k
├── baseline.py               # model evaluation
├── pool_label.py             # pooled labelling with checkpoints
├── human_eval.py             # blind A/B test
├── build_amazon_dataset.py   # Amazon data collection
├── preprocess.py             # cleaning and features
├── data/                     # gifts, labels, evaluation results
└── .streamlit/               # theme
```