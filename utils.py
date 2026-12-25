# This will contain functions to compare the gifts.
import math
import pandas as pd
from typing import List, Dict
from collections import Counter


df = pd.read_csv('data/gifts_amazon.csv')
df['text'] = df['description'] + " " + "tags:- " + df['tags']  # Combine the description and the tags


# Calculate the word frequencies of thre words in a document
def get_word_frequency(document: str) -> Counter:
    return Counter(document.lower().split())


# Getting the word frequencies of all the words for each document
def get_word_freq_per_document(documents: List[str]) -> Dict[str, Counter]:
    word_frequency = {}
    for doc in documents:
        word_frequency[doc] = get_word_frequency(doc)

    return word_frequency


# Calculate the term frequency of word 'w' in a document 'd'
def tf(word: str, document: str, word_freq: Counter) -> float:
    total_words_in_doc = len(document.lower().split())

    return word_freq[word] / total_words_in_doc


# Calculate the inverse document frequency
def idf(word: str, documents: List[str], word_doc_freq: Dict[str, Counter]) -> float:
    counter = 0
    for doc in documents:
        if word in word_doc_freq[doc]:
            counter = counter + 1       # If contains increment by 1

    return math.log(len(documents) / counter) if counter > 0 else 0.0   # guard unseen word


# TF - IDF - Create a tf-idf score for the word with each document.
def tf_idf(text: str, documents: List[str]) -> Dict[str, float]:
    doc_freq = Counter(w for doc in documents for w in set(doc.lower().split()))
    idf_values = {w: math.log(len(documents) / n) for w, n in doc_freq.items()}

    freq = get_word_frequency(text)
    return {w: tf(w, text, freq) * idf_values[w] for w in freq if w in idf_values}

def cosine_sim(a: Dict[str, float], b: Dict[str, float]) -> float:
    dot = sum(v * b.get(w, 0.0) for w, v in a.items())
    norm = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return dot / norm if norm else 0.0

# Precison at k
def precision_at_k(results, good, k = 5):
    hits = sum(name in good for name in results[:k])

    return hits / k if k > 0 else 0.0