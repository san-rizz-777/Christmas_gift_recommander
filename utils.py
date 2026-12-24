# This will contain functions to compare the gifts.
import math
import pandas as pd
from typing import List, Dict
from collections import Counter
from sentence_transformers import util

df = pd.read_csv('data/gifts.csv')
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
def tf_idf(word: str, documents: List[str]) -> Dict[str, float]:
    tf_idf_score = {}
    word_doc_freq = get_word_freq_per_document(documents)
    idf_value = idf(word, documents, word_doc_freq)          # compute IDF once, not per doc
    for doc in documents:
        tf_idf_score[doc] = tf(word, doc, word_doc_freq[doc]) * idf_value

    return tf_idf_score


# Cosine similarity of the word with the documents
def cosine_similarity(word: str, documents: List[str]) -> Dict[str, float]:
    cosine_similarity_score = {}
    for doc in documents:
        cosine_similarity_score[doc] = util.cos_sim(word, doc)

    return cosine_similarity_score
