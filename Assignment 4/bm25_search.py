#-------------------------------------------------------------------------
# AUTHOR: Srivalli Kakumani
# FILENAME: bm25_search.py
# SPECIFICATION: BM25-based search engine with Average Precision evaluation
# FOR: CS 5180- Assignment #4
# TIME SPENT: three and half hours
#-----------------------------------------------------------*/

# importing required libraries
import pandas as pd

from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# ---------------------------------------------------------
# Helper function: tokenize text and remove stopwords only
# ---------------------------------------------------------
def preprocess(text):
     # 1. convert text to lowercase
    text = text.lower()
    # 2. split into tokens
    tokens = text.split()
    # 3. remove stopwords only
    tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
    # 4. return the filtered tokens
    return tokens


# ---------------------------------------------------------
# 1. Load the input files
# ---------------------------------------------------------
# Files:
#   docs.csv
#   queries.csv
#   relevance_judgments.csv
docs_df = pd.read_csv("docs.csv")
queries_df = pd.read_csv("queries.csv")
relevance_df = pd.read_csv("relevance_judgments.csv")


# ---------------------------------------------------------
# 2. Build the BM25 index for the documents
# ---------------------------------------------------------
# Requirement: remove stopwords only
# Steps:
#   1. preprocess each document
#   2. store tokenized documents in a list
#   3. create the BM25 model
tokenized_docs = [preprocess(text) for text in docs_df["text"]]
bm25 = BM25Okapi(tokenized_docs)


# ---------------------------------------------------------
# 3. Process each query and compute AP values
# ---------------------------------------------------------
ap_scores = {}
 
for _, row in queries_df.iterrows():
    query_id = row["query_id"]
    query_text = row["query_text"]
 
    # 1. preprocess the query
    tokenized_query = preprocess(query_text)
 
    # 2. compute BM25 scores for all documents
    scores = bm25.get_scores(tokenized_query)
 
    # 3. rank documents by score in descending order
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    ranked_doc_ids = [docs_df.iloc[i]["doc_id"] for i in ranked_indices]
 
    # 4. retrieve the relevant documents for that query
    relevant_docs = set(
        relevance_df[
            (relevance_df["query_id"] == query_id) &
            (relevance_df["judgment"] == "R")
        ]["doc_id"]
    )

    # -----------------------------------------------------
    # 4. Compute Average Precision (AP)
    # -----------------------------------------------------
    num_relevant = len(relevant_docs)
    if num_relevant == 0:
        ap_scores[query_id] = 0.0
        continue
 
    num_relevant_found = 0
    precision_sum = 0.0
 
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in relevant_docs:
            num_relevant_found += 1
            precision = num_relevant_found / rank
            precision_sum += precision
 
    ap = precision_sum / num_relevant
    ap_scores[query_id] = ap

# ---------------------------------------------------------
# 5. Sort queries by AP in descending order
# ---------------------------------------------------------
sorted_queries = sorted(ap_scores.items(), key=lambda x: x[1], reverse=True)


# ---------------------------------------------------------
# 6. Print the sorted queries and their AP scores
# ---------------------------------------------------------
print("====================================================")
print("Queries sorted by Average Precision (AP):")
for query_id, ap in sorted_queries:
    query_text = queries_df[queries_df["query_id"] == query_id]["query_text"].values[0]
    print(f"  {query_id} ({query_text}): AP = {ap:.4f}")