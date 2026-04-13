#-------------------------------------------------------------------------
# AUTHOR: Srivalli Kakumani
# FILENAME: vsm_search.py
# SPECIFICATION: Vector Space Model search engine with AP evaluation
# FOR: CS 5180- Assignment #3
# TIME SPENT: 3 hours
#-----------------------------------------------------------*/

# importing required libraries
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------
# 1. Load the input files
# ---------------------------------------------------------
docs_df        = pd.read_csv("/mnt/user-data/uploads/docs.csv")
queries_df     = pd.read_csv("/mnt/user-data/uploads/queries.csv")
relevance_df   = pd.read_csv("/mnt/user-data/uploads/relevance_judgments.csv")


# ---------------------------------------------------------
# 2. Build the TF-IDF matrix for the documents
# ---------------------------------------------------------
# Requirement: remove stopwords only
vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(docs_df["text"])


# ---------------------------------------------------------
# 3. Process each query and compute AP values
# ---------------------------------------------------------
ap_scores = {}
 
for _, qrow in queries_df.iterrows():
    query_id   = qrow["query_id"]
    query_text = qrow["query_text"]
 
    # Transform query using same vectorizer
    query_vec = vectorizer.transform([query_text])
 
    # Compute cosine similarity between query and all docs
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
 
    # Rank documents by score descending
    ranked_indices = scores.argsort()[::-1]
    ranked_doc_ids = docs_df["doc_id"].iloc[ranked_indices].values
 
    # Get relevance judgments for this query
    rel_map = relevance_df[relevance_df["query_id"] == query_id].set_index("doc_id")["judgment"]

    # -----------------------------------------------------
    # 4. Compute Average Precision (AP)
    # -----------------------------------------------------

    num_relevant = (rel_map == "R").sum()
    hits = 0
    precision_sum = 0.0
 
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if rel_map.get(doc_id, "N") == "R":
            hits += 1
            precision_sum += hits / rank
 
    ap = precision_sum / num_relevant if num_relevant > 0 else 0.0
 
    # store the AP value for this query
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
    print(f"  {query_id} | AP = {ap:.4f} | Query: {query_text}")
print("====================================================")
print(f"MAP = {sum(ap for _, ap in sorted_queries) / len(sorted_queries):.4f}")