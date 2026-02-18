#-------------------------------------------------------------
# AUTHOR: Srivalli Kakumani
# FILENAME: search_engine.py
# SPECIFICATION: Score of the documents below with respect to the query q = “I love dogs”. Requirements:
#                perform tokenization, surface-level normalization, stopping (pronouns, conjunctions, and articles),
#                and stemming; construct the term vocabulary using word unigrams followed by word bigrams, with
#                terms ordered alphabetically within each group; represent queries and documents using binary (0/1)
#                term weights; rank the documents according to their scores.
# FOR: CS 5180- Assignment #1
# TIME SPENT: 2 hours 35 min
#-----------------------------------------------------------*/

# ---------------------------------------------------------
#Importing some Python libraries
# ---------------------------------------------------------
import csv
from sklearn.feature_extraction.text import CountVectorizer
from nltk.stem import PorterStemmer

documents = []

# ---------------------------------------------------------
# Reading the data in a csv file
# ---------------------------------------------------------
with open('collection.csv', 'r') as csvfile:
  reader = csv.reader(csvfile)
  for i, row in enumerate(reader):
         if i > 0:  # skipping the header
            documents.append (row[0])

# ---------------------------------------------------------
# Print original documents
# ---------------------------------------------------------

print("Documets:", documents)

# ---------------------------------------------------------
# Instantiate CountVectorizer informing 'word' as the analyzer, Porter stemmer as the tokenizer, stop_words as the identified stop words,
# unigrams and bigrams as the ngram_range, and binary representation as the weighting scheme
# ---------------------------------------------------------

class StemTokenizer:
    def __init__(self):
        self.stemmer = PorterStemmer()
    def __call__(self, doc):
        tokens = [t for t in doc.lower().split() if t.isalnum()]
        return [self.stemmer.stem(t) for t in tokens]

vectorizer = CountVectorizer(
    analyzer='word',
    tokenizer=StemTokenizer(),
    token_pattern=None,      
    stop_words='english',
    ngram_range=(1, 2),
    binary=True
)

# ---------------------------------------------------------
# Fit the vectorizer to the documents and encode the them
# ---------------------------------------------------------

vectorizer.fit(documents)
document_matrix = vectorizer.transform(documents)

# ---------------------------------------------------------
# Inspect vocabulary
# ---------------------------------------------------------
print("Vocabulary:", vectorizer.get_feature_names_out().tolist())

# ---------------------------------------------------------
# Fit the vectorizer to the query and encode it
# ---------------------------------------------------------

query = ["I love dogs"]
query_vector = vectorizer.transform(query)

# ---------------------------------------------------------
# Convert matrices to plain Python lists
# ---------------------------------------------------------

doc_vectors = document_matrix.toarray().tolist()
query_vector = query_vector.toarray().tolist()[0]

# ---------------------------------------------------------
# Compute dot product
# ---------------------------------------------------------

scores = []
for i, doc_vec in enumerate(doc_vectors):
    score = sum(q * d for q, d in zip(query_vector, doc_vec))
    scores.append((i + 1, score))
    print(f"Score(d{i+1}): {score}")

# ---------------------------------------------------------
# Sort documents by score (descending)
# ---------------------------------------------------------

ranking = sorted(scores, key=lambda x: x[1], reverse=True)

print("\nRanking (doc_id, score):")
for rank, (doc_id, score) in enumerate(ranking, start=1):
    print(f"  Rank {rank}: d{doc_id} -> Score = {score}")