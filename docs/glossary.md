# Glossary (plain language)

Add terms here as they come up.

**Query**: the user's question (here, a layperson's description of a legal problem).

**Document / statute**: what we search through. Here each "document" is one statute
section (e.g. HMA s.13), 567 in total.

**Retrieval**: given a query, return a ranked list of documents, best first.

**Qrels (query relevance judgments)**: the answer key, listing which documents are
correct for each query. TREC format: `test-0001 0 S153 1` = "for test-0001, S153 is
relevant". The `0` is an unused legacy column.

**Run (run file)**: one method's output, a ranked list per query. TREC format:
`test-0001 Q0 S153 1 12.84 bm25_en` = query, literal `Q0`, document, rank, score,
method name.

**TREC format**: the standard plain-text layout for qrels and runs, named after the
TREC evaluation conferences. Most evaluation tools read it.

**Train / dev / test split**: *train* is for learning or fitting a method, *dev*
(development/validation) is for trying settings and picking the best one, and *test*
is touched only for final numbers, so the scores are honest.

**@k (e.g. @10)**: only the top k results are looked at, since a user only reads
the first few.

**Recall@k (R@10)**: of all the correct statutes for a query, the fraction that appear
in the top k. Averaged over queries.

**Recall@100 (R@100)**: the same as R@10 but over the top 100. It shows whether the correct statutes are
found *at all* in a long list, which matters if a second, smarter step later re-orders the top 100
(re-ranking).

**Success@k**: the fraction of queries with *at least one* correct result in the top k.

**Precision@k**: of the top k results, the fraction that are correct.

**nDCG@k (normalised Discounted Cumulative Gain)**: scores the top k while rewarding
correct results more when they're ranked higher. 1.0 = perfect ordering, 0 = no correct
result in the top k.

**AP / MAP (Average Precision / Mean AP)**: AP summarises one query's whole ranking,
and is high when all the correct documents come early. MAP is AP averaged over
queries. ir_measures calls the measure `AP`, and the aggregated value is MAP.

**ir_measures**: the Python package we use to compute these metrics from qrels and run files.

**k1 and b (BM25 settings)**: k1 controls how much repeating a query word in a document keeps
raising its score, and b controls how much long documents are penalised. Pyserini's defaults are
k1=0.9 and b=0.4.

**Stemming / stopwords**: stemming reduces words to a root ("divorced" and "divorces" become "divorc")
so variants match. Stopwords ("the", "of", …) are dropped because they carry little meaning.

**BM25**: a classic keyword-matching ranking formula. It scores a document higher when
it contains the query's words, especially rare words, and corrects for document length.
It's the standard baseline to beat.

**Sparse vs dense retrieval**: *sparse* methods (like BM25) match exact words. *Dense*
methods turn query and document into vectors (embeddings) and compare meanings, so
they can match "divorce" with "dissolution of marriage".

**Embedding**: a list of numbers representing a text's meaning, produced by a neural model.

**Multilingual embeddings**: an embedding model trained so that texts with the same
meaning in different languages (e.g. Gujarati and English) get similar vectors.
That makes it possible to search English statutes with Gujarati queries directly.

**Cross-lingual retrieval**: the query and the documents are in different languages.
