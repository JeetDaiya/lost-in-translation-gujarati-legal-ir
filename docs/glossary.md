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

**Token**: the unit a neural model reads, often a word or a piece of a word ("maintenance"
may be one token, "Hindu" one, a Gujarati word several). Models have a maximum input length in
tokens (512 for most, 8,192 for bge-m3); anything beyond it is cut off (truncated).

**Cosine similarity**: how closely two embeddings point in the same direction, from -1 to 1.
Dense retrieval ranks documents by the cosine similarity between query and document embeddings.

**Chunking (and "best chunk" / MaxP scoring)**: a document longer than the model's limit is split
into overlapping pieces (chunks), each embedded separately. The document's score is the score of
its best-matching chunk, so a match anywhere in a long statute counts.

**Query/passage prefix (instruction)**: some embedding models were trained with a fixed text in
front of queries and/or documents (e5: `query: ` / `passage: `; bge-large-en: an instruction
before queries). Leaving it out makes them work worse.

**Relevance feedback / Rocchio**: improve a query using documents known to be relevant (and not
relevant). Rocchio's formula moves the query vector towards the average relevant document and away
from the average non-relevant one: `q' = α·q + β·mean(relevant) − γ·mean(non-relevant)`.

**Pseudo-relevance feedback (PRF)**: the same, but without anyone judging. It simply *assumes* the
top k results of a first search are relevant (and, here, that results below rank 100 are not).

**Query drift**: the risk of PRF. If the assumed-relevant results are actually wrong, the new query
moves towards the wrong topic and gets worse.

**Cross-lingual retrieval**: the query and the documents are in different languages.

## Language-gap experiments

**Language gap**: how much worse a method scores when the queries are Gujarati than when they are the original
English. The English score is the *ceiling*; the gap is the (relative) drop below it. Our Gujarati queries are the
English test queries machine-translated into Gujarati, so the gap also contains translation errors.

**Strategy A / B / C**: A = translate the Gujarati query back to English (IndicTrans2 1B or 200M), then search the
English statutes. B = search the English statutes directly with the Gujarati text, using a multilingual model.
C = translate the statutes into Gujarati and search in Gujarati (not tested yet).

**Run codes** (used in `results/language_gap_bm25.md`, `results/dense_runs.md`, `results/dense_main_models.md`, `results/dense_gu_statutes.md` and `docs/results.md`). The letter
is what the query looks like: **R** = English original (the reference), **A** / **B** = strategy A / B. The number is
the search method: **1** = BM25, **2** = dense. Exception: B1 is a dense run (the 1 only means "first B run").

| Code | Query given to the search | Search method | Why it exists |
|---|---|---|---|
| R1u | English, unmasked | BM25 | The English ceiling for BM25 (`bm25_en_v2_test.txt`) |
| R1 | English, personal details masked | BM25 | Does masking change anything? (no) |
| R1s | English, masked + spacing fix | BM25 | BM25 ceiling used in the comparisons |
| A1 | English → Gujarati → English (1B translator) | BM25 | Strategy A, keyword search |
| A1-200M | same, 200M translator | BM25 | Does the translator matter? (called A2 in the BM25 report and older docs) |
| R2 | English, masked + spacing fix | e5-base | The dense ceiling |
| A2 | English → Gujarati → English (1B) | e5-base | Strategy A, dense |
| A2-200M | same, 200M translator | e5-base | Does the translator matter? |
| B1 | Gujarati query as it is | e5-base | Strategy B |
| R2-indic | English, masked + spacing fix | Indic SBERT | Is the Indic model weak at this *task*? |
| B1-indic | Gujarati query as it is | Indic SBERT | Is the Indic model weak at *Gujarati*? |
| R2-m3, A2-m3, B1-m3 | English / En→Gu→En (1B) / Gujarati | bge-m3 (8,192 tokens) | The same three query types for a long-context model, and does truncation explain the gap? |
| R2-e5L, A2-e5L, B1-e5L | English / En→Gu→En (1B) / Gujarati | e5-large (512 tokens) | The same three query types for a larger e5 |
| E, E-e5L, E-m3, E-gte | Gujarati query against the **Gujarati statutes** | e5-base, e5-large, bge-m3, gte | Strategy E ("translate the statutes"): does it beat B1 (same query, English statutes)? |
| B1-gte | Gujarati query as it is, English statutes | gte-multilingual-base (8,192 tokens) | Check that gte handles Gujarati at all; also the reference for E-gte |
| F, F-e5L, F-m3, F-gte | Fusion of B and E | e5-base, e5-large, bge-m3, gte | Strategy C: does merging the B and E rankings beat either? |
| F-m3gte | Fusion of E-m3 and B1-gte | bge-m3 + gte | B+E with two different models |
| F-Em3gte, F-Bm3gte | Fusion of E-m3 + E-gte / B1-m3 + B1-gte | bge-m3 + gte | Controls: two models, one strategy, to see whether mixing models alone explains F-m3gte |

**Fusion / RRF (Reciprocal Rank Fusion)**: merge two ranked lists into one. For each query a statute gets
`1/(60 + rank)` from each list it appears in (0 if absent), the scores are added, and statutes are re-sorted. Only ranks
are used, so lists from different models can be mixed. The 60 is the usual constant; we did not tune it. A statute that is
fairly high in both lists beats one that is first in only one.

**e5-base / Indic SBERT**: the two dense models used (`intfloat/multilingual-e5-base`, a general multilingual
model, and `l3cube-pune/indic-sentence-similarity-sbert`, a sentence-similarity model for Indian languages).

**Paired comparison**: both systems answer the same queries, so for each query we take the difference between
their scores. This removes the fact that some queries are hard for everybody.

**Null hypothesis**: the "nothing is going on" assumption that the two systems are really equal, so any
difference we see is luck in which queries we happened to test.

**p-value**: the answer to "if the two systems were really equal, how often would luck alone give a difference at
least as big as the one we saw?" p = 0.017 means about 1.7% of the time. Small p (usually below 0.05) means the
difference is unlikely to be luck. It is **not** the probability that our result is wrong, and it says nothing
about how *big* or *important* the difference is (see the percentage gap for that). Many tests mean some small
p-values appear by chance, so a single p near 0.04 is weak evidence.

**Randomisation (sign-flip) test**: our main test. If the systems were equal, each query's difference could just as
well have had the opposite sign. So we randomly flip the signs of all the per-query differences, recompute the
average difference, and repeat 100,000 times. The p-value is the share of those shuffles whose average is as large as
the real one. It makes no assumption about the shape of the scores. The smallest p it can give is about 1e-05,
shown as `<1e-05`.

**Paired t-test**: the formula-based alternative. It divides the average difference by how much the differences
vary. It assumes bell-shaped differences, which per-query nDCG is not (many zeros), so we trust the randomisation
test more. The two almost always agree here.

**Holm correction**: a way to make p-values stricter when many comparisons are run. Holm sorts the p-values, multiplies the
smallest by the number of tests m, the next by m − 1, and so on, and never lets a later test look more significant than an
earlier one. The reports now have a **p (Holm)** column: the adjusted p-value, still significant if below 0.05
(`scripts/holm.py`; one batch = all comparisons in one report, over the 3 subsets). "Not significant after Holm" means
"we cannot rule out luck", not "no difference".

**Fine-tuning**: continuing the training of an already trained model on our own examples. Here the embedding model gte had learned from general text; we kept training it on 6,647 pairs of (a layperson's question, a statute that answers it) so that question and statute vectors end up closer. The test and dev questions are never in the training pairs.

**In-batch negatives**: the training trick we used. A batch of 64 pairs is processed together; for each question its own statute is the right answer and the other 63 statutes in the batch act as wrong answers, so no extra wrong examples need to be prepared. The weakness: if the same statute (498A, say, which is 10% of our pairs) appears twice in a batch, the second copy is wrongly counted as a wrong answer.

**Seed**: the number that fixes the random choices of a training run (the order of the pairs, the starting values of new weights). Two runs with different seeds give slightly different models; we train 3 seeds and average their per-query scores, so one lucky or unlucky run does not decide the result.

**Epoch**: one full pass of the training over all training pairs. Too few epochs and the model has learned little; too many and it starts to memorise. We chose the number of epochs on the dev queries.

**F1, micro F1, macro F1**: F1 balances precision (how many of the returned statutes are correct) and recall (how many of the correct ones were returned) in one number: 2·TP / (returned + correct), where TP is the number of correct statutes returned. It needs a fixed set of answers, so we take each question's **top k** statutes as its answer (k is chosen on the dev queries). **Micro F1** pools the counts of all questions, so questions with many correct statutes and the popular statutes weigh most. **Macro F1** (the ILSIC paper's, as we read its table) computes F1 per question and averages over the questions. **Macro-S F1** is our extra: F1 per statute, averaged over statutes, so a rare statute counts as much as 498A. Example: a question has 2 correct statutes, k = 3, and 1 of the 3 returned is correct: precision 1/3, recall 1/2, F1 = 2·1 / (3 + 2) = 0.4.

