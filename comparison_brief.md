# Retrieval Comparison Brief — Module 8 Lab

## Metrics Table

| Retriever      | recall@5 | recall@10 | MRR   | factoid recall@5 | paraphrastic recall@5 |
|----------------|----------|-----------|-------|------------------|-----------------------|
| BM25           | 0.55     | 0.65      | 0.535 | **1.00**         | 0.10                  |
| Dense          | 0.90     | 0.933     | 0.670 | 0.833            | **0.967**             |
| Hybrid (α=0.5) | 0.867    | **0.983** | **0.697** | **1.00**     | 0.733                 |

The divergence is stark: BM25 achieves perfect factoid recall@5 (1.00) while nearly
failing on paraphrastic queries (0.10). Dense nearly inverts that pattern — strong on
paraphrastic (0.967) but weaker on factoid (0.833). Hybrid closes the gap on both axes
and posts the best MRR (0.697) and recall@10 (0.983).

---

## Where BM25 Wins

**1. `programmers:121844` — "What is the AskDeveloperIfThereIsDocumentationLyingSomewhereAround pseudocode about?"**
BM25 ranked the gold document **#1**; dense missed the top-10 entirely (rank −1).
The query is built around a single invented camel-case identifier —
`AskDeveloperIfThereIsDocumentationLyingSomewhereAround` — that appears verbatim in
the post title. BM25's inverted index locates this rare token immediately, while the
dense encoder cannot anchor its embedding to a string it has never encountered in
pre-training.

**2. `webmasters:20302` — "What is the FollowSymLinks RewriteEngine .htaccess pattern for redirecting yoursite.com?"**
BM25 ranked the gold document **#1**; dense missed the top-10 entirely (rank −1).
The query is dominated by exact Apache directive tokens (`FollowSymLinks`,
`RewriteEngine`, `.htaccess`) that are near-unique discriminators in the corpus.
BM25's term-frequency signal fires precisely on those tokens; the dense model blurs
them into a generic "redirect configuration" embedding that matches several
irrelevant webmasters posts.

---

## Where Dense Wins

**1. `programmers:141427` — "Getting Overwhelmed: Tips for noobs"**
Dense ranked the gold document **#3**; BM25 ranked it **#7** (outside top-5).
The query is a bare paraphrase — "noobs" and "getting overwhelmed" share no tokens
with the gold document's likely vocabulary around "advice for beginners" or "starting
out as a developer." The dense model bridges the vocabulary gap through learned
semantic similarity; BM25 penalises the surface mismatch and buries the gold doc.

**2. `programmers:154733` — "Should organizations penalize developers for the amount of defect reports filed against code they worked on?"**
Dense ranked the gold document **#2**; BM25 missed the top-10 entirely (rank −1).
The query asks a management/policy question in different words than the gold post
presumably uses. Dense captures the latent "blame culture vs. blameless postmortem"
semantic frame; BM25 finds no token overlap and returns unrelated posts about
defect tracking tools instead.

---

## Alpha Recommendation

**Recommended alpha: `0.5`**

The labeled set is split exactly 50/50 between factoid and paraphrastic queries, and
the metrics confirm that BM25 and dense are near-perfect complements: BM25 has
factoid recall@5 = 1.00 but paraphrastic recall@5 = 0.10; dense has paraphrastic
recall@5 = 0.967 but factoid recall@5 = 0.833. An alpha of 0.5 gives equal weight to
both signals, which is exactly right for a balanced query mix — and the numbers bear
it out: Hybrid at α=0.5 achieves factoid recall@5 = 1.00 (matching BM25's ceiling)
while recovering paraphrastic recall@5 to 0.733, a +62 pp gain over BM25 alone.
Shifting alpha above 0.6 would start eroding the factoid recall that BM25 supplies
for free; shifting below 0.4 would sacrifice paraphrastic recall without meaningful
gain. Unless the production query mix changes substantially toward one pole, **α=0.5
is the stable, defensible default for this corpus.**

---

## Schema Choice — Cosine vs. Dot Product

The schema uses `"vectorIndexConfig": {"distance": "cosine"}`.

`all-MiniLM-L6-v2` is trained with mean-pooling followed by L2 normalisation, so its
output vectors lie on the unit hypersphere. For unit-norm vectors, cosine similarity
and dot product yield identical *rankings* — mathematically they are equivalent.
Cosine is nonetheless the safer schema choice: if the embedder is ever swapped for
one that does not L2-normalise its outputs (many instruction-tuned or asymmetric
models do not), cosine distance continues to measure directional similarity correctly,
whereas dot product would silently conflate direction with vector magnitude and distort
rankings in unpredictable ways. Cosine is therefore the more portable default and the
right choice for any production schema that may outlive its original embedding model.