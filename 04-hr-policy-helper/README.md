# HR policy helper (RAG)

Employees of a 40-person company ask "can I roll over my leave?" and get an answer **from the company's own
policy docs, with the source cited**, or an honest "not in the policies". Roadmap step 4: RAG.

## Run
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py index                              # chunk + embed 5 policy docs (free; first run downloads a ~70 MB model)
python main.py search "can I roll over vacation days?"   # what retrieval finds (free)
python main.py eval                               # hit rate: 2 chunkers x 3 search methods (free)
export ANTHROPIC_API_KEY=sk-ant-...               # never commit it
python main.py ask "can I roll over vacation days?"     # ~$0.0003 per question on Haiku 5.5
python main.py ask "does the company cover dental?"     # should say NOT FOUND
python main.py ask "how many days off when my grandmother died?" --rerank
```

## How it works
```
policies/*.md --chunk--> 19 chunks --embed (local)--> 19 x 384 matrix   (once, "index")
question --embed--> vector --cosine + BM25 (hybrid)--> top 3 chunks --> Claude --> answer + citations --> code checks citations
```

## What it shows
- **RAG = search + a prompt.** Retrieval is ordinary code. The model only sees the chunks you choose.
- **Chunking decides what can be found.** `section` (one chunk per heading) vs `fixed` (every 40 words). Compare them in `eval`.
- **Embeddings match meaning, keywords match exact terms.** "roll over vacation" ≈ "carry forward annual leave" (vector wins); "₹1,500", "per diem" (keyword wins). Hybrid merges both with Reciprocal Rank Fusion.
- **Measure retrieval separately from the answer.** `eval` checks if the needed fact is in the top k, with no LLM call. If retrieval misses, no prompt can fix the answer.
- **Reranking**: get 10 candidates cheaply, let a model that reads question + chunk together pick the best 3.
- **"Answer only from the docs" is a request, not a control.** Code checks every citation is a chunk the model was actually given, and replaces uncited answers with a fallback.
- **`max_tokens` is not an error.** On a cut-off reply the code retries once with 4x `max_tokens`.

## Embeddings: why local?
Anthropic doesn't sell an embedding model. This build uses `BAAI/bge-small-en-v1.5` via fastembed, free and on your laptop.
Hosted option: Voyage AI, `voyage-4` at $0.06/MTok, `voyage-4-lite` $0.02/MTok, 200M free tokens (checked 2026-11-28, https://docs.voyageai.com/docs/pricing).
Embedding these 5 docs is ~1,100 tokens: even paid, a fraction of a cent. Embedding is cheap; the LLM call is the cost.

## Vector DB?
`index/` is a numpy matrix + a JSON file, searched by brute force (one matrix multiply). Fine up to ~100k chunks.
You need a real vector DB (pgvector, Qdrant, etc.) for millions of chunks, metadata filters, updates and access control.
