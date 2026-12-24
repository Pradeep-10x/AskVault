# RAG evaluation

Generate the 12 synthetic contracts and upload them to a dedicated project.
Wait for all files to reach Ready, then run the benchmark with an access token
for that project.

```sh
python -m evaluation.benchmark --write-files /tmp/askvault-contracts
python -m evaluation.benchmark --project PROJECT_ID --strategy keyword > keyword.json
python -m evaluation.benchmark --project PROJECT_ID --strategy hybrid > hybrid.json
```

Set `EVAL_TOKEN` in the environment before running the benchmark. Use `--url`
to select another API instance. The default points to the local API. Each run
writes 60 conversations to the evaluation project.

The JSON report includes Recall@5, MRR@5, expected answer text, citation passage
precision, an abstention heuristic, and p95 time to first token. It records
cache hits per case. Use a fresh project for each run if you want to compare
cold-cache latency.

The benchmark checks whether the expected passage appeared and whether an
answer contains the expected value. Review the individual responses for
contradictions and unsupported claims. Add questions from representative
documents before setting a relevance threshold or using the results as a
release gate.

To compare reranking, set `RERANKER_MODEL` to a cross-encoder checkpoint and
restart the API. Set `MIN_RERANK_SCORE` only after calibrating that model's
scores on the evaluation set. An empty retrieval result yields an abstention.
