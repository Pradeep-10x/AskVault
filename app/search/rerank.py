"""Optional cross-encoder scoring, called in a worker thread."""

from functools import lru_cache

from app.config import settings
from app.schemas.search import SearchResult


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(settings.reranker_model)


def rerank(query: str, rows: list[SearchResult], limit: int) -> list[SearchResult]:
    scores = _model().predict([(query, row.content) for row in rows])
    for row, score in zip(rows, scores, strict=True):
        row.rerank_score = float(score)
    rows.sort(key=lambda row: row.rerank_score, reverse=True)
    return rows[:limit]
