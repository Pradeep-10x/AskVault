"""Run a synthetic retrieval and chat benchmark against an empty evaluation project."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import httpx

NAMES = "Alder Birch Cedar Dogwood Elm Fir Hawthorn Juniper Maple Oak Pine Willow".split()
QUESTIONS = (
    "When is the {name} renewal?",
    "What notice does {name} require?",
    "What is the service code for {name}?",
    "Where is the {name} office?",
    "What is the cancellation fee for {name}?",
)


def corpus():
    """Return unique facts and a deliberately absent fact for each contract."""
    for i, name in enumerate(NAMES):
        values = [f"2031-09-{i+10}", str(31+i), f"SV{8300+i}", f"Room {601+i}", None]
        passage = (
            f"{name} renewal: {values[0]}. {name} requires {values[1]} days of notice. "
            f"Service code for {name}: {values[2]}. The {name} office is {values[3]}."
        )
        yield name, passage, values


def score(rows):
    answerable = [r for r in rows if r["expected"] is not None]
    missing = [r for r in rows if r["expected"] is None]
    citations = [hit for r in rows for hit in r["support"]]
    return {
        "questions": len(rows),
        "recall_at_5": statistics.mean(int(bool(r["rank"])) for r in answerable),
        "mrr_at_5": statistics.mean(1/r["rank"] if r["rank"] else 0 for r in answerable),
        "answer_contains_expected": statistics.mean(int(r["correct"]) for r in answerable),
        "citation_passage_precision": statistics.mean(citations) if citations else None,
        "abstention_accuracy": statistics.mean(int(r["abstained"]) for r in missing),
        "p95_first_token_ms": statistics.quantiles(
            [r["first_token_ms"] for r in rows], n=100, method="inclusive"
        )[94],
    }


def ask(client, payload):
    start = time.perf_counter()
    tokens = []
    first = None
    with client.stream("POST", "chat/stream", json=payload) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:])
                if event == "error":
                    raise RuntimeError(data["message"])
                if event == "token":
                    if first is None:
                        first = round((time.perf_counter()-start)*1000)
                    tokens.append(data["content"])
                if event == "done" and first is not None:
                    return "".join(tokens), data["citations"], first
    raise RuntimeError("Incomplete stream")


def run(client, project_id, strategy):
    rows = []
    for name, passage, values in corpus():
        for template, expected in zip(QUESTIONS, values, strict=True):
            question = template.format(name=name)
            params = {"project_id": project_id, "search_type": strategy, "top_k": 5}
            hits = client.post("search", json={**params, "query": question}).raise_for_status().json()
            rank = next((i for i, hit in enumerate(hits["results"], 1)
                         if hit["document_name"] == name+".txt" and hit["content"] == passage), None)
            answer, citations, first = ask(client, {**params, "message": question})
            rows.append({
                "question": question, "expected": expected, "rank": rank, "answer": answer,
                "correct": bool(expected and expected in answer),
                "support": [int(bool(expected) and c["excerpt"] == passage) for c in citations],
                "abstained": not citations and any(
                    term in answer.lower() for term in ("insufficient", "not provided", "not mentioned",
                        "not specified", "not enough", "cannot", "couldn’t find", "don't have", "do not have")
                ),
                "first_token_ms": first, "retrieval_ms": hits["duration_ms"],
                "cached": hits["cached"], "sources": citations,
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000/api/v1/")
    parser.add_argument("--write-files", type=Path)
    parser.add_argument("--project")
    parser.add_argument("--strategy", choices=["semantic", "keyword", "hybrid"], default="hybrid")
    args = parser.parse_args()
    if args.write_files:
        args.write_files.mkdir(exist_ok=True, parents=True)
        for name, passage, _ in corpus():
            (args.write_files / (name+".txt")).write_text(passage)
        return
    if not args.project:
        parser.error("Specify --project or --write-files")
    with httpx.Client(base_url=args.url, headers={"Authorization": "Bearer "+os.environ["EVAL_TOKEN"]},
                      timeout=180) as client:
        rows = run(client, args.project, args.strategy)
        print(json.dumps({"metrics": score(rows), "cases": rows}, indent=2))


if __name__ == "__main__":
    main()
