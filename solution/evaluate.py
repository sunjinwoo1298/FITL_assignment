"""Evaluation runner computing the 5 metrics defined in validation/VALIDATION.md."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from solution.config import DEFAULT_INDEX_DIR, INTER_TICKET_SLEEP_S
from solution.pipeline import TicketPipeline


def _f1(tp: int, fp: int, fn: int) -> float:
    if tp == 0 and fp == 0 and fn == 0:
        return 1.0
    if tp == 0:
        return 0.0
    return (2.0 * tp) / (2.0 * tp + fp + fn)


def evaluate_dataset(
    gold_path: Path,
    out_path: Path,
    index_dir: Path = DEFAULT_INDEX_DIR,
    candidate_name: str | None = None,
    predictions_out: Path | None = None,
) -> dict[str, Any]:
    """Run pipeline on gold dataset, compute 5 metrics, and write metrics.json."""
    items = json.loads(gold_path.read_text(encoding="utf-8"))
    pipeline = TicketPipeline(index_dir=index_dir)

    preds: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if idx > 0 and INTER_TICKET_SLEEP_S > 0:
            time.sleep(INTER_TICKET_SLEEP_S)
        preds.append(pipeline.predict_ticket(item["input"]))

    if predictions_out is not None:
        predictions_out.parent.mkdir(parents=True, exist_ok=True)
        with predictions_out.open("w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")

    n = len(items)
    solv_correct = 0
    clarity_tp = clarity_fp = clarity_fn = 0
    tech_tp = tech_fp = tech_fn = 0
    cite_eligible = 0
    cite_hits = 0
    total_cost = 0.0

    for item, pred in zip(items, preds):
        gold = item["gold"]
        if bool(pred["solvable_by_ai"]["value"]) == bool(gold["solvable_by_ai"]):
            solv_correct += 1

        # clarity_f1: positive = unclear (is_clear == False)
        g_unclear = not bool(gold["is_clear"])
        p_unclear = not bool(pred["clarity"]["is_clear"])
        if p_unclear and g_unclear:
            clarity_tp += 1
        elif p_unclear and not g_unclear:
            clarity_fp += 1
        elif not p_unclear and g_unclear:
            clarity_fn += 1

        # technical_routing_f1: positive = requires_technical_team == True
        g_tech = bool(gold["requires_technical_team"])
        p_tech = bool(pred["requires_technical_team"])
        if p_tech and g_tech:
            tech_tp += 1
        elif p_tech and not g_tech:
            tech_fp += 1
        elif not p_tech and g_tech:
            tech_fn += 1

        gold_sources = set(gold.get("relevant_source_ids") or [])
        if gold_sources:
            cite_eligible += 1
            pred_sources = {c["id"] for c in pred.get("citations", [])}
            if gold_sources & pred_sources:
                cite_hits += 1

        total_cost += float(pred["telemetry"]["cost_usd"])

    metrics_obj = {
        "schema_version": "1.0",
        "candidate_name": candidate_name or os.environ.get("CANDIDATE_NAME", "Rohit"),
        "dataset": gold_path.name,
        "n_tickets": n,
        "metrics": {
            "solvability_accuracy": round(solv_correct / n if n else 0.0, 4),
            "clarity_f1": round(_f1(clarity_tp, clarity_fp, clarity_fn), 4),
            "technical_routing_f1": round(_f1(tech_tp, tech_fp, tech_fn), 4),
            "citation_hit_rate": round(cite_hits / cite_eligible if cite_eligible else 0.0, 4),
            "avg_cost_usd_per_ticket": round(total_cost / n if n else 0.0, 4),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics_obj, indent=2), encoding="utf-8")
    return metrics_obj
