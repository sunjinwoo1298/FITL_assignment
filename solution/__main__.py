"""CLI entrypoint supporting `index`, `predict`, `evaluate`, and `view`."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from solution.access import filter_ticket_for_viewer, load_prediction_by_id
from solution.config import DEFAULT_INDEX_DIR, INTER_TICKET_SLEEP_S
from solution.evaluate import evaluate_dataset
from solution.indexing import build_index
from solution.pipeline import TicketPipeline


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m solution", description="AI Support Ticket Assistant")
    sub = parser.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Build or update the knowledge-base index")
    p_idx.add_argument("--tickets", required=True, type=Path, help="Path to past_tickets.json")
    p_idx.add_argument("--index-dir", default=DEFAULT_INDEX_DIR, type=Path)
    p_idx.add_argument("--force", action="store_true")

    p_pred = sub.add_parser("predict", help="Predict on a JSONL file of tickets")
    p_pred.add_argument("--input", required=True, type=Path)
    p_pred.add_argument("--output", required=True, type=Path)
    p_pred.add_argument("--index-dir", default=DEFAULT_INDEX_DIR, type=Path)

    p_eval = sub.add_parser("evaluate", help="Evaluate on gold dataset and write metrics.json")
    p_eval.add_argument("--gold", required=True, type=Path)
    p_eval.add_argument("--out", required=True, type=Path)
    p_eval.add_argument("--predictions-out", type=Path, default=None)
    p_eval.add_argument("--candidate-name", default=None)
    p_eval.add_argument("--index-dir", default=DEFAULT_INDEX_DIR, type=Path)

    p_view = sub.add_parser("view", help="View one ticket filtered by viewer role")
    p_view.add_argument("--predictions", required=True, type=Path)
    p_view.add_argument("--ticket-id", required=True)
    p_view.add_argument("--role", required=True)
    p_view.add_argument("--user", default=None)
    p_view.add_argument("--assigned-to", default=None)

    args = parser.parse_args()

    if args.command == "index":
        res = build_index(tickets_path=args.tickets, index_dir=args.index_dir, force=args.force)
        print(json.dumps(res))
    elif args.command == "predict":
        pipeline = TicketPipeline(index_dir=args.index_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with args.input.open("r", encoding="utf-8") as fin, args.output.open("w", encoding="utf-8") as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                if count > 0 and INTER_TICKET_SLEEP_S > 0:
                    time.sleep(INTER_TICKET_SLEEP_S)
                ticket = json.loads(line)
                pred = pipeline.predict_ticket(ticket)
                fout.write(json.dumps(pred) + "\n")
                count += 1
        print(json.dumps({"status": "predicted", "count": count, "output": str(args.output)}))
    elif args.command == "evaluate":
        res = evaluate_dataset(
            gold_path=args.gold,
            out_path=args.out,
            index_dir=args.index_dir,
            candidate_name=args.candidate_name,
            predictions_out=args.predictions_out,
        )
        print(json.dumps(res, indent=2))
    elif args.command == "view":
        rec = load_prediction_by_id(args.predictions, args.ticket_id)
        if rec is None:
            print(json.dumps({"error": f"Ticket {args.ticket_id} not found"}), file=sys.stderr)
            sys.exit(1)
        filtered = filter_ticket_for_viewer(
            rec,
            role=args.role,
            user=args.user,
            assigned_to=args.assigned_to,
        )
        print(json.dumps(filtered, indent=2))


if __name__ == "__main__":
    main()
