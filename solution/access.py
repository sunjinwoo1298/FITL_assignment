"""Deterministic Role-Based Access Control (RBAC) for ticket viewing (R5)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from solution.config import DEFAULT_INDEX_DIR

VALID_ROLES = {"client", "support", "functional", "developer"}


def _log_access(
    audit_path: Path,
    ticket_id: str,
    role: str,
    user: str | None,
    assigned_to: str | None,
    granted_technical: bool,
) -> None:
    """Append an audit record without storing any restricted solution text."""
    try:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "ticket_id": ticket_id,
            "role": role,
            "user": user,
            "assigned_to": assigned_to,
            "technical_access_granted": granted_technical,
        }
        with audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        pass


def filter_ticket_for_viewer(
    prediction: dict[str, Any],
    role: str,
    user: str | None = None,
    assigned_to: str | None = None,
    audit_path: Path | None = None,
) -> dict[str, Any]:
    """Return a role-filtered view of a prediction record.

    Unknown roles safely fall back to 'client'.
    """
    norm_role = role.strip().lower() if isinstance(role, str) else "client"
    if norm_role not in VALID_ROLES:
        norm_role = "client"

    ticket_id = prediction.get("ticket_id", "")
    requires_tech = bool(prediction.get("requires_technical_team", False))
    visibility = prediction.get("visibility", "manual")
    solution = prediction.get("solution")
    is_assigned_dev = (
        norm_role == "developer"
        and bool(user)
        and bool(assigned_to)
        and user == assigned_to
    )

    _log_access(
        audit_path or (DEFAULT_INDEX_DIR / "audit.log"),
        ticket_id=ticket_id,
        role=norm_role,
        user=user,
        assigned_to=assigned_to,
        granted_technical=bool(is_assigned_dev and requires_tech),
    )

    view: dict[str, Any] = {
        "ticket_id": ticket_id,
        "viewer_role": norm_role,
        "classification": prediction.get("classification"),
        "solvable_by_ai": prediction.get("solvable_by_ai"),
        "clarity": prediction.get("clarity"),
        "visibility": visibility,
        "requires_technical_team": requires_tech,
        "solution": solution,
        "citations": prediction.get("citations", []),
        "confidence": prediction.get("confidence", 0.0),
    }

    if visibility == "manual":
        view["escalation_status"] = "Routed to human support for manual handling."
        return view

    if not requires_tech:
        return view

    if is_assigned_dev:
        view["technical_solution"] = prediction.get("technical_solution")
        view["escalation_status"] = "Assigned developer view: full technical details shown."
    elif norm_role == "client":
        view["escalation_status"] = "This ticket has been escalated to the technical team."
    else:
        # support, functional, or unassigned developer
        summary = solution.get("summary", "") if isinstance(solution, dict) else ""
        view["escalation_status"] = "Technical ticket: escalated to the assigned developer."
        view["non_technical_summary"] = summary

    return view


def load_prediction_by_id(predictions_path: Path, ticket_id: str) -> dict[str, Any] | None:
    """Find and parse a single prediction record by ticket_id from a JSONL file."""
    with predictions_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("ticket_id") == ticket_id:
                return obj
    return None
