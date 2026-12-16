"""Hybrid retrieval (SQLite FTS5 BM25 + dense embeddings + link table + RRF)."""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from solution.config import DEFAULT_INDEX_DIR, ERROR_CODE_PATTERN
from solution.indexing import embed_texts


def extract_signals(
    subject: str,
    description: str,
    attachments_text: str | None = None,
    portal_module: str | None = None,
) -> dict[str, Any]:
    """Extract error codes, sub-clauses, and normalized query signals."""
    combined = " ".join(p for p in (subject, description, attachments_text or "") if p).strip()
    error_codes = list(dict.fromkeys(ec.upper() for ec in ERROR_CODE_PATTERN.findall(combined)))

    # Split multi-intent descriptions into sub-clauses (handles mixed tickets like T-20011, T-20014)
    raw_clauses = re.split(r"(?<=[.!?])\s+|\b(?:also|additionally)\b", description or "", flags=re.I)
    sub_queries = [subject.strip()] if subject and subject.strip() else []
    for c in raw_clauses:
        c = c.strip(" ,;.")
        if len(c) >= 12 and c not in sub_queries:
            sub_queries.append(c)
    if not sub_queries and combined:
        sub_queries = [combined]

    return {
        "full_query": combined,
        "sub_queries": sub_queries[:4],
        "error_codes": error_codes,
        "portal_module": (portal_module or "").strip().lower() or None,
    }


def _fts_query_str(text: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_]{2,}", text)
    if not tokens:
        return ""
    # OR query for broad lexical recall in FTS5
    return " OR ".join(f'"{t}"' for t in tokens[:24])


class HybridRetriever:
    """Loads public and restricted stores from disk and runs hybrid RRF search."""

    def __init__(self, index_dir: Path = DEFAULT_INDEX_DIR) -> None:
        self.index_dir = Path(index_dir)
        self.db_path = self.index_dir / "kb.sqlite"
        if not self.db_path.exists():
            raise FileNotFoundError(f"Index not found at {self.db_path}. Run `python -m solution index` first.")

        self.public_ids: list[str] = json.loads((self.index_dir / "public_ids.json").read_text(encoding="utf-8"))
        self.public_vecs: np.ndarray = np.load(self.index_dir / "public_vecs.npy")
        self.restricted_ids: list[str] = json.loads((self.index_dir / "restricted_ids.json").read_text(encoding="utf-8"))
        self.restricted_vecs: np.ndarray = np.load(self.index_dir / "restricted_vecs.npy")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def search_public(self, signals: dict[str, Any], top_k: int = 5) -> list[dict[str, Any]]:
        """Search ONLY the public store using BM25 + dense vectors + link table + RRF."""
        conn = self._connect()
        try:
            rrf_scores: dict[str, float] = {}
            matched_links: dict[str, list[str]] = {}
            k_rrf = 60.0

            # 1. Exact link-table lookup for error codes
            for ec in signals.get("error_codes", []):
                rows = conn.execute(
                    "SELECT source_id FROM links WHERE key_type='error_code' AND key_value=?",
                    (ec,),
                ).fetchall()
                for r in rows:
                    sid = r["source_id"]
                    rrf_scores[sid] = rrf_scores.get(sid, 0.0) + 0.08
                    matched_links.setdefault(sid, []).append(ec)

            # 2. BM25 (FTS5) + Dense Vector Search over full query and sub-queries
            queries = [signals["full_query"]] + [
                q for q in signals.get("sub_queries", []) if q != signals["full_query"]
            ]
            if queries and len(self.public_vecs) > 0:
                q_vecs = embed_texts(queries)
            else:
                q_vecs = np.zeros((0, 384), dtype=np.float32)

            for qi, q_text in enumerate(queries):
                weight = 1.0 if qi == 0 else 0.7
                fts_q = _fts_query_str(q_text)
                if fts_q:
                    try:
                        bm25_rows = conn.execute(
                            "SELECT id FROM public_fts WHERE public_fts MATCH ? ORDER BY rank LIMIT 15",
                            (fts_q,),
                        ).fetchall()
                        for rank, r in enumerate(bm25_rows):
                            sid = r["id"]
                            rrf_scores[sid] = rrf_scores.get(sid, 0.0) + weight / (k_rrf + rank + 1)
                    except sqlite3.OperationalError:
                        pass

                if len(q_vecs) > qi and len(self.public_vecs) > 0:
                    sims = self.public_vecs @ q_vecs[qi]
                    top_idx = np.argsort(-sims)[:15]
                    for rank, idx in enumerate(top_idx):
                        sid = self.public_ids[int(idx)]
                        sim_val = float(sims[int(idx)])
                        if sim_val > 0.15:
                            rrf_scores[sid] = rrf_scores.get(sid, 0.0) + (weight * (1.0 + sim_val)) / (k_rrf + rank + 1)

            if not rrf_scores:
                return []

            # Fetch metadata and apply soft module boost (never hard filter)
            portal_mod = signals.get("portal_module")
            placeholders = ",".join("?" for _ in rrf_scores)
            docs = conn.execute(
                f"SELECT id, source_type, module, title, text, error_codes, resolved_by_role "
                f"FROM public_docs WHERE id IN ({placeholders})",
                list(rrf_scores.keys()),
            ).fetchall()

            results: list[dict[str, Any]] = []
            max_raw = max(rrf_scores.values()) or 1.0
            for d in docs:
                sid = d["id"]
                score = rrf_scores[sid] / max_raw
                if portal_mod and d["module"] == portal_mod:
                    score = min(1.0, score + 0.05)
                results.append({
                    "id": sid,
                    "source_type": d["source_type"],
                    "module": d["module"],
                    "title": d["title"],
                    "text": d["text"],
                    "error_codes": json.loads(d["error_codes"] or "[]"),
                    "resolved_by_role": d["resolved_by_role"],
                    "matched_links": matched_links.get(sid, []),
                    "score": round(score, 4),
                })

            results.sort(key=lambda x: x["score"], reverse=True)
            return results[:top_k]
        finally:
            conn.close()

    def search_restricted(self, signals: dict[str, Any], top_k: int = 3) -> list[dict[str, Any]]:
        """Search ONLY the restricted store. Called exclusively by Technical Writer."""
        if not self.restricted_ids:
            return []
        conn = self._connect()
        try:
            rrf_scores: dict[str, float] = {}
            k_rrf = 60.0

            for ec in signals.get("error_codes", []):
                rows = conn.execute(
                    "SELECT source_id FROM links WHERE key_type='error_code' AND key_value=?",
                    (ec,),
                ).fetchall()
                for r in rows:
                    sid = r["source_id"]
                    rrf_scores[sid] = rrf_scores.get(sid, 0.0) + 0.1

            q_text = signals["full_query"]
            fts_q = _fts_query_str(q_text)
            if fts_q:
                try:
                    bm25_rows = conn.execute(
                        "SELECT id FROM restricted_fts WHERE restricted_fts MATCH ? ORDER BY rank LIMIT 10",
                        (fts_q,),
                    ).fetchall()
                    for rank, r in enumerate(bm25_rows):
                        sid = r["id"]
                        rrf_scores[sid] = rrf_scores.get(sid, 0.0) + 1.0 / (k_rrf + rank + 1)
                except sqlite3.OperationalError:
                    pass

            if len(self.restricted_vecs) > 0:
                q_vec = embed_texts([q_text])[0]
                sims = self.restricted_vecs @ q_vec
                top_idx = np.argsort(-sims)[:10]
                for rank, idx in enumerate(top_idx):
                    sid = self.restricted_ids[int(idx)]
                    rrf_scores[sid] = rrf_scores.get(sid, 0.0) + 1.0 / (k_rrf + rank + 1)

            if not rrf_scores:
                return []

            placeholders = ",".join("?" for _ in rrf_scores)
            docs = conn.execute(
                f"SELECT id, source_type, module, root_cause, text, error_codes "
                f"FROM restricted_docs WHERE id IN ({placeholders})",
                list(rrf_scores.keys()),
            ).fetchall()

            results = []
            max_raw = max(rrf_scores.values()) or 1.0
            for d in docs:
                sid = d["id"]
                results.append({
                    "id": sid,
                    "source_type": d["source_type"],
                    "module": d["module"],
                    "root_cause": d["root_cause"],
                    "text": d["text"],
                    "error_codes": json.loads(d["error_codes"] or "[]"),
                    "score": round(rrf_scores[sid] / max_raw, 4),
                })
            results.sort(key=lambda x: x["score"], reverse=True)
            return results[:top_k]
        finally:
            conn.close()
