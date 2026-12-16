"""Offline knowledge-base indexing: Loader, Splitter, Anonymiser, Change Tracker, SQLite FTS5 + Embeddings."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from solution.config import (
    DEFAULT_INDEX_DIR,
    DEFAULT_MODULES_DIR,
    DEFAULT_PAST_TICKETS,
    EMBEDDING_MODEL,
    ERROR_CODE_PATTERN,
    PII_PATTERNS,
    TECH_LEAK_PATTERNS,
)

_EMBEDDER = None


def get_embedder():
    """Lazy-load local fastembed model, returning None if unavailable offline."""
    global _EMBEDDER
    if _EMBEDDER is False:
        return None
    if _EMBEDDER is None:
        try:
            from fastembed import TextEmbedding

            _EMBEDDER = TextEmbedding(model_name=EMBEDDING_MODEL)
        except Exception:
            _EMBEDDER = False
            return None
    return _EMBEDDER


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed texts into L2-normalized float32 vectors (with deterministic hash fallback)."""
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)

    embedder = get_embedder()
    if embedder is not None:
        vecs = np.array(list(embedder.embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms

    # Deterministic 384-dim feature-hashing fallback for offline/restricted environments
    dim = 384
    vecs = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        tokens = re.findall(r"[a-z0-9_-]+", text.lower())
        for tok in tokens:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            vecs[i, h % dim] += 1.0
        norm = np.linalg.norm(vecs[i])
        if norm > 0:
            vecs[i] /= norm
    return vecs


def anonymise_text(text: str | None, client_id: str | None = None) -> str:
    """Remove client identifiers and PII patterns from text."""
    if not text:
        return ""
    out = text
    if client_id:
        out = out.replace(client_id, "[CLIENT]")
    for pat, repl in PII_PATTERNS:
        out = pat.sub(repl, out)
    return out


def is_technical_sentence(sentence: str) -> bool:
    """Return True if a sentence contains developer-only technical indicators."""
    return any(pat.search(sentence) for pat in TECH_LEAK_PATTERNS)


def split_ticket_content(ticket: dict[str, Any]) -> tuple[str, str]:
    """Split a past ticket into (public_text, restricted_text) at sentence level."""
    cid = ticket.get("client_id")
    subject = anonymise_text(ticket.get("subject", ""), cid)
    desc = anonymise_text(ticket.get("description", ""), cid)
    att = anonymise_text(ticket.get("attachments_text"), cid)

    public_parts = [p for p in (subject, desc, att) if p]
    restricted_parts: list[str] = []

    is_dev_ticket = ticket.get("resolved_by_role") == "developer"
    root_cause = anonymise_text(ticket.get("root_cause", ""), cid)
    if root_cause:
        if is_dev_ticket or is_technical_sentence(root_cause):
            restricted_parts.append(f"Root cause: {root_cause}")
        else:
            public_parts.append(f"Root cause: {root_cause}")

    sol = anonymise_text(ticket.get("solution", ""), cid)
    if sol:
        sentences = re.split(r"(?<=[.!?])\s+", sol.strip())
        for sent in sentences:
            if not sent:
                continue
            if is_technical_sentence(sent):
                restricted_parts.append(sent)
            elif is_dev_ticket and not any(
                k in sent.lower() for k in ("ask ", "support ", "client", "stores ", "finance ", "pause ")
            ):
                restricted_parts.append(sent)
            else:
                public_parts.append(sent)

    steps = ticket.get("resolution_steps") or []
    for step in steps:
        clean_step = anonymise_text(str(step), cid)
        if is_technical_sentence(clean_step) or is_dev_ticket:
            restricted_parts.append(f"Step: {clean_step}")
        else:
            public_parts.append(f"Step: {clean_step}")

    return "\n".join(public_parts).strip(), "\n".join(restricted_parts).strip()


def split_module_note(text: str) -> tuple[str, str]:
    """Split module note lines into public and restricted text."""
    pub_lines: list[str] = []
    rest_lines: list[str] = []
    for line in text.splitlines():
        if is_technical_sentence(line):
            rest_lines.append(line)
        else:
            pub_lines.append(line)
    return "\n".join(pub_lines).strip(), "\n".join(rest_lines).strip()


def _compute_file_hashes(tickets_path: Path, modules_dir: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    if tickets_path.exists():
        hashes[str(tickets_path.name)] = hashlib.sha256(tickets_path.read_bytes()).hexdigest()
    if modules_dir.exists():
        for p in sorted(modules_dir.glob("*.txt")):
            hashes[f"modules/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def build_index(
    tickets_path: Path = DEFAULT_PAST_TICKETS,
    modules_dir: Path = DEFAULT_MODULES_DIR,
    index_dir: Path = DEFAULT_INDEX_DIR,
    force: bool = False,
) -> dict[str, Any]:
    """Build or incrementally update the SQLite FTS5 + vector index. Idempotent."""
    index_dir.mkdir(parents=True, exist_ok=True)
    hashes_path = index_dir / "hashes.json"
    db_path = index_dir / "kb.sqlite"

    current_hashes = _compute_file_hashes(tickets_path, modules_dir)
    if not force and hashes_path.exists() and db_path.exists():
        try:
            old_hashes = json.loads(hashes_path.read_text(encoding="utf-8"))
            if old_hashes == current_hashes and (index_dir / "public_vecs.npy").exists():
                return {"status": "unchanged", "index_dir": str(index_dir)}
        except (json.JSONDecodeError, OSError):
            pass

    tickets = json.loads(tickets_path.read_text(encoding="utf-8"))
    public_records: list[dict[str, Any]] = []
    restricted_records: list[dict[str, Any]] = []
    links: list[tuple[str, str, str]] = []

    for t in tickets:
        tid = t["ticket_id"]
        mod = (t.get("module") or "").strip().lower()
        err_codes = list(dict.fromkeys(t.get("error_codes") or ERROR_CODE_PATTERN.findall(
            f"{t.get('subject', '')} {t.get('description', '')}"
        )))
        cfg_keys = list(t.get("config_keys") or [])
        pub_text, rest_text = split_ticket_content(t)

        public_records.append({
            "id": tid,
            "source_type": "ticket",
            "module": mod,
            "title": anonymise_text(t.get("subject", ""), t.get("client_id")),
            "text": pub_text,
            "error_codes": json.dumps(err_codes),
            "config_keys": json.dumps(cfg_keys),
            "resolved_by_role": t.get("resolved_by_role", ""),
        })

        if rest_text:
            restricted_records.append({
                "id": tid,
                "source_type": "ticket",
                "module": mod,
                "root_cause": anonymise_text(t.get("root_cause", ""), t.get("client_id")),
                "text": rest_text,
                "error_codes": json.dumps(err_codes),
                "config_keys": json.dumps(cfg_keys),
            })

        for ec in err_codes:
            links.append(("error_code", ec.upper(), tid))
        for ck in cfg_keys:
            links.append(("config_key", ck.lower(), tid))
        if mod:
            links.append(("module", mod, tid))

    if modules_dir.exists():
        for p in sorted(modules_dir.glob("*.txt")):
            mod_name = p.stem.lower()
            mod_id = f"MOD-{p.stem.upper()}"
            raw = p.read_text(encoding="utf-8")
            pub_text, rest_text = split_module_note(raw)
            public_records.append({
                "id": mod_id,
                "source_type": "module_note",
                "module": mod_name,
                "title": f"{mod_name} module notes",
                "text": pub_text,
                "error_codes": "[]",
                "config_keys": "[]",
                "resolved_by_role": "functional",
            })
            if rest_text:
                restricted_records.append({
                    "id": mod_id,
                    "source_type": "module_note",
                    "module": mod_name,
                    "root_cause": "",
                    "text": rest_text,
                    "error_codes": "[]",
                    "config_keys": "[]",
                })
            links.append(("module", mod_name, mod_id))

    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE public_docs (
                id TEXT PRIMARY KEY,
                source_type TEXT,
                module TEXT,
                title TEXT,
                text TEXT,
                error_codes TEXT,
                config_keys TEXT,
                resolved_by_role TEXT
            )
        """)
        cur.execute("""
            CREATE VIRTUAL TABLE public_fts USING fts5(
                id UNINDEXED, module, title, text, error_codes, config_keys
            )
        """)
        cur.execute("""
            CREATE TABLE restricted_docs (
                id TEXT PRIMARY KEY,
                source_type TEXT,
                module TEXT,
                root_cause TEXT,
                text TEXT,
                error_codes TEXT,
                config_keys TEXT
            )
        """)
        cur.execute("""
            CREATE VIRTUAL TABLE restricted_fts USING fts5(
                id UNINDEXED, module, root_cause, text, error_codes, config_keys
            )
        """)
        cur.execute("CREATE TABLE links (key_type TEXT, key_value TEXT, source_id TEXT)")
        cur.execute("CREATE INDEX idx_links_kv ON links(key_type, key_value)")

        for r in public_records:
            cur.execute(
                "INSERT INTO public_docs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (r["id"], r["source_type"], r["module"], r["title"], r["text"],
                 r["error_codes"], r["config_keys"], r["resolved_by_role"]),
            )
            cur.execute(
                "INSERT INTO public_fts VALUES (?, ?, ?, ?, ?, ?)",
                (r["id"], r["module"], r["title"], r["text"], r["error_codes"], r["config_keys"]),
            )

        for r in restricted_records:
            cur.execute(
                "INSERT INTO restricted_docs VALUES (?, ?, ?, ?, ?, ?, ?)",
                (r["id"], r["source_type"], r["module"], r["root_cause"], r["text"],
                 r["error_codes"], r["config_keys"]),
            )
            cur.execute(
                "INSERT INTO restricted_fts VALUES (?, ?, ?, ?, ?, ?)",
                (r["id"], r["module"], r["root_cause"], r["text"], r["error_codes"], r["config_keys"]),
            )

        cur.executemany("INSERT INTO links VALUES (?, ?, ?)", links)
        conn.commit()
    finally:
        conn.close()

    pub_vecs = embed_texts([r["text"] for r in public_records])
    np.save(index_dir / "public_vecs.npy", pub_vecs)
    (index_dir / "public_ids.json").write_text(
        json.dumps([r["id"] for r in public_records]), encoding="utf-8"
    )

    rest_vecs = embed_texts([r["text"] for r in restricted_records])
    np.save(index_dir / "restricted_vecs.npy", rest_vecs)
    (index_dir / "restricted_ids.json").write_text(
        json.dumps([r["id"] for r in restricted_records]), encoding="utf-8"
    )

    hashes_path.write_text(json.dumps(current_hashes, indent=2), encoding="utf-8")
    return {
        "status": "indexed",
        "public_docs": len(public_records),
        "restricted_docs": len(restricted_records),
        "links": len(links),
        "index_dir": str(index_dir),
    }
