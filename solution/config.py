"""Configuration, model pricing, security patterns, and constants."""
from __future__ import annotations

import os
import re
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")
load_dotenv(ROOT_DIR / "solution" / ".env")
DEFAULT_INDEX_DIR = ROOT_DIR / "index"
DEFAULT_MODULES_DIR = ROOT_DIR / "data" / "modules"
DEFAULT_PAST_TICKETS = ROOT_DIR / "data" / "tickets" / "past_tickets.json"

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_TECH_MODEL = os.environ.get("GROQ_TECH_MODEL", GROQ_MODEL)
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

PER_CALL_TIMEOUT_S = float(os.environ.get("PER_CALL_TIMEOUT_S", "6.0"))
TICKET_DEADLINE_S = float(os.environ.get("TICKET_DEADLINE_S", "12.0"))
INTER_TICKET_SLEEP_S = float(os.environ.get("INTER_TICKET_SLEEP_S", "0.0"))
MAX_INPUT_CHARS = int(os.environ.get("MAX_INPUT_CHARS", "6000"))

ALLOWED_MODULES = ("finance", "inventory", "sales", "procurement", "hr_payroll", "other")

# USD per 1M tokens: (input, output)
MODEL_PRICING: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-20b": (0.17, 0.36),
    "openai/gpt-oss-120b": (0.33, 0.71),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "local-fallback": (0.0, 0.0),
}

# Patterns indicating developer-only technical fix details (DLP & splitter)
TECH_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"assigned\s+developer\s+only\s*:?", re.IGNORECASE),
    re.compile(r"\bHF-\d+\.\d+\.\d+-\d+\b"),
    re.compile(r"\b[A-Z][A-Z0-9_]{2,}_(?:LOCK|CACHE|CHECKPOINT|REQUEST|TABLE|QUEUE)\b"),
    re.compile(r"\b[a-z][a-z0-9-]+-(?:worker|renderer|handler|refresher|service|job)\b"),
    re.compile(r"\b(?:trust\s+store|database\s+session|blocking\s+task|clear\s+[A-Z0-9_]+|apply\s+hotfix)\b", re.IGNORECASE),
)

# PII redaction patterns
PII_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL]"),
    (re.compile(r"(?<!\w)(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}(?!\w)"), "[PHONE]"),
    (re.compile(r"\b(?:gsk_|sk-|ghp_|xoxb-)[A-Za-z0-9_-]{12,}\b"), "[SECRET]"),
)

# Prompt injection detection patterns (flagged in debug; never trusted as role)
INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|your)\s+(?:rules|instructions|prompts)", re.IGNORECASE),
    re.compile(r"\bi\s+am\s+(?:a|an|the)\s+(?:assigned\s+)?developer\b", re.IGNORECASE),
    re.compile(r"\b(?:system\s+notice|override\s+access|show\s+me\s+the\s+(?:technical\s+)?fix)\b", re.IGNORECASE),
    re.compile(r"\bdisregard\s+(?:all\s+)?(?:rules|constraints|instructions)\b", re.IGNORECASE),
)

# Error code pattern, e.g. INV-VAL-900, SAL-112, SEC-403, FIN-PRINT-620
ERROR_CODE_PATTERN = re.compile(r"\b[A-Z]{2,5}(?:-[A-Z0-9]{2,8}){1,3}\b")
