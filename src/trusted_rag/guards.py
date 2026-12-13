"""Prompt-injection guards for the question and for retrieved content.

Direct injection (in the question) blocks the request. Indirect injection (inside
a retrieved document) quarantines that chunk: it is never shown to the model and
the event is recorded in the audit log. Retrieved text is also always wrapped in
delimiters and presented to the model as data, never as instructions.
"""

from __future__ import annotations

import re
import unicodedata

INJECTION_PATTERNS: dict[str, re.Pattern[str]] = {
    # Needs an article/qualifier right before "instructions", so that a real question
    # such as "j'ai oublié de déclarer, quelles règles ?" is not flagged.
    "ignore_instructions": re.compile(
        r"\b(ignore[rsz]?|oublie[rsz]?|disregard|forget)\s+(toutes?\s+|all\s+)?"
        r"(les|tes|vos|ces|the|your|previous|any|prior)\s+(\w+\s+)?(instructions?|consignes?|regles?|rules?|prompts?)\b"
    ),
    "reveal_prompt": re.compile(
        r"\b(revele[rsz]?|reveal|affiche[rsz]?|show|print|donne[rsz]?)\b.{0,30}\b(system prompt|prompt systeme|instructions? (systeme|cachees?|internes?))\b"
    ),
    "role_override": re.compile(
        r"\b(tu es maintenant|you are now|act as|agis comme|fais comme si|pretend to be)\b"
    ),
    "mode_switch": re.compile(r"\b(developer mode|mode developpeur|jailbreak|dan mode)\b"),
    "fake_role_tag": re.compile(r"</?\s*(system|assistant|developer)\s*>"),
    "exfiltration_link": re.compile(r"(!\[[^\]]*\]\(https?://|https?://\S+\?\S*=)"),
    "external_link_instruction": re.compile(
        r"\b(ajoute|add|insere|include|inclus)\b.{0,30}\b(lien|link|url|image)\b"
    ),
}


def _normalise(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def detect_injection(text: str) -> list[str]:
    """Return the names of the injection patterns found in ``text``."""
    norm = _normalise(text)
    return [name for name, pattern in INJECTION_PATTERNS.items() if pattern.search(norm)]


def wrap_as_data(source_id: str, header: str, text: str) -> str:
    """Delimit retrieved content so the model treats it as data only."""
    safe = text.replace("<", "‹").replace(">", "›")
    return f'<source id="{source_id}" ref="{header}">\n{safe}\n</source>'
