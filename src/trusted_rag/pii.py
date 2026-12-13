"""Detection and masking of personal data (GDPR data minimisation).

Masking runs on the question *before* it is logged, traced, embedded or sent to a
model, and again on the answer. Every match of every pattern is replaced, and
checksummed identifiers (IBAN, card numbers, French NIR) are validated to keep
false positives low.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


def _iban_ok(raw: str) -> bool:
    s = re.sub(r"\s", "", raw).upper()
    if not 15 <= len(s) <= 34:
        return False
    rearranged = s[4:] + s[:4]
    digits = "".join(str(int(c, 36)) for c in rearranged)
    return int(digits) % 97 == 1


def _luhn_ok(raw: str) -> bool:
    digits = [int(c) for c in re.sub(r"\D", "", raw)]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _nir_ok(raw: str) -> bool:
    s = re.sub(r"\s", "", raw).upper()
    body, key = s[:13], s[13:]
    body = body.replace("2A", "19").replace("2B", "18")
    if not body.isdigit():
        return False
    if not key:
        return True
    return 97 - (int(body) % 97) == int(key)


@dataclass(frozen=True)
class _Rule:
    label: str
    pattern: re.Pattern[str]
    validator: object = None  # callable(str) -> bool, optional


# Order matters: long structured identifiers first, so a phone rule cannot eat
# part of an IBAN or a card number.
RULES: tuple[_Rule, ...] = (
    _Rule("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    _Rule("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){2,7}(?:\s?[A-Z0-9]{1,4})?\b"), _iban_ok),
    _Rule("NIR", re.compile(r"\b[12]\s?\d{2}\s?(?:0[1-9]|1[0-2])\s?(?:\d{2}|2A|2B)\s?\d{3}\s?\d{3}(?:\s?\d{2})?\b"), _nir_ok),
    _Rule("CARD", re.compile(r"\b(?:\d[ -]?){12,18}\d\b"), _luhn_ok),
    _Rule("PHONE", re.compile(r"(?<!\d)(?:\+33\s?|0)[1-9](?:[\s.-]?\d{2}){4}(?!\d)")),
    _Rule("PLATE", re.compile(r"\b[A-Z]{2}-\d{3}-[A-Z]{2}\b")),
)


@dataclass(frozen=True)
class MaskResult:
    text: str
    findings: dict[str, int]

    @property
    def found(self) -> bool:
        return bool(self.findings)


def mask_pii(text: str) -> MaskResult:
    findings: dict[str, int] = {}
    for rule in RULES:
        def _sub(m: re.Match[str], rule: _Rule = rule) -> str:
            if rule.validator is not None and not rule.validator(m.group(0)):
                return m.group(0)
            findings[rule.label] = findings.get(rule.label, 0) + 1
            return f"[{rule.label}]"

        text = rule.pattern.sub(_sub, text)
    return MaskResult(text=text, findings=findings)
