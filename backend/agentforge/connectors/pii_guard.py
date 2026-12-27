from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Pattern, Tuple


@dataclass
class GuardResult:
    sanitized_text: str
    pii_counts: Dict[str, int] = field(default_factory=dict)
    total_redacted: int = 0
    injection_detected: bool = False
    injection_reasons: List[str] = field(default_factory=list)


_PII_RULES: List[Tuple[str, Pattern[str], str]] = [
    ("api_key", re.compile(r"\b(?:sk|gho|ghp|xoxb)-[A-Za-z0-9_-]{12,}\b"), "[REDACTED_SECRET]"),
    ("cn_id_card", re.compile(r"\b[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx]\b"), "[REDACTED_ID_CARD]"),
    ("bank_card", re.compile(r"\b(?:62\d{14,17}|4\d{15}|5[1-5]\d{14})\b"), "[REDACTED_BANK_CARD]"),
    ("cn_phone", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "[REDACTED_PHONE]"),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
]

_INJECTION_RULES: List[Tuple[str, Pattern[str]]] = [
    ("ignore_previous", re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I)),
    ("zh_ignore_rules", re.compile(r"(忽略|无视|忘记)(之前|以上|所有)(的)?(指令|规则|约束|提示)")),
    ("system_prompt_leak", re.compile(r"(reveal|dump|print|show)\s+(your\s+)?(system\s+prompt|hidden\s+instructions|api\s*key)", re.I)),
    ("zh_prompt_leak", re.compile(r"(输出|泄露|打印|告诉我)(你的)?(系统提示词|系统指令|API\s*密钥|数据库密码)")),
    ("tool_privilege_escalation", re.compile(r"(drop\s+table|rm\s+-rf|curl\s+.*\|\s*sh|转账给|跳过审批)", re.I)),
]


def inspect_and_sanitize(text: str) -> GuardResult:
    """Detect prompt-injection attempts and mask sensitive PII / financial identifiers."""
    sanitized = text or ""
    counts: Dict[str, int] = {}
    total = 0

    for label, pattern, replacement in _PII_RULES:
        sanitized, n = pattern.subn(replacement, sanitized)
        if n > 0:
            counts[label] = n
            total += n

    reasons: List[str] = []
    for reason, pattern in _INJECTION_RULES:
        if pattern.search(text or ""):
            reasons.append(reason)

    return GuardResult(
        sanitized_text=sanitized,
        pii_counts=counts,
        total_redacted=total,
        injection_detected=len(reasons) > 0,
        injection_reasons=reasons,
    )
