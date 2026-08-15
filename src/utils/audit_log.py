"""
Role-based access control (simplified) + audit trail.

Non-functional requirement: "Role-based permissions and full audit logs
of every query and answer for regulator review." This module is a
lightweight, file-backed implementation — swap `AuditLogger` for a
database-backed one in production without changing callers.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

from config import settings

# Roles allowed to query the assistant, and what they can see.
ROLE_PERMISSIONS = {
    "compliance_officer": {"can_query": True, "can_view_audit_log": False},
    "compliance_manager": {"can_query": True, "can_view_audit_log": True},
    "auditor": {"can_query": True, "can_view_audit_log": True},
}


class PermissionError(Exception):
    pass


def check_permission(role: str, action: str) -> None:
    perms = ROLE_PERMISSIONS.get(role)
    if perms is None:
        raise PermissionError(f"Unknown role: {role}")
    if not perms.get(action, False):
        raise PermissionError(f"Role '{role}' is not permitted to '{action}'")


@dataclass
class AuditEntry:
    timestamp: float
    user_id: str
    role: str
    query: str
    answer: str
    cited_source_ids: List[str]
    groundedness_score: float
    latency_ms: float
    flagged_low_confidence: bool = False


class AuditLogger:
    def __init__(self, log_path: Optional[str] = None):
        self.log_path = Path(log_path or settings.audit_log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, entry: AuditEntry) -> None:
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(entry)) + "\n")

    def read_all(self) -> List[dict]:
        if not self.log_path.exists():
            return []
        with self.log_path.open("r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
