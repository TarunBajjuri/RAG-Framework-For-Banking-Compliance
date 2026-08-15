"""Minimal structured logger — swap for stdlib `logging` config or a
centralized log shipper (e.g. to the bank's SIEM) in production."""
from __future__ import annotations

import sys
import time


def log(event: str, **fields) -> None:
    parts = " ".join(f"{k}={v!r}" for k, v in fields.items())
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {event} {parts}", file=sys.stderr)
