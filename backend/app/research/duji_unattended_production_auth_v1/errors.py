"""Fail-closed unattended Production auth errors."""
from __future__ import annotations


class AuthBlocked(RuntimeError):
    def __init__(self, reason: str, message: str = "", **details: object) -> None:
        self.reason = str(reason)
        self.details = details
        super().__init__(message or self.reason)

    @property
    def stop_code(self) -> str:
        reason = self.reason
        if reason.startswith("STOP_"):
            return reason
        return f"STOP_{reason}"
