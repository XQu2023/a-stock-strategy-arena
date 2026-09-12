"""Fail-closed pipeline errors. Code is the STOP_<REASON> suffix."""
from __future__ import annotations


class PipelineStop(RuntimeError):
    def __init__(self, reason: str, message: str = "", **details: object) -> None:
        self.reason = str(reason)
        self.details = details
        text = message or self.reason
        super().__init__(text)

    @property
    def stop_code(self) -> str:
        reason = self.reason
        if reason.startswith("STOP_"):
            return reason
        return f"STOP_{reason}"
