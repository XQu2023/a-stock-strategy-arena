"""Strength evidence contract errors. Ops only."""


class StrengthEvidenceError(RuntimeError):
    def __init__(self, reason: str, message: str = "") -> None:
        super().__init__(message or reason)
        self.reason = reason
