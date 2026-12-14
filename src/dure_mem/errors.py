"""Engine errors. Standard library only, so every layer may import this module."""

from __future__ import annotations

from typing import Literal

# What the pipeline does next depends on the reason, so it is a closed set.
LlmFailureReason = Literal["budget_exceeded", "llm_rate_limited", "llm_error", "invalid_response"]


class DbConnectError(Exception):
    """A database connection failed. The message names the host and database but never the password.
    sqlstate is the server's error code when the driver reports one."""

    def __init__(self, message: str, *, sqlstate: str | None = None) -> None:
        super().__init__(message)
        self.sqlstate: str | None = sqlstate


class DbRoleError(Exception):
    """The runtime database role holds more power than the app may have, so startup stops."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("unsafe database role: " + "; ".join(problems))
        self.problems: list[str] = problems


class LlmUnavailableError(Exception):
    """The LLM call gave no usable answer.

    This is not a tool error: the record is already stored, the pipeline puts it in judging_pending and
    memory_record answers queued_for_judging(<reason>).
    """

    def __init__(self, reason: LlmFailureReason, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason: LlmFailureReason = reason
