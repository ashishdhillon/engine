"""Engine errors. Standard library only, so every layer may import this module."""

from __future__ import annotations

from collections.abc import Sequence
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

    def __init__(self, problems: Sequence[str]) -> None:
        # A copy, so the caller changing its list later does not change this error.
        self.problems: tuple[str, ...] = tuple(problems)
        super().__init__("unsafe database role: " + "; ".join(self.problems))


class LlmUnavailableError(Exception):
    """The LLM call gave no usable answer.

    This is not a tool error: the record is already stored, the pipeline puts it in judging_pending and
    memory_record answers queued_for_judging(<reason>).
    """

    def __init__(self, reason: LlmFailureReason, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason: LlmFailureReason = reason


# The codes a tool call can fail with. app/ services decide several of them (a stale change set, a
# self-approval), so they live here rather than in the MCP adapter.
ErrorCode = Literal[
    "INVALID_ARGUMENT",
    "INSUFFICIENT_SCOPE",
    "PERMISSION_DENIED",
    "NOT_FOUND_OR_HIDDEN",
    "CHANGE_SET_NOT_PENDING",
    "SELF_APPROVAL_FORBIDDEN",
    "JUDGE_INCONSISTENT",
    "DIFF_HASH_MISMATCH",
    "STALE_CHANGE_SET",
    "QUOTE_NOT_RESTORED",
    "CONFIRMATION_MISMATCH",
    "POLICY_SCOPE_INVALID",
    "POLICY_THRESHOLD_REQUIRED",
    "SUPPRESSED_CONTENT",
    "RATE_LIMIT_EXCEEDED",
    "DELETE_RESIDUAL_FOUND",
    "DELETE_FAILED",
    "LOCK_TIMEOUT",
]

# A caller may try again for these. STALE_CHANGE_SET is retried against details.new_change_set_id, which makes it
# a different call; for the others the same call may be sent again. Every other code needs the caller to change
# the call.
RETRYABLE: frozenset[ErrorCode] = frozenset(
    {"STALE_CHANGE_SET", "RATE_LIMIT_EXCEEDED", "DELETE_RESIDUAL_FOUND", "DELETE_FAILED", "LOCK_TIMEOUT"}
)


class DureError(Exception):
    """A failure the caller is told about, with a code from ErrorCode. The MCP adapter turns it into the tool
    error envelope; authentication failures never get here, they are a plain HTTP 401."""

    def __init__(
        self,
        error_code: ErrorCode,
        message: str,
        *,
        field: str | None = None,
        new_change_set_id: int | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(f"{error_code}: {message}")
        self.error_code: ErrorCode = error_code
        self.message: str = message
        self.field: str | None = field
        self.new_change_set_id: int | None = new_change_set_id
        self.retry_after_s: float | None = retry_after_s

    def envelope(self) -> dict[str, object]:
        return {
            "error_code": self.error_code,
            "message": self.message,
            "retryable": self.error_code in RETRYABLE,
            "details": {
                "new_change_set_id": self.new_change_set_id,
                "retry_after_s": self.retry_after_s,
                "field": self.field,
            },
        }
