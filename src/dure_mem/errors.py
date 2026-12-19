"""Engine errors. Standard library only, so every layer may import this module."""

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


class StoreError(Exception):
    """A storage-layer failure. retryable tells the caller whether running the same request again may
    succeed. sqlstate is the server's error code when there is one. The message is the engine's own; the
    driver exception may remain as __cause__ for the server log, so never show the cause to a caller."""

    retryable: bool = False

    def __init__(self, message: str, *, sqlstate: str | None = None) -> None:
        super().__init__(message)
        self.sqlstate: str | None = sqlstate


class StoreAccessError(StoreError):
    """The store refused to open a transaction: no valid caller, an admin_review that is not a bool or is for a
    caller who is not an admin, or an internal capability for another org. The entry checks should have
    stopped the request first, so this is a server bug, not a caller error."""


class StoreUnavailableError(StoreError):
    """No connection could be had, or it was lost. A connection lost inside a write transaction is not
    retryable. Only a loss during COMMIT leaves it unknown whether the write committed, but the store does not
    tell that loss from an earlier one, so it treats every loss in a write transaction alike."""

    def __init__(self, message: str, *, retryable: bool, sqlstate: str | None = None) -> None:
        super().__init__(message, sqlstate=sqlstate)
        self.retryable: bool = retryable


class ConnectionLostError(StoreUnavailableError):
    """The connection was lost: the server ended the session or went away. Told apart from a pool that has no free
    connection, because only a lost read is run again; waiting for the pool again would only double the wait."""


class LockTimeoutError(StoreError):
    """A row or advisory lock wait passed lock_timeout. The transaction cannot commit and is rolled back when
    its block ends, so running the request again is safe, in a write transaction too."""

    retryable: bool = True


class CommitRefusedError(StoreError):
    """A failure inside the transaction was caught and the block still ended normally. The transaction was
    rolled back instead of committing a partial write; the first caught failure is the cause."""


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
    "STORE_UNAVAILABLE",
]

# A caller may try again for these. STALE_CHANGE_SET is retried against details.new_change_set_id, which makes it
# a different call; for the others the same call may be sent again. Every other code needs the caller to change
# the call.
RETRYABLE: frozenset[ErrorCode] = frozenset(
    {
        "STALE_CHANGE_SET",
        "RATE_LIMIT_EXCEEDED",
        "DELETE_RESIDUAL_FOUND",
        "DELETE_FAILED",
        "LOCK_TIMEOUT",
        "STORE_UNAVAILABLE",
    }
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
