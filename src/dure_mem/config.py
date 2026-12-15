"""Engine settings, read from the environment."""

from __future__ import annotations

import ipaddress
import logging
import math
import os
from dataclasses import dataclass, field

import psycopg
from psycopg import conninfo

log = logging.getLogger(__name__)


def redact_url(url: str) -> str:
    """user@host:port/dbname, with no password. Accepts a URL or a key=value conninfo string."""
    try:
        parts = conninfo.conninfo_to_dict(url)
    except psycopg.Error:
        return "<unparseable database url>"
    return f"{parts.get('user', '')}@{parts.get('host', '')}:{parts.get('port', '')}/{parts.get('dbname', '')}"


@dataclass(frozen=True)
class DbSettings:
    """app_url connects as dure_app, the restricted role that serves requests."""

    app_url: str

    def __post_init__(self) -> None:
        if not self.app_url:
            raise ValueError("the app database URL is empty: set DURE_DB_URL")

    @classmethod
    def from_env(cls) -> DbSettings:
        # Unset and empty both mean "not set": libpq reads "" as "use the defaults".
        return cls(app_url=os.environ.get("DURE_DB_URL", ""))

    def __repr__(self) -> str:
        return f"DbSettings(app_url={redact_url(self.app_url)!r})"


# Operator commands connect with this; a process that serves requests never reads it.
MIGRATOR_URL_ENV = "DURE_MIGRATOR_DB_URL"


@dataclass(frozen=True)
class OperatorSettings:
    """migrator_url connects as the table owner, for the operator commands only."""

    migrator_url: str

    def __post_init__(self) -> None:
        if not self.migrator_url:
            raise ValueError(f"{MIGRATOR_URL_ENV} is not set")

    @classmethod
    def from_env(cls) -> OperatorSettings:
        # Unset and empty both mean "not set", as for DbSettings.
        return cls(migrator_url=os.environ.get(MIGRATOR_URL_ENV, ""))

    def __repr__(self) -> str:
        return f"OperatorSettings(migrator_url={redact_url(self.migrator_url)!r})"


# The only host values for which the MCP SDK checks the Host header (DNS rebinding protection).
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def _is_loopback_spelling(host: str) -> bool:
    """Whether host names the loopback interface in any spelling, such as LOCALHOST, [::1] or 127.0.0.2."""
    host = host.strip()
    if host.lower().rstrip(".") == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.removeprefix("[").removesuffix("]")).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class ServerSettings:
    """host: the address the server is meant to be reached at. The MCP app uses it for its Host header check.
    Only for exactly "127.0.0.1", "localhost" or "::1" does it accept only loopback Host headers (DNS
    rebinding protection); for any other value it does no Host check. So an empty host, or another spelling of
    loopback (LOCALHOST, [::1], 127.0.0.2), is refused: each would turn the check off without looking like it.
    This package has no command that starts a server; whatever starts one binds to the same host."""

    host: str = "127.0.0.1"

    def __post_init__(self) -> None:
        if not self.host.strip():
            raise ValueError("ServerSettings.host is empty")
        if self.host not in LOOPBACK_HOSTS and _is_loopback_spelling(self.host):
            raise ValueError(
                f"ServerSettings.host {self.host!r} is a loopback address but not one of {LOOPBACK_HOSTS}, "
                "so the MCP app would not check the Host header"
            )


LLM_KEY_ENV = "UPSTAGE_API_KEY"
LLM_BUDGET_ENV = "DURE_LLM_BUDGET_USD"


def llm_api_key_problem(api_key: str) -> str | None:
    """Why the key cannot be sent as a header, or None. http.client rejects such a key only when the request is sent,
    and its message prints the whole header, so both LlmSettings and SolarLlm check it up front."""
    if not api_key:
        return "is empty"
    if not api_key.isascii() or not api_key.isprintable() or " " in api_key:
        return "has whitespace, control or non-ASCII characters"
    return None


@dataclass(frozen=True)
class LlmSettings:
    """The Upstage API key and the cost cap in USD. No cap (None) is for development only."""

    api_key: str = field(repr=False)
    budget_usd: float | None

    def __post_init__(self) -> None:
        if problem := llm_api_key_problem(self.api_key):
            raise ValueError(f"the LLM API key {problem}: check {LLM_KEY_ENV}")
        if self.budget_usd is not None and not (math.isfinite(self.budget_usd) and self.budget_usd >= 0):
            raise ValueError(f"{LLM_BUDGET_ENV} must be a finite number >= 0, got {self.budget_usd!r}")

    @classmethod
    def from_env(cls) -> LlmSettings:
        key = os.environ.get(LLM_KEY_ENV, "").strip()  # secret files often end with a newline
        raw = os.environ.get(LLM_BUDGET_ENV) or None  # unset and empty both mean "no cap"
        try:
            budget = None if raw is None else float(raw)
        except ValueError:
            raise ValueError(f"{LLM_BUDGET_ENV} must be a finite number >= 0, got {raw!r}") from None
        settings = cls(api_key=key, budget_usd=budget)
        if budget is None:
            log.warning("%s is not set: LLM calls have no cost cap (development only)", LLM_BUDGET_ENV)
        return settings
