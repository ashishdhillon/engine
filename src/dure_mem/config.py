"""Engine settings, read from the environment."""

from __future__ import annotations

import ipaddress
import logging
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import psycopg
from psycopg import conninfo

log = logging.getLogger(__name__)

# libpq reads a connection string as a URI only after one of these prefixes, matched case-sensitively.
_URI_PREFIXES = ("postgresql://", "postgres://")
# One port, or one per host; an empty entry means the default.
_PORT_LIST = re.compile(r"[0-9]*(?:,[0-9]*)*")
_UNPARSEABLE = "<unparseable database url>"
# The shape rule also refuses a raw @ or ? that libpq reads fine, such as ?application_name=a@b, so the advice
# covers the whole URL, not the user and password only.
_AMBIGUOUS = "<ambiguous database url: percent-encode @, / and ? anywhere in the url>"


@dataclass(frozen=True)
class DbUrl:
    """A database connection string, parsed once, that knows whether libpq reads it as written and how to show
    it without the password."""

    text: str = field(repr=False)
    # libpq's parse of text, or None when libpq cannot parse it.
    _fields: Mapping[str, str] | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_fields", self._parse(self.text))

    @property
    def is_unambiguous(self) -> bool:
        """Whether libpq parses the text and cannot have read part of the password as another field."""
        return self._fields is not None and not self._may_split(self._fields)

    def redacted(self) -> str:
        """user@host:port/dbname without the password, or a placeholder when the fields cannot be trusted."""
        if self._fields is None:
            return _UNPARSEABLE
        if self._may_split(self._fields):
            return _AMBIGUOUS
        get = self._fields.get
        return f"{get('user', '')}@{get('host', '')}:{get('port', '')}/{get('dbname', '')}"

    def __repr__(self) -> str:
        return f"DbUrl({self.redacted()!r})"

    @staticmethod
    def _parse(text: str) -> Mapping[str, str] | None:
        try:
            parsed = conninfo.conninfo_to_dict(text)
        # A percent-escape that is not UTF-8, such as %FF, fails while the driver decodes it, outside psycopg.Error.
        except (psycopg.Error, UnicodeError):
            return None
        return MappingProxyType({key: str(value) for key, value in parsed.items()})

    def _may_split(self, fields: Mapping[str, str]) -> bool:
        """The shape rule for a URI. libpq takes the user info up to the first @ unless a / comes first, and applies
        query parameters after the URI parts, so a later parameter can overwrite a field that held part of the
        password; the parsed fields cannot show that, the raw text can. A URI passes only with at most one @, no /
        or ? before it, and a port of digits. A URI with no @ whose password is all digits still passes, because it
        reads as a valid host:port (postgresql://app:12345/dure).

        A key=value string is not checked. A value ends at a space unless quoted, but libpq keeps the last of a
        repeated keyword, so text after the password can still become another field: in "user=app password=abc
        user=SECRETPART" the user is SECRETPART. That reads the same as a valid string, so it cannot be detected
        here and such a string is shown as libpq parses it."""
        if not self.text.startswith(_URI_PREFIXES):
            return False
        after_prefix = self.text.split("://", 1)[1]
        user_info, at, _ = after_prefix.partition("@")
        return (
            after_prefix.count("@") > 1
            or (at != "" and any(sep in user_info for sep in "/?"))
            or _PORT_LIST.fullmatch(fields.get("port", "")) is None
        )


def _check_setting(url: DbUrl, env: str) -> None:
    """A database URL setting must be set and read by libpq as written, so it fails at startup, not at connect."""
    if url.text == "":
        raise ValueError(f"{env} is not set")
    if not url.is_unambiguous:
        raise ValueError(f"{env} is not a usable database url: {url.redacted()}")


APP_URL_ENV = "DURE_DB_URL"


@dataclass(frozen=True)
class DbSettings:
    """app connects as dure_app, the restricted role that serves requests."""

    app: DbUrl

    def __post_init__(self) -> None:
        _check_setting(self.app, APP_URL_ENV)

    @classmethod
    def from_env(cls) -> DbSettings:
        # Unset and empty both mean "not set": libpq reads "" as "use the defaults".
        return cls(app=DbUrl(os.environ.get(APP_URL_ENV, "")))


# Operator commands connect with this; a process that serves requests never reads it.
MIGRATOR_URL_ENV = "DURE_MIGRATOR_DB_URL"


@dataclass(frozen=True)
class OperatorSettings:
    """migrator connects as the table owner, for the operator commands only."""

    migrator: DbUrl

    def __post_init__(self) -> None:
        _check_setting(self.migrator, MIGRATOR_URL_ENV)

    @classmethod
    def from_env(cls) -> OperatorSettings:
        # Unset and empty both mean "not set", as for DbSettings.
        return cls(migrator=DbUrl(os.environ.get(MIGRATOR_URL_ENV, "")))

    @property
    def migrator_url(self) -> str:
        """The connection string itself, password included, for connect()."""
        return self.migrator.text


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
