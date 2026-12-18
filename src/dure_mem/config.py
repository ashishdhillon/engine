"""Engine settings, read from the environment."""

from __future__ import annotations

import ipaddress
import math
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import override

import psycopg
from psycopg import conninfo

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

    @override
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


# Postgres takes its timeouts in whole milliseconds up to INT_MAX, and 0 means no limit, so a value below 1 ms
# would silently turn the limit off.
SERVER_TIMEOUT_MIN_S = 0.001
SERVER_TIMEOUT_MAX_S = 2_147_483.647


@dataclass(frozen=True)
class PoolSettings:
    """The per-process connection pool. A deployment may lower the sizes to stay under the server's connection
    limit. The three server timeouts are the same for every request, so they are session settings on each
    pooled connection:
    - lock_timeout_s bounds every row and advisory lock wait.
    - statement_timeout_s bounds one statement, its lock waits included, so it must be above lock_timeout_s
      for a lock wait to end as a lock timeout.
    - idle_in_transaction_timeout_s ends the session of a transaction that stays open with no statement
      running, so a stalled write cannot hold the release lock longer than that.

    transaction_timeout_s bounds a whole transaction that keeps running short statements. The store enforces
    it, not the server, because Postgres has transaction_timeout only from 17: no statement starts after it.
    """

    min_size: int = 1
    max_size: int = 10
    checkout_timeout_s: float = 5.0
    lock_timeout_s: float = 5.0
    statement_timeout_s: float = 30.0
    idle_in_transaction_timeout_s: float = 30.0
    transaction_timeout_s: float = 60.0

    def __post_init__(self) -> None:
        problems: list[str] = []
        if self.max_size < 1:
            problems.append("max_size must be at least 1")
        if not 0 <= self.min_size <= self.max_size:
            problems.append("min_size must be between 0 and max_size")
        problems += [
            f"{name} must be a finite number above 0"
            for name, value in (
                ("checkout_timeout_s", self.checkout_timeout_s),
                ("transaction_timeout_s", self.transaction_timeout_s),
            )
            if not (math.isfinite(value) and value > 0)
        ]
        server_timeouts = (
            ("lock_timeout_s", self.lock_timeout_s),
            ("statement_timeout_s", self.statement_timeout_s),
            ("idle_in_transaction_timeout_s", self.idle_in_transaction_timeout_s),
        )
        # NaN fails both comparisons, so it is reported here too.
        problems += [
            f"{name} must be between {SERVER_TIMEOUT_MIN_S} and {SERVER_TIMEOUT_MAX_S} seconds"
            for name, value in server_timeouts
            if not SERVER_TIMEOUT_MIN_S <= value <= SERVER_TIMEOUT_MAX_S
        ]
        if self.statement_timeout_s <= self.lock_timeout_s:
            problems.append("statement_timeout_s must be above lock_timeout_s, so a lock wait ends as a lock timeout")
        if problems:
            raise ValueError("invalid pool settings: " + "; ".join(problems))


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


PORT_ENV = "DURE_PORT"
ALLOWED_HOSTS_ENV = "DURE_ALLOWED_HOSTS"
ALLOWED_ORIGINS_ENV = "DURE_ALLOWED_ORIGINS"
MAX_REQUEST_BODY_ENV = "DURE_MAX_REQUEST_BODY_BYTES"
REQUEST_TIME_LIMIT_ENV = "DURE_REQUEST_TIME_LIMIT_S"

_MAX_PORT = 65535

# A lowercase name, IPv4 address or bracketed IPv6 address. nginx lowercases $host, and the SDK compares exactly,
# so an upper-case entry could never match.
_HOST = r"(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*|\[[0-9a-f:.]+\])"
_ALLOWED_HOST = re.compile(_HOST)
_HOST_WITH_PORT = re.compile(_HOST + r":[0-9]+")
# An Origin header has no path and no trailing slash, and keeps a port other than 443. Only https: a team
# deployment is reached through TLS.
_ALLOWED_ORIGIN = re.compile("https://" + _HOST + r"(?::[0-9]+)?")
# The SDK matches an entry ending in ":*" only when the header has a port after the colon, and does not check that
# it is a number. A Host from nginx never has a port, and a browser leaves :443 out of Origin, so such an entry
# would refuse the normal request.
_ANY_PORT = ":*"


def _allowed_host_problem(host: str) -> str | None:
    if host.endswith(_ANY_PORT):
        return "uses ':*', which matches only a Host header with a port, and the proxy forwards none"
    if _HOST_WITH_PORT.fullmatch(host) is not None:
        return "has a port, but the proxy forwards nginx's $host, which never has one"
    if _ALLOWED_HOST.fullmatch(host) is None:
        return "is not a lowercase host name or address"
    return None


def _allowed_origin_problem(origin: str) -> str | None:
    if origin.endswith(_ANY_PORT):
        return "uses ':*', which matches only an Origin header with a port, and a browser leaves :443 out"
    if _ALLOWED_ORIGIN.fullmatch(origin) is None:
        return "is not https://host or https://host:port"
    return None


@dataclass(frozen=True)
class ServerSettings:
    """The HTTP server's settings.

    host: the address the server is meant to be reached at. The MCP app uses it for its Host header check.
    Only for exactly "127.0.0.1", "localhost" or "::1" does it accept only loopback Host headers (DNS
    rebinding protection); for any other value it does no Host check. So an empty host, or another spelling of
    loopback (LOCALHOST, [::1], 127.0.0.2), is refused: each would turn the check off without looking like it.
    dure-serve binds to it. from_env does not read it: a team deployment keeps the loopback bind and is reached
    through a TLS reverse proxy. port is the TCP port dure-serve listens on.

    allowed_hosts and allowed_origins: the Host and Origin header values the proxy forwards, such as
    "mem.example.com" and "https://mem.example.com". When set, the MCP route accepts only these, in place of the
    loopback ones, and answers any other Host with 421 and any other Origin with 403. A request without an Origin
    header, as MCP clients outside a browser send it, is not checked for one. A host takes no port, because nginx
    forwards $host, which has none; an origin may name one, because a browser keeps a port other than 443 in
    Origin. Neither takes ":*", which the SDK matches only when the header has a port.

    max_request_body_bytes bounds the body of an MCP request (413 above it). request_time_limit_s bounds how long
    a caller waits for a response to start (504 after it); it does not stop every kind of work the request started,
    see adapters/mcp/time_limit.py.
    """

    host: str = "127.0.0.1"
    port: int = 8000
    allowed_hosts: tuple[str, ...] = ()
    allowed_origins: tuple[str, ...] = ()
    max_request_body_bytes: int = 4 * 1024 * 1024  # the MCP SDK's own default
    request_time_limit_s: float = 120.0

    def __post_init__(self) -> None:
        if not self.host.strip():
            raise ValueError("ServerSettings.host is empty")
        if self.host not in LOOPBACK_HOSTS and _is_loopback_spelling(self.host):
            raise ValueError(
                f"ServerSettings.host {self.host!r} is a loopback address but not one of {LOOPBACK_HOSTS}, "
                "so the MCP app would not check the Host header"
            )
        problems: list[str] = []
        if not 1 <= self.port <= _MAX_PORT:
            problems.append(f"{PORT_ENV} must be between 1 and {_MAX_PORT}, got {self.port}")
        problems += [
            f"{ALLOWED_HOSTS_ENV} entry {host!r} {problem}"
            for host in self.allowed_hosts
            if (problem := _allowed_host_problem(host)) is not None
        ]
        problems += [
            f"{ALLOWED_ORIGINS_ENV} entry {origin!r} {problem}"
            for origin in self.allowed_origins
            if (problem := _allowed_origin_problem(origin)) is not None
        ]
        if self.allowed_origins and not self.allowed_hosts:
            # Origins alone would turn the Host check on with no allowed host, and every request would get 421.
            problems.append(f"{ALLOWED_ORIGINS_ENV} is set but {ALLOWED_HOSTS_ENV} is not")
        if self.max_request_body_bytes < 1:
            problems.append(f"{MAX_REQUEST_BODY_ENV} must be at least 1, got {self.max_request_body_bytes}")
        if not (math.isfinite(self.request_time_limit_s) and self.request_time_limit_s > 0):
            problems.append(f"{REQUEST_TIME_LIMIT_ENV} must be a finite number above 0, got {self.request_time_limit_s!r}")
        if problems:
            raise ValueError("invalid server settings: " + "; ".join(problems))

    @classmethod
    def from_env(cls) -> ServerSettings:
        """Unset and empty both mean "not set" and keep the default."""
        defaults = cls()
        return cls(
            port=_env_number(PORT_ENV, int, defaults.port),
            allowed_hosts=_env_list(ALLOWED_HOSTS_ENV),
            allowed_origins=_env_list(ALLOWED_ORIGINS_ENV),
            max_request_body_bytes=_env_number(MAX_REQUEST_BODY_ENV, int, defaults.max_request_body_bytes),
            request_time_limit_s=_env_number(REQUEST_TIME_LIMIT_ENV, float, defaults.request_time_limit_s),
        )


def _env_list(name: str) -> tuple[str, ...]:
    """A comma-separated list. An empty entry stays in, so validation reports it rather than dropping a typo."""
    raw = os.environ.get(name) or None
    return () if raw is None else tuple(item.strip() for item in raw.split(","))


def _env_number[N: (int, float)](name: str, parse: Callable[[str], N], default: N) -> N:
    raw = os.environ.get(name) or None
    if raw is None:
        return default
    try:
        return parse(raw)
    except ValueError:
        raise ValueError(f"{name} cannot be read as {parse.__name__}: {raw!r}") from None


LLM_KEY_ENV = "UPSTAGE_API_KEY"
LLM_BUDGET_ENV = "DURE_LLM_BUDGET_USD"


def llm_api_key_problem(api_key: str) -> str | None:
    """Why the key cannot be sent as a header, or None. http.client rejects such a key only when the request is sent,
    and its message prints the whole header, so LlmSettings checks it up front."""
    if not api_key:
        return "is empty"
    if not api_key.isascii() or not api_key.isprintable() or " " in api_key:
        return "has whitespace, control or non-ASCII characters"
    return None


@dataclass(frozen=True)
class LlmSettings:
    """The Upstage API key, the cost cap in USD (None, no cap, is for development only), the endpoint and the
    concurrency limits. Only the key and the cap are read from the environment; the rest keep their defaults unless
    built in code. The concurrency limits are per process: the provider's rate limit is per API key, so
    max_concurrent_per_key caps all orgs together, and max_concurrent_per_org keeps one org from taking it all."""

    api_key: str = field(repr=False)
    budget_usd: float | None
    model: str = "solar-mini-4-5"
    base_url: str = "https://api.upstage.ai/v1"
    max_tokens: int = 2048
    timeout: float = 60.0  # seconds per request
    max_concurrent_per_org: int = 4
    max_concurrent_per_key: int = 8

    def __post_init__(self) -> None:
        if problem := llm_api_key_problem(self.api_key):
            raise ValueError(f"the LLM API key {problem}: check {LLM_KEY_ENV}")
        if self.budget_usd is not None and not (math.isfinite(self.budget_usd) and self.budget_usd >= 0):
            raise ValueError(f"{LLM_BUDGET_ENV} must be a finite number >= 0, got {self.budget_usd!r}")
        for name, limit in (
            ("max_concurrent_per_org", self.max_concurrent_per_org),
            ("max_concurrent_per_key", self.max_concurrent_per_key),
        ):
            if limit < 1:  # a limit of 0 would make every call wait forever for a slot
                raise ValueError(f"{name} must be at least 1, got {limit}")

    @classmethod
    def from_env(cls) -> LlmSettings:
        key = os.environ.get(LLM_KEY_ENV, "").strip()  # secret files often end with a newline
        raw = os.environ.get(LLM_BUDGET_ENV) or None  # unset and empty both mean "no cap"
        try:
            budget = None if raw is None else float(raw)
        except ValueError:
            raise ValueError(f"{LLM_BUDGET_ENV} must be a finite number >= 0, got {raw!r}") from None
        return cls(api_key=key, budget_usd=budget)
