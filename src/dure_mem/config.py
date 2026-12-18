"""Engine settings, read from the environment."""

from __future__ import annotations

import ipaddress
import math
import os
import re
import urllib.parse
from collections.abc import Mapping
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


def check_endpoint(owner: str, base_url: str, timeout: float) -> None:
    """Refuses an endpoint the API key must not be sent to, or a timeout that is not a finite number of seconds above
    0. The key goes out as a Bearer header, so the URL must be https; plain http is allowed only to a loopback host,
    for a test server on the same machine."""
    if base_url != base_url.strip() or not base_url.isprintable():
        # urllib would strip or keep these and fail only when the request is sent; refuse them where they are read.
        raise ValueError(f"{owner}.base_url has surrounding spaces or control characters, got {base_url!r}")
    parts = urllib.parse.urlsplit(base_url)
    try:
        _ = parts.port  # a port that is not a number raises here, not at the first call
    except ValueError:
        raise ValueError(f"{owner}.base_url has a port that is not a number, got {base_url!r}") from None
    allowed_scheme = parts.scheme == "https" or (parts.scheme == "http" and _is_loopback_spelling(parts.hostname or ""))
    if not parts.hostname or not allowed_scheme:
        raise ValueError(f"{owner}.base_url must be an https URL (http only to a loopback host), got {base_url!r}")
    if not _is_seconds(timeout):
        raise ValueError(f"{owner}.timeout must be a finite number of seconds above 0, got {timeout!r}")


def _is_seconds(value: object) -> bool:
    """Whether value is a finite number above 0. Takes object: a caller outside the type checker may pass anything.
    A bool is refused, and an int too large for a float is not finite."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        return math.isfinite(value) and value > 0
    except OverflowError:
        return False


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
        if not self.model:
            raise ValueError("LlmSettings.model is empty")
        check_endpoint("LlmSettings", self.base_url, self.timeout)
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


# The provider takes at most this many inputs in one embeddings request.
EMBED_MAX_BATCH = 100
# The provider takes at most this many tokens, summed over the inputs, in one embeddings request.
EMBED_MAX_REQUEST_TOKENS = 204_800
# The two embedding models. They are not settings: the stored vectors belong to the passage model, so moving to
# another model needs a migration.
EMBED_PASSAGE_MODEL = "solar-embedding-2-passage"
EMBED_QUERY_MODEL = "solar-embedding-2-query"


@dataclass(frozen=True)
class EmbedSettings:
    """The Upstage API key, the endpoint, the inputs per request and the request timeout.

    Only the key is read from the environment, the same one as LlmSettings. The embedder has no cost cap or
    concurrency limits of its own: its caller passes it a BudgetGuard and CallSlots, which should be the LLM's.
    """

    api_key: str = field(repr=False)
    base_url: str = "https://api.upstage.ai/v1"
    batch_size: int = EMBED_MAX_BATCH
    timeout: float = 30.0  # seconds per request

    def __post_init__(self) -> None:
        if problem := llm_api_key_problem(self.api_key):
            raise ValueError(f"the embedding API key {problem}: check {LLM_KEY_ENV}")
        if not 1 <= self.batch_size <= EMBED_MAX_BATCH:
            raise ValueError(f"batch_size must be within 1..{EMBED_MAX_BATCH}, got {self.batch_size}")
        check_endpoint("EmbedSettings", self.base_url, self.timeout)

    @classmethod
    def from_env(cls) -> EmbedSettings:
        return cls(api_key=os.environ.get(LLM_KEY_ENV, "").strip())  # secret files often end with a newline
