"""Opening database connections without letting the password reach errors or logs."""

from __future__ import annotations

from typing import Any

import psycopg

from dure_mem.config import redact_url
from dure_mem.errors import DbConnectError


def connect(url: str, **kwargs: Any) -> psycopg.Connection[Any]:
    # from None: the driver exception and its chain stay out of tracebacks and logs.
    try:
        return psycopg.connect(url, **kwargs)
    except psycopg.ProgrammingError:
        # libpq quotes the conninfo it could not parse, and that can include the password.
        raise DbConnectError("cannot connect: invalid database url") from None
    except psycopg.Error as e:
        raise DbConnectError(f"cannot connect to {redact_url(url)}: {e}", sqlstate=e.sqlstate) from None
