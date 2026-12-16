"""Opening database connections without letting the password reach errors or logs."""

from __future__ import annotations

from typing import Any

import psycopg

from dure_mem.config import DbUrl
from dure_mem.errors import DbConnectError


def connect(url: str, **kwargs: Any) -> psycopg.Connection[Any]:
    db_url = DbUrl(url)
    # libpq's own message names the fields it read, so for a string it may have split inside the password it
    # would repeat part of the password; such a string is refused before connecting.
    if not db_url.is_unambiguous:
        raise DbConnectError(f"cannot connect to {db_url.redacted()}")
    # from None: the driver exception and its chain stay out of tracebacks and logs.
    try:
        return psycopg.connect(url, **kwargs)
    except psycopg.ProgrammingError:
        # libpq quotes the conninfo it could not use, and that can include the password.
        raise DbConnectError("cannot connect: invalid database url") from None
    except psycopg.Error as e:
        raise DbConnectError(f"cannot connect to {db_url.redacted()}: {e}", sqlstate=e.sqlstate) from None
