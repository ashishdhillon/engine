"""Opening database connections without letting the password reach errors or logs."""

from __future__ import annotations

import psycopg

from dure_mem.config import DbUrl
from dure_mem.errors import DbConnectError
from dure_mem.infra.postgres.connection_type import Connection


def connect(url: str, *, autocommit: bool = False) -> Connection:
    db_url = DbUrl(url)
    # libpq's own message names the fields it read, so for a string it may have split inside the password it
    # would repeat part of the password; such a string is refused before connecting.
    if not db_url.is_unambiguous:
        raise DbConnectError(f"cannot connect to {db_url.redacted()}")
    # from None: the driver exception and its chain stay out of tracebacks and logs.
    try:
        return psycopg.connect(url, autocommit=autocommit)
    except psycopg.ProgrammingError:
        # libpq quotes the conninfo it could not use, and that can include the password.
        raise DbConnectError("cannot connect: invalid database url") from None
    except psycopg.Error as e:
        raise DbConnectError(f"cannot connect to {db_url.redacted()}: {e}", sqlstate=e.sqlstate) from None
