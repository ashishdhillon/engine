"""The one connection type that code taking or returning a database connection is written against."""

from __future__ import annotations

from typing import TYPE_CHECKING

# Imported for the type only, so this module loads no driver and tests/sql_check.py does not count it as
# running SQL. A type statement is evaluated lazily, so the name is not needed at runtime.
if TYPE_CHECKING:
    import psycopg

# Rows from the default row factory are tuples. Their values are typed object rather than Any, so code that
# reads a value narrows it, or reads the row by name through dict_row or class_row.
type Connection = psycopg.Connection[tuple[object, ...]]
