"""Engine errors."""

from __future__ import annotations


class DbConnectError(Exception):
    """A database connection failed. The message names the host and database but never the password.
    sqlstate is the server's error code when the driver reports one."""

    def __init__(self, message: str, *, sqlstate: str | None = None) -> None:
        super().__init__(message)
        self.sqlstate: str | None = sqlstate


class DbRoleError(Exception):
    """The runtime database role holds more power than the app may have, so startup stops."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("unsafe database role: " + "; ".join(problems))
        self.problems: list[str] = problems
