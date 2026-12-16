"""The `dure` operator commands. They connect only through DURE_MIGRATOR_DB_URL and are not mounted on any
HTTP server: in 0.1 they are the only way to change principals and tokens."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from datetime import datetime

import psycopg

from dure_mem.config import MIGRATOR_URL_ENV, OperatorSettings
from dure_mem.domain.tokens import ROLES, TOKEN_KINDS, Role, ScopeError, TokenKind
from dure_mem.errors import DbConnectError
from dure_mem.infra.postgres import operator
from dure_mem.infra.postgres.connection import connect

EXIT_REFUSED = 1
EXIT_SETUP = 2  # also argparse's own status for a usage error
EXIT_DATABASE = 3
EXIT_BUSY = 4

_EXIT_STATUS = f"""exit status:
  0  done
  {EXIT_REFUSED}  request refused; nothing was written
  {EXIT_SETUP}  usage error, {MIGRATOR_URL_ENV} not set, a failed connection, or a role that is not the migration role
  {EXIT_DATABASE}  unexpected database error
  {EXIT_BUSY}  another session held a lock the command needs for too long; nothing was written, run it again
"""

Handler = Callable[[argparse.Namespace, operator.OrgOperator], None]


def _name(text: str) -> str:
    if not text.strip():
        raise argparse.ArgumentTypeError("must not be blank")
    return text


def _one_of[T: str](values: tuple[T, ...]) -> Callable[[str], T]:
    def convert(text: str) -> T:
        for value in values:
            if value == text:
                return value
        raise argparse.ArgumentTypeError(f"expected one of {', '.join(values)}, got {text!r}")

    return convert


_role: Callable[[str], Role] = _one_of(ROLES)
_kind: Callable[[str], TokenKind] = _one_of(TOKEN_KINDS)


def _member(text: str) -> operator.Member:
    match text.split(":"):
        case [principal_id, team_id, role] if principal_id.strip() and team_id.strip():
            return operator.Member(principal_id, team_id, _role(role))
        case _:
            raise argparse.ArgumentTypeError(f"expected ID:TEAM:ROLE, got {text!r}")


def _seed_org(args: argparse.Namespace, op: operator.OrgOperator) -> None:
    token = op.seed(operator.OrgSeed(args.admin, args.team, tuple(args.member)))
    if token is None:
        print(f"org {op.org_id} is already seeded with these principals; nothing changed and no token was issued.")
        print("Use `dure token issue` if a token is needed.")
        return
    print(f"seeded org {op.org_id}. First admin token (shown once, store it now):")
    print(token)


def _issue_token(args: argparse.Namespace, op: operator.OrgOperator) -> None:
    scopes = None if args.scope is None else frozenset(args.scope)
    token = op.issue_token(args.principal, args.kind, scopes)
    print("token (shown once, store it now):")
    print(token)


def _when(moment: datetime | None) -> str:
    return "-" if moment is None else moment.isoformat()


def _state(row: operator.TokenRow) -> str:
    if row.active:
        return "active"
    return "expired" if row.revoked_at is None else "revoked"


def _list_tokens(args: argparse.Namespace, op: operator.OrgOperator) -> None:
    for row in op.list_tokens(args.principal):
        print(
            f"{row.token_id}\t{row.principal_id}\t{row.kind}\t{','.join(sorted(row.scopes))}\t{_state(row)}"
            f"\texpires={_when(row.expires_at)}\tlast_used={_when(row.last_used_at)}\tcreated={_when(row.created_at)}"
        )


def _revoke_token(args: argparse.Namespace, op: operator.OrgOperator) -> None:
    op.revoke_token(args.token_id)
    print(f"revoked {args.token_id}")


def _set_role(args: argparse.Namespace, op: operator.OrgOperator) -> None:
    over_cap = op.set_role(args.principal, args.role)
    print(f"{args.principal} is now {args.role}")
    if not over_cap:
        return
    print(f"these active tokens carry scopes above the {args.role} cap; revoke them with `dure token revoke`:")
    for row in over_cap:
        print(f"{row.token_id}\t{','.join(sorted(row.scopes_over_cap(args.role)))}")


type Commands = argparse._SubParsersAction[argparse.ArgumentParser]  # pyright: ignore[reportPrivateUsage]


def _add_seed_org(commands: Commands, org: argparse.ArgumentParser) -> None:
    seed = commands.add_parser("seed-org", parents=[org], help="create an org, its first admin and the admin's token")
    seed.add_argument("--admin", required=True, type=_name, help="principal id of the first admin")
    seed.add_argument("--team", required=True, type=_name, help="team of the first admin")
    seed.add_argument("--member", type=_member, action="append", default=[], metavar="ID:TEAM:ROLE")
    seed.set_defaults(handler=_seed_org)


def _add_token(commands: Commands, org: argparse.ArgumentParser) -> None:
    token = commands.add_parser("token").add_subparsers(dest="action", required=True)
    issue = token.add_parser("issue", parents=[org], help="issue a token and print it once")
    issue.add_argument("--principal", required=True, type=_name)
    issue.add_argument("--kind", required=True, type=_kind, metavar="|".join(TOKEN_KINDS))
    issue.add_argument("--scope", action="append", help="repeat for each scope; default: the cap without write:org")
    issue.set_defaults(handler=_issue_token)
    listing = token.add_parser("list", parents=[org], help="list tokens without secrets")
    listing.add_argument("--principal", type=_name)
    listing.set_defaults(handler=_list_tokens)
    revoke = token.add_parser("revoke", parents=[org], help="set revoked_at on a token")
    revoke.add_argument("--token-id", required=True, type=_name)
    revoke.set_defaults(handler=_revoke_token)


def _add_principal(commands: Commands, org: argparse.ArgumentParser) -> None:
    principal = commands.add_parser("principal").add_subparsers(dest="action", required=True)
    set_role = principal.add_parser(
        "set-role", parents=[org], help="change a principal's role and list its tokens above the new cap"
    )
    set_role.add_argument("--principal", required=True, type=_name)
    set_role.add_argument("--role", required=True, type=_role, metavar="|".join(ROLES))
    set_role.set_defaults(handler=_set_role)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dure",
        description="dure operator commands",
        epilog=_EXIT_STATUS,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    org = argparse.ArgumentParser(add_help=False)
    org.add_argument("--org", required=True, type=_name)
    _add_seed_org(commands, org)
    _add_token(commands, org)
    _add_principal(commands, org)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    handler: Handler = args.handler
    try:
        settings = OperatorSettings.from_env()
    except ValueError as e:
        print(f"dure: {e}", file=sys.stderr)
        return EXIT_SETUP
    try:
        with connect(settings.migrator_url, autocommit=True) as conn:
            handler(args, operator.OrgOperator(conn, args.org))
    except (operator.OperatorError, ScopeError) as e:
        print(f"dure: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except DbConnectError as e:
        print(f"dure: {e}", file=sys.stderr)
        return EXIT_SETUP
    except operator.OrgBusyError as e:
        print(f"dure: {e}", file=sys.stderr)
        return EXIT_BUSY
    except (operator.NotMigrationRoleError, psycopg.errors.InsufficientPrivilege):
        print(f"dure: permission denied; {MIGRATOR_URL_ENV} must be the migration role", file=sys.stderr)
        return EXIT_SETUP
    except psycopg.Error as e:
        # Prints the SQLSTATE and the server's primary message, which usually names the failed constraint or
        # object, so the operator can act on it. That message is the server's own text and is not filtered here.
        # The driver's full text is left out, because its DETAIL and CONTEXT lines can quote row values, and so
        # is the exception chain.
        reason = e.diag.message_primary or type(e).__name__
        print(f"dure: unexpected database error ({e.sqlstate or 'no sqlstate'}): {reason}", file=sys.stderr)
        return EXIT_DATABASE
    return 0


if __name__ == "__main__":
    sys.exit(main())
