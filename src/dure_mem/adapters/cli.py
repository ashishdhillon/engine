"""The `dure` operator commands. They connect only through DURE_MIGRATOR_DB_URL and are not mounted on any
HTTP server: in 0.1 they are the only way to change principals and tokens."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import cast

import psycopg

from dure_mem.config import MIGRATOR_URL_ENV, OperatorSettings
from dure_mem.domain.tokens import ROLES, TOKEN_KINDS, Role, ScopeError, TokenKind
from dure_mem.errors import DbConnectError
from dure_mem.infra.postgres import operator
from dure_mem.infra.postgres.connection import connect


def _member(text: str) -> operator.Member:
    principal_id, _, rest = text.partition(":")
    team_id, _, role = rest.partition(":")
    if not (principal_id and team_id and role in ROLES):
        raise argparse.ArgumentTypeError(f"expected ID:TEAM:ROLE with ROLE in {', '.join(ROLES)}, got {text!r}")
    return operator.Member(principal_id, team_id, cast(Role, role))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dure", description="dure operator commands")
    commands = parser.add_subparsers(dest="command", required=True)

    seed = commands.add_parser("seed-org", help="create an org, its first admin and the admin's first token")
    seed.add_argument("--org", required=True)
    seed.add_argument("--admin", required=True, help="principal id of the first admin")
    seed.add_argument("--team", required=True, help="team of the first admin")
    seed.add_argument("--member", type=_member, action="append", default=[], metavar="ID:TEAM:ROLE")

    token = commands.add_parser("token").add_subparsers(dest="action", required=True)
    issue = token.add_parser("issue", help="issue a token and print it once")
    issue.add_argument("--org", required=True)
    issue.add_argument("--principal", required=True)
    issue.add_argument("--kind", required=True, choices=TOKEN_KINDS)
    issue.add_argument("--scope", action="append", help="repeat for each scope; default: the cap without write:org")
    listing = token.add_parser("list", help="list tokens without secrets")
    listing.add_argument("--org", required=True)
    listing.add_argument("--principal")
    revoke = token.add_parser("revoke", help="set revoked_at on a token")
    revoke.add_argument("--org", required=True)
    revoke.add_argument("--token-id", required=True)

    principal = commands.add_parser("principal").add_subparsers(dest="action", required=True)
    set_role = principal.add_parser("set-role", help="change a principal's role")
    set_role.add_argument("--org", required=True)
    set_role.add_argument("--principal", required=True)
    set_role.add_argument("--role", required=True, choices=ROLES)
    return parser


def _run(args: argparse.Namespace, conn: psycopg.Connection[tuple[object, ...]]) -> None:
    if args.command == "seed-org":
        admin = operator.Member(args.admin, args.team, "admin")
        token = operator.seed_org(conn, args.org, admin, args.member)
        if token is None:
            print(f"org {args.org} is already seeded with these values; nothing changed")
        else:
            print(f"seeded org {args.org}. First admin token (shown once, store it now):")
            print(token)
    elif args.command == "token" and args.action == "issue":
        scopes = None if args.scope is None else frozenset(args.scope)
        token = operator.issue_token(conn, args.org, args.principal, cast(TokenKind, args.kind), scopes)
        print("token (shown once, store it now):")
        print(token)
    elif args.command == "token" and args.action == "list":
        for row in operator.list_tokens(conn, args.org, args.principal):
            state = "revoked" if row.revoked_at else "active"
            print(
                f"{row.token_id}\t{row.principal_id}\t{row.kind}\t{','.join(row.scopes)}\t{state}"
                f"\texpires={row.expires_at}\tlast_used={row.last_used_at}\tcreated={row.created_at:%Y-%m-%d}"
            )
    elif args.command == "token" and args.action == "revoke":
        operator.revoke_token(conn, args.org, args.token_id)
        print(f"revoked {args.token_id}")
    elif args.command == "principal" and args.action == "set-role":
        operator.set_role(conn, args.org, args.principal, cast(Role, args.role))
        print(f"{args.principal} is now {args.role}")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        settings = OperatorSettings.from_env()
    except ValueError as e:
        print(f"dure: {e}", file=sys.stderr)
        return 2
    try:
        with connect(settings.migrator_url, autocommit=True) as conn:
            _run(args, conn)
    except (operator.OperatorError, ScopeError) as e:
        print(f"dure: {e}", file=sys.stderr)
        return 1
    except DbConnectError as e:
        print(f"dure: {e}", file=sys.stderr)
        return 2
    except psycopg.errors.InsufficientPrivilege:
        print(f"dure: permission denied; {MIGRATOR_URL_ENV} must be the migration role", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
