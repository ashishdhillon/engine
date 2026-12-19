"""The dure operator commands against a migrated database."""

import ast
import time
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import cast

import psycopg
import pytest
from psycopg import conninfo

from dure_mem.adapters import cli
from dure_mem.adapters.cli import main
from dure_mem.config import MIGRATOR_URL_ENV
from dure_mem.domain.models import CallerPrincipal, InternalCapability, ScopeRef
from dure_mem.domain.principals import (
    OperatorError,
    OrgSeed,
    PrincipalRecord,
    UnknownOrgError,
)
from dure_mem.domain.tokens import IssuedToken, Role
from dure_mem.infra.postgres import operator_registry
from dure_mem.infra.postgres.connection_type import Connection
from tests.db import DbUnderTest

# The first admin token's scopes: every scope except memory:write:org.
DEFAULT_ADMIN_SCOPES = {
    "memory:read",
    "memory:write:personal",
    "memory:write:team",
    "memory:decide",
    "memory:retract",
    "memory:delete",
    "memory:policy",
    "memory:admin",
}
TABLES = ("principals", "api_tokens", "releases", "release_pointers", "scope_policies")
NOTHING: dict[str, list[tuple[object, ...]]] = {table: [] for table in TABLES}

SEED = ("seed-org", "--org", "acme", "--admin", "ada", "--team", "core", "--member", "bob:core:member")
SEED_TWO_ADMINS = ("seed-org", "--org", "acme", "--admin", "ada", "--team", "core", "--member", "bob:core:admin")


@pytest.fixture
def db(fresh_db: DbUnderTest, monkeypatch: pytest.MonkeyPatch) -> DbUnderTest:
    monkeypatch.setenv(MIGRATOR_URL_ENV, fresh_db.migrator_url)
    return fresh_db


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


def printed_token(out: str) -> str:
    return out.strip().splitlines()[-1]


# psycopg types query text as LiteralString. These helpers take any str, so they hand the driver bytes.
def query(db: DbUnderTest, sql: str, *params: object) -> list[tuple[object, ...]]:
    with psycopg.connect(db.migrator_url) as conn:
        return conn.execute(sql.encode(), params).fetchall()


def execute(db: DbUnderTest, sql: str, *params: object) -> None:
    with psycopg.connect(db.migrator_url) as conn:
        conn.execute(sql.encode(), params)


def snapshot(db: DbUnderTest) -> dict[str, list[tuple[object, ...]]]:
    """Every row the operator commands write, sorted, so "nothing changed" compares contents, not counts."""
    return {table: query(db, f"SELECT * FROM {table} ORDER BY 1, 2") for table in TABLES}


def issue(capsys: pytest.CaptureFixture[str], principal: str, *scopes: str) -> str:
    argv = ["token", "issue", "--org", "acme", "--principal", principal, "--kind", "human"]
    for scope in scopes:
        argv += ["--scope", scope]
    code, out, err = run(capsys, *argv)
    assert code == 0, err
    return printed_token(out)


def issued_scopes(db: DbUnderTest, token: str) -> set[str]:
    [(scopes,)] = query(db, "SELECT scopes FROM api_tokens WHERE token_hash = %s", IssuedToken.digest_of(token))
    assert isinstance(scopes, list)
    return set(cast(list[str], scopes))


def token_id_of(db: DbUnderTest, token: str) -> str:
    [(token_id,)] = query(db, "SELECT token_id FROM api_tokens WHERE token_hash = %s", IssuedToken.digest_of(token))
    assert isinstance(token_id, str)
    return token_id


@contextmanager
def autocommit(db: DbUnderTest) -> Generator[Connection]:
    with psycopg.connect(db.migrator_url, autocommit=True) as conn:
        yield conn


@contextmanager
def org_lock_held(db: DbUnderTest, org_id: str) -> Generator[Connection]:
    """Hold the operator's per-org lock from another session until the block ends, then commit what that
    session wrote."""
    with psycopg.connect(db.migrator_url) as conn:
        conn.execute("SELECT pg_advisory_xact_lock(hashtextextended('dure-operator:' || %s, 0))", (org_id,))
        yield conn


@pytest.fixture
def short_lock_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(operator_registry, "LOCK_WAIT", timedelta(milliseconds=100))


@contextmanager
def bounded_autocommit(db: DbUnderTest) -> Generator[Connection]:
    """An autocommit connection whose statements are cancelled after five seconds, so a command that waits
    for the org lock without its own limit fails the test instead of hanging it."""
    with psycopg.connect(db.migrator_url, autocommit=True, options="-c statement_timeout=5s") as conn:
        yield conn


def wait_until_a_session_waits_for_an_advisory_lock(db: DbUnderTest) -> None:
    for _ in range(200):
        [(waiting,)] = query(
            db,
            "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted"
            " AND database = (SELECT oid FROM pg_database WHERE datname = current_database())",
        )
        if waiting:
            return
        time.sleep(0.05)
    pytest.fail("no session waited for the org lock")


BOB = PrincipalRecord("bob", "core", "member")

# Every operator command, called the way a library caller would, against an org seeded with SEED.
COMMANDS: dict[str, Callable[[operator_registry.OrgOperator], object]] = {
    "seed-org": lambda op: op.seed(OrgSeed("ada", "core", (BOB,))),
    "token-issue": lambda op: op.issue_token("bob", "human", None),
    "token-list": lambda op: op.list_tokens(),
    "token-revoke": lambda op: op.revoke_token("tok_any"),
    "set-role": lambda op: op.set_role("bob", "reviewer"),
    "principal-add": lambda op: op.add_principal(PrincipalRecord("carol", "core", "member")),
}


# --- seed-org ---------------------------------------------------------------------------------------------


def test_seed_org_creates_the_org_and_prints_the_admin_token_once(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, *SEED)
    assert code == 0
    token = printed_token(out)
    assert token.startswith("dure_")

    assert query(db, "SELECT principal_id, team_id, role FROM principals ORDER BY principal_id") == [
        ("ada", "core", "admin"),
        ("bob", "core", "member"),
    ]
    release = query(db, "SELECT release_id, release_seq, release_action, parent_release_id FROM releases")
    assert [r[1:] for r in release] == [(0, "init", None)]
    assert query(db, "SELECT current_release_id FROM release_pointers WHERE org_id = 'acme'") == [(release[0][0],)]
    assert query(db, "SELECT scope_type, owner_id FROM scope_policies WHERE org_id = 'acme'") == [("org", "*")]
    [(kind, principal)] = query(
        db, "SELECT kind, principal_id FROM api_tokens WHERE token_hash = %s", IssuedToken.digest_of(token)
    )
    assert (kind, principal) == ("human", "ada")


def test_seed_org_gives_the_first_admin_the_eight_default_scopes(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    _, out, _ = run(capsys, *SEED)
    assert issued_scopes(db, printed_token(out)) == DEFAULT_ADMIN_SCOPES


def test_seed_org_records_seed_as_the_decider_of_the_init_release(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    assert query(db, "SELECT decided_by FROM releases WHERE org_id = 'acme'") == [("seed",)]


def test_seed_org_records_seed_as_the_author_of_the_org_policy(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    assert query(db, "SELECT updated_by FROM scope_policies WHERE org_id = 'acme'") == [("seed",)]


@pytest.mark.parametrize(
    ("first", "rerun"),
    [
        (SEED, SEED),
        (SEED, ("seed-org", "--org", "acme", "--member", "bob:core:member", "--team", "core", "--admin", "ada")),
        (
            SEED_TWO_ADMINS,
            ("seed-org", "--org", "acme", "--admin", "bob", "--team", "core", "--member", "ada:core:admin"),
        ),
    ],
    ids=["same-argv", "reordered", "admin-swapped"],
)
def test_seed_org_rerun_with_the_same_principals_issues_no_token(
    db: DbUnderTest, capsys: pytest.CaptureFixture[str], first: tuple[str, ...], rerun: tuple[str, ...]
) -> None:
    run(capsys, *first)
    before = snapshot(db)
    code, out, _ = run(capsys, *rerun)
    assert code == 0
    assert "already seeded" in out
    assert "no token was issued" in out
    assert "dure_" not in out
    assert snapshot(db) == before


@pytest.mark.parametrize(
    ("first", "rerun"),
    [
        (SEED, ("seed-org", "--org", "acme", "--admin", "ada", "--team", "other", "--member", "bob:core:member")),
        (SEED, ("seed-org", "--org", "acme", "--admin", "ada", "--team", "core", "--member", "bob:core:reviewer")),
        (SEED, (*SEED, "--member", "carol:core:member")),
        (SEED, ("seed-org", "--org", "acme", "--admin", "ada", "--team", "core")),
        (SEED, ("seed-org", "--org", "acme", "--admin", "bob", "--team", "core", "--member", "ada:core:member")),
    ],
    ids=["admin-team-changed", "member-role-changed", "member-added", "member-removed", "admin-and-member-swapped"],
)
def test_seed_org_rerun_with_different_values_fails_and_changes_nothing(
    db: DbUnderTest, capsys: pytest.CaptureFixture[str], first: tuple[str, ...], rerun: tuple[str, ...]
) -> None:
    run(capsys, *first)
    before = snapshot(db)
    code, out, err = run(capsys, *rerun)
    assert code == 1
    assert "is not exactly this seed" in err
    assert "dure_" not in out
    assert snapshot(db) == before


@pytest.mark.parametrize(
    "member", ["ada:core:member", "bob:core:member"], ids=["admin-as-member", "member-twice"]
)
def test_seed_org_refuses_a_principal_listed_twice(db: DbUnderTest, capsys: pytest.CaptureFixture[str], member: str) -> None:
    code, out, err = run(capsys, *SEED, "--member", member)
    assert code == 1
    assert "listed twice" in err
    assert out == ""
    assert snapshot(db) == NOTHING


@pytest.mark.parametrize(
    "principals",
    [[("ada", "core", "admin"), ("bob", "core", "member")], [("eve", "core", "admin")]],
    ids=["same-table", "other-table"],
)
def test_seed_org_refuses_an_org_with_principals_but_no_init_release(
    db: DbUnderTest, capsys: pytest.CaptureFixture[str], principals: list[tuple[str, str, str]]
) -> None:
    for principal_id, team_id, role in principals:
        execute(
            db,
            "INSERT INTO principals (org_id, principal_id, team_id, role) VALUES ('acme', %s, %s, %s)",
            principal_id,
            team_id,
            role,
        )
    before = snapshot(db)
    code, out, err = run(capsys, *SEED)
    assert code == 1
    assert "is not exactly this seed" in err
    assert out == ""
    assert snapshot(db) == before


# --- OrgSeed, no database ---------------------------------------------------------------------------------


def test_org_seed_makes_the_first_principal_an_admin() -> None:
    assert OrgSeed("ada", "core", (BOB,)).principals == (
        PrincipalRecord("ada", "core", "admin"),
        PrincipalRecord("bob", "core", "member"),
    )


@pytest.mark.parametrize(
    "members",
    [(PrincipalRecord("ada", "ops", "member"),), (BOB, PrincipalRecord("bob", "ops", "reviewer"))],
    ids=["admin-as-member", "member-twice"],
)
def test_org_seed_rejects_a_principal_listed_twice(members: tuple[PrincipalRecord, ...]) -> None:
    with pytest.raises(OperatorError, match="listed twice"):
        OrgSeed("ada", "core", members)


@pytest.mark.parametrize(
    ("current", "same"),
    [
        ({("ada", "core", "admin"), ("bob", "core", "member")}, True),
        ({("ada", "core", "admin")}, False),
        ({("ada", "core", "admin"), ("bob", "core", "member"), ("eve", "core", "member")}, False),
        ({("ada", "core", "admin"), ("bob", "core", "reviewer")}, False),
        ({("ada", "ops", "admin"), ("bob", "core", "member")}, False),
        (set[tuple[str, str, Role]](), False),
    ],
    ids=["same", "member-missing", "extra-member", "role-differs", "team-differs", "empty"],
)
def test_org_seed_matches_only_the_same_principals(current: set[tuple[str, str, Role]], same: bool) -> None:
    principals = frozenset(PrincipalRecord(*row) for row in current)
    assert OrgSeed("ada", "core", (BOB,)).matches(principals) is same


@pytest.mark.parametrize(
    ("principal_id", "team_id", "role", "problem"),
    [
        ("   ", "core", "member", "blank"),
        ("dave", "", "member", "blank"),
        (" dave", "core", "member", "surrounding spaces"),
        ("dave", "core ", "member", "surrounding spaces"),
        ("da\x00ve", "core", "member", "printable"),
        ("da\tve", "core", "member", "printable"),
        ("dave", "co\nre", "member", "printable"),
        ("*", "core", "member", "reserved"),
        ("seed", "core", "member", "reserved"),
        ("engine", "core", "member", "reserved"),
        ("Seed", "core", "member", "reserved"),
        ("ENGINE", "core", "member", "reserved"),
        ("dave", "*", "member", "reserved"),
        ("da:ve", "core", "member", "':'"),
        ("dave", "co:re", "member", "':'"),
        ("cafe\u0301", "core", "member", "NFC"),
        ("dave", "\u1103\u116e\u1105\u1166", "member", "NFC"),
        ("\u212b", "core", "member", "NFC"),
        ("dave", "core", "superadmin", "role"),
    ],
    ids=[
        "blank-id", "empty-team", "id-spaces", "team-spaces", "nul", "tab", "newline",
        "id-wildcard", "id-seed", "id-engine", "id-seed-capitalised", "id-engine-upper", "team-wildcard",
        "id-colon", "team-colon", "id-decomposed", "team-decomposed-hangul", "id-angstrom-sign", "role",
    ],
)
def test_principal_record_refuses_unusable_values(principal_id: str, team_id: str, role: str, problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        PrincipalRecord(principal_id, team_id, role)  # pyright: ignore[reportArgumentType]  # a bad role is the point


def test_principal_record_allows_a_reserved_word_inside_a_name() -> None:
    assert PrincipalRecord("seeder", "engine-team", "member").principal_id == "seeder"


# x with an acute accent has no single code point, so the mark stays in NFC. The compatibility jamo is NFC too:
# only the compatibility forms (NFKC, NFKD) replace it.
@pytest.mark.parametrize(
    "name",
    ["caf\u00e9", "\ub450\ub808", "x\u0301", "\u3131\ud300"],
    ids=["latin", "hangul", "mark-without-a-composed-form", "compatibility-jamo"],
)
def test_principal_record_allows_nfc_text_outside_ascii(name: str) -> None:
    principal = PrincipalRecord(name, name, "member")

    assert principal.principal_id == name
    assert principal.team_id == name


@pytest.mark.parametrize(("admin_id", "admin_team"), [("seed", "core"), ("ada", "*"), (" ada", "core")])
def test_org_seed_refuses_an_unusable_first_admin(admin_id: str, admin_team: str) -> None:
    with pytest.raises(ValueError):
        OrgSeed(admin_id, admin_team)


def test_org_seed_principals_are_read_only() -> None:
    principals = OrgSeed("ada", "core").principals
    with pytest.raises(TypeError):
        principals[0] = PrincipalRecord("eve", "core", "admin")  # pyright: ignore[reportIndexIssue]  # the write is the point


def test_seed_org_failing_midway_writes_nothing(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    # The org policy row already exists, so the seed fails on its fourth insert, after the principals and the
    # release are written.
    execute(
        db, "INSERT INTO scope_policies (org_id, scope_type, owner_id, updated_by) VALUES ('acme', 'org', '*', 'x')"
    )
    before = snapshot(db)
    code, out, _ = run(capsys, *SEED)
    assert code == 3
    assert "dure_" not in out
    assert snapshot(db) == before


# --- token issue / list / revoke --------------------------------------------------------------------------


def test_agent_token_never_gets_decision_scopes(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    code, out, _ = run(capsys, "token", "issue", "--org", "acme", "--principal", "ada", "--kind", "agent")
    assert code == 0
    assert issued_scopes(db, printed_token(out)) == {"memory:read", "memory:write:personal", "memory:write:team"}


@pytest.mark.parametrize("scope", ["memory:decide", "memory:retract", "memory:delete", "memory:policy", "memory:admin"])
def test_agent_token_request_for_a_decision_scope_fails(db: DbUnderTest, capsys: pytest.CaptureFixture[str], scope: str) -> None:
    run(capsys, *SEED)
    before = snapshot(db)
    code, _, err = run(
        capsys, "token", "issue", "--org", "acme", "--principal", "ada", "--kind", "agent", "--scope", scope
    )
    assert code == 1
    assert "over the agent/admin cap" in err
    assert snapshot(db) == before


def test_write_org_only_when_asked_for_explicitly(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    default = issue(capsys, "ada")
    explicit = issue(capsys, "ada", "memory:write:org", "memory:read")
    assert "memory:write:org" not in issued_scopes(db, default)
    assert issued_scopes(db, explicit) == {"memory:write:org", "memory:read"}


def test_unknown_scopes_are_a_usage_error_before_any_connection(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # No database URL at all: the scopes must be refused before the command looks for one.
    monkeypatch.delenv(MIGRATOR_URL_ENV, raising=False)
    argv = ["token", "issue", "--org", "acme", "--principal", "ada", "--kind", "human"]
    with pytest.raises(SystemExit) as exited:
        main([*argv, "--scope", "memory:raed", "--scope", "memory:read", "--scope", "memory:all"])
    _, err = capsys.readouterr()
    assert exited.value.code == 2
    assert err.endswith("error: unknown scopes: 'memory:all', 'memory:raed'\n")


@pytest.mark.parametrize(
    ("argv", "suggestion"),
    [
        (["tokn"], "invalid choice: 'tokn', maybe you meant 'token'?"),
        (["token", "isue"], "invalid choice: 'isue', maybe you meant 'issue'?"),
        (["principal", "ad"], "invalid choice: 'ad', maybe you meant 'add'?"),
    ],
    ids=["command", "token-action", "principal-action"],
)
def test_a_misspelled_subcommand_is_a_usage_error_that_suggests_the_closest_one(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, argv: list[str], suggestion: str
) -> None:
    monkeypatch.delenv(MIGRATOR_URL_ENV, raising=False)
    with pytest.raises(SystemExit) as exited:
        main(argv)
    _, err = capsys.readouterr()
    assert exited.value.code == 2
    assert suggestion in err


def insert_token(db: DbUnderTest, token_id: str, scopes: list[str]) -> None:
    execute(
        db,
        "INSERT INTO api_tokens (token_id, token_hash, org_id, principal_id, kind, scopes, created_by)"
        " VALUES (%s, %s, 'acme', 'ada', 'human', %s, current_user)",
        token_id,
        IssuedToken.digest_of(token_id),
        scopes,
    )


def test_token_list_prints_scopes_sorted_whatever_the_stored_order(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    insert_token(db, "tok_unsorted", ["memory:write:team", "memory:read", "memory:decide"])
    code, out, _ = run(capsys, "token", "list", "--org", "acme")
    assert code == 0
    [line] = [line for line in out.splitlines() if line.startswith("tok_unsorted\t")]
    assert line.split("\t")[3] == "memory:decide,memory:read,memory:write:team"


def test_token_list_refuses_a_stored_unknown_scope_and_names_the_token(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    insert_token(db, "tok_unknown", ["memory:read", "memory:everything"])
    code, out, err = run(capsys, "token", "list", "--org", "acme")
    assert code == 1
    assert err == "dure: token tok_unknown has unknown scopes: 'memory:everything'\n"
    assert out == ""


def test_a_token_with_a_stored_unknown_scope_can_be_revoked_by_its_id(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    insert_token(db, "tok_unknown", ["memory:everything"])
    code, _, err = run(capsys, "token", "revoke", "--org", "acme", "--token-id", "tok_unknown")
    assert code == 0, err
    assert query(db, "SELECT revoked_at IS NOT NULL FROM api_tokens WHERE token_id = 'tok_unknown'") == [(True,)]


def test_seed_org_rerun_refuses_a_stored_principal_that_breaks_the_id_rules(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    execute(db, "INSERT INTO principals (org_id, principal_id, team_id, role) VALUES ('acme', 'seed', 'core', 'member')")
    before = snapshot(db)
    code, out, err = run(capsys, *SEED)
    assert code == 1
    assert err == "dure: stored principal 'seed' is not usable: principal id 'seed' is reserved\n"
    assert out == ""
    assert snapshot(db) == before


def test_issue_rejects_unregistered_principals(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    before = snapshot(db)
    code, _, err = run(capsys, "token", "issue", "--org", "acme", "--principal", "ghost", "--kind", "human")
    assert code == 1
    assert "not registered" in err
    assert snapshot(db) == before


def test_member_token_gets_the_member_cap(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    token = issue(capsys, "bob")
    assert issued_scopes(db, token) == {"memory:read", "memory:write:personal", "memory:write:team"}
    before = snapshot(db)
    code, _, err = run(
        capsys, "token", "issue", "--org", "acme", "--principal", "bob", "--kind", "human", "--scope", "memory:decide"
    )
    assert code == 1
    assert "over the human/member cap" in err
    assert snapshot(db) == before


def test_tokens_record_the_database_role_that_issued_them(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    issue(capsys, "bob")
    [(role,)] = query(db, "SELECT current_user")
    assert query(db, "SELECT DISTINCT created_by FROM api_tokens") == [(role,)]


def test_token_list_shows_no_secret(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    _, out, _ = run(capsys, *SEED)
    token = printed_token(out)
    code, listing, _ = run(capsys, "token", "list", "--org", "acme")
    assert code == 0
    assert token_id_of(db, token) in listing
    assert token not in listing
    assert IssuedToken.digest_of(token).hex() not in listing


def test_token_list_shows_each_state(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    active = token_id_of(db, issue(capsys, "bob"))
    expired = token_id_of(db, issue(capsys, "bob"))
    revoked = token_id_of(db, issue(capsys, "bob"))
    execute(db, "UPDATE api_tokens SET expires_at = now() - interval '1 day' WHERE token_id = %s", expired)
    run(capsys, "token", "revoke", "--org", "acme", "--token-id", revoked)
    _, out, _ = run(capsys, "token", "list", "--org", "acme", "--principal", "bob")
    states = {line.split("\t")[0]: line.split("\t")[4] for line in out.splitlines()}
    assert states == {active: "active", expired: "expired", revoked: "revoked"}


def test_token_list_prints_dates_as_iso_or_a_dash(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    _, out, _ = run(capsys, "token", "list", "--org", "acme")
    [line] = out.splitlines()
    expires, last_used, created = line.split("\t")[5:]
    assert expires == "expires=-"
    assert last_used == "last_used=-"
    assert datetime.fromisoformat(created.removeprefix("created=")).tzinfo is not None


def test_token_list_for_an_unknown_org_is_refused(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    code, out, err = run(capsys, "token", "list", "--org", "ghost")
    assert code == 1
    assert "org ghost does not exist" in err
    assert out == ""


def test_token_revoke_sets_revoked_at(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    _, out, _ = run(capsys, *SEED)
    token_id = token_id_of(db, printed_token(out))
    code, out, _ = run(capsys, "token", "revoke", "--org", "acme", "--token-id", token_id)
    assert code == 0
    assert out == f"revoked {token_id}\n"
    assert query(db, "SELECT revoked_at IS NOT NULL FROM api_tokens WHERE token_id = %s", token_id) == [(True,)]


def test_token_revoke_refuses_a_token_already_revoked(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    _, out, _ = run(capsys, *SEED)
    token_id = token_id_of(db, printed_token(out))
    run(capsys, "token", "revoke", "--org", "acme", "--token-id", token_id)
    before = snapshot(db)
    code, _, err = run(capsys, "token", "revoke", "--org", "acme", "--token-id", token_id)
    assert code == 1
    assert "no active token" in err
    assert snapshot(db) == before


def test_token_list_filters_by_principal(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    issue(capsys, "bob")
    code, out, _ = run(capsys, "token", "list", "--org", "acme", "--principal", "bob")
    assert code == 0
    assert [line.split("\t")[1] for line in out.splitlines()] == ["bob"]


def test_list_tokens_reads_scopes_as_a_frozenset(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    with autocommit(db) as conn:
        [token] = operator_registry.OrgOperator(conn, "acme").list_tokens()
    assert token.record.scopes == frozenset(DEFAULT_ADMIN_SCOPES)


def test_token_revoke_does_not_reach_another_org(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    _, out, _ = run(capsys, *SEED)
    token_id = token_id_of(db, printed_token(out))
    run(capsys, "seed-org", "--org", "globex", "--admin", "gil", "--team", "ops")
    code, _, err = run(capsys, "token", "revoke", "--org", "globex", "--token-id", token_id)
    assert code == 1
    assert "no active token" in err
    assert query(db, "SELECT revoked_at IS NULL FROM api_tokens WHERE token_id = %s", token_id) == [(True,)]


# --- principal set-role -----------------------------------------------------------------------------------


def test_principal_set_role(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    code, out, _ = run(capsys, "principal", "set-role", "--org", "acme", "--principal", "bob", "--role", "reviewer")
    assert code == 0
    assert out == "bob is now reviewer\n"
    assert query(db, "SELECT role FROM principals WHERE principal_id = 'bob'") == [("reviewer",)]


def test_set_role_rejects_unregistered_principals(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    code, _, err = run(capsys, "principal", "set-role", "--org", "acme", "--principal", "ghost", "--role", "admin")
    assert code == 1
    assert "not registered" in err


# Commands that name an existing principal, each with the first line it prints on success.
NAMING_COMMANDS = {
    "set-role": (("principal", "set-role", "--role", "reviewer"), "{id} is now reviewer"),
    "token-issue": (("token", "issue", "--kind", "human"), "token (shown once, store it now):"),
    "token-list": (("token", "list"), ""),
}


@pytest.mark.parametrize("command", list(NAMING_COMMANDS))
@pytest.mark.parametrize(
    "principal_id",
    ["engine", "Seed", "a:b", "cafe\u0301"],
    ids=["reserved", "reserved-capitalised", "colon", "decomposed"],
)
def test_commands_that_name_a_principal_reach_a_stored_id_the_rules_now_refuse(
    db: DbUnderTest, capsys: pytest.CaptureFixture[str], principal_id: str, command: str
) -> None:
    # Written outside the commands, as a principal stored before the id rules would be.
    run(capsys, *SEED)
    execute(db, "INSERT INTO principals (org_id, principal_id, team_id, role) VALUES ('acme', %s, 'core', 'member')", principal_id)
    words, first_line = NAMING_COMMANDS[command]
    code, out, err = run(capsys, *words, "--org", "acme", "--principal", principal_id)
    assert code == 0, err
    assert out.splitlines()[:1] == ([first_line.format(id=principal_id)] if first_line else [])


def test_set_role_refuses_to_demote_the_last_admin(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    code, _, err = run(capsys, "principal", "set-role", "--org", "acme", "--principal", "ada", "--role", "reviewer")
    assert code == 1
    assert "last admin" in err
    assert query(db, "SELECT role FROM principals WHERE principal_id = 'ada'") == [("admin",)]


def test_set_role_keeps_the_last_admin_an_admin(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    code, out, _ = run(capsys, "principal", "set-role", "--org", "acme", "--principal", "ada", "--role", "admin")
    assert code == 0
    assert out == "ada is now admin\n"


def test_set_role_demotes_an_admin_while_another_admin_remains(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED_TWO_ADMINS)
    code, _, _ = run(capsys, "principal", "set-role", "--org", "acme", "--principal", "ada", "--role", "member")
    assert code == 0
    assert query(db, "SELECT role FROM principals WHERE principal_id = 'ada'") == [("member",)]


# libpq startup options per case: the server default, or none and the connection's own setting instead.
REPEATABLE_READ = {
    "server-default": "-c default_transaction_isolation=repeatable\\ read",
    "connection-setting": "",
}


@pytest.mark.parametrize("how", list(REPEATABLE_READ))
def test_last_admin_guard_sees_a_demotion_committed_while_it_waited(db: DbUnderTest, capsys: pytest.CaptureFixture[str], how: str) -> None:
    # Under REPEATABLE READ the demotion's snapshot would be taken by the lock statement, before it waits, and
    # would still show the other admin after that admin was demoted.
    run(capsys, *SEED_TWO_ADMINS)
    with psycopg.connect(db.migrator_url, autocommit=True, options=REPEATABLE_READ[how]) as conn:
        if how == "connection-setting":
            conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
        op = operator_registry.OrgOperator(conn, "acme")
        with ThreadPoolExecutor(max_workers=1) as pool:
            with org_lock_held(db, "acme") as other:
                demotion = pool.submit(op.set_role, "ada", "member")
                wait_until_a_session_waits_for_an_advisory_lock(db)
                other.execute("UPDATE principals SET role = 'member' WHERE org_id = 'acme' AND principal_id = 'bob'")
            with pytest.raises(OperatorError, match="last admin"):
                demotion.result(timeout=10)
    assert query(db, "SELECT principal_id FROM principals WHERE org_id = 'acme' AND role = 'admin'") == [("ada",)]


def test_set_role_lists_the_active_tokens_over_the_new_cap(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    run(capsys, "principal", "set-role", "--org", "acme", "--principal", "bob", "--role", "reviewer")
    over = token_id_of(db, issue(capsys, "bob"))
    within = token_id_of(db, issue(capsys, "bob", "memory:read"))
    revoked = token_id_of(db, issue(capsys, "bob"))
    expired = token_id_of(db, issue(capsys, "bob"))
    expiring = token_id_of(db, issue(capsys, "bob"))
    run(capsys, "token", "revoke", "--org", "acme", "--token-id", revoked)
    execute(db, "UPDATE api_tokens SET expires_at = now() - interval '1 day' WHERE token_id = %s", expired)
    execute(db, "UPDATE api_tokens SET expires_at = now() + interval '1 day' WHERE token_id = %s", expiring)

    code, out, _ = run(capsys, "principal", "set-role", "--org", "acme", "--principal", "bob", "--role", "member")
    assert code == 0
    listed = [line.split("\t") for line in out.splitlines() if line.startswith("tok_")]
    assert listed == [[over, "memory:decide,memory:retract"], [expiring, "memory:decide,memory:retract"]]
    assert within not in out


# --- principal add ----------------------------------------------------------------------------------------

ADD_CAROL = ("principal", "add", "--org", "acme", "--principal", "carol", "--team", "web", "--role", "reviewer")


def test_principal_add_registers_a_principal_without_a_token(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    tokens = query(db, "SELECT * FROM api_tokens ORDER BY token_id")
    code, out, _ = run(capsys, *ADD_CAROL)
    assert code == 0
    assert out == (
        "added carol to org acme on team web as reviewer; no token was issued.\n"
        "Use `dure token issue` to give carol a token.\n"
    )
    assert query(db, "SELECT principal_id, team_id, role FROM principals ORDER BY principal_id") == [
        ("ada", "core", "admin"),
        ("bob", "core", "member"),
        ("carol", "web", "reviewer"),
    ]
    assert query(db, "SELECT * FROM api_tokens ORDER BY token_id") == tokens


def test_added_principal_gets_tokens_within_its_role_cap(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    run(capsys, *ADD_CAROL)
    token = issue(capsys, "carol")
    assert issued_scopes(db, token) == {
        "memory:read",
        "memory:write:personal",
        "memory:write:team",
        "memory:decide",
        "memory:retract",
    }


def test_principal_add_refuses_an_unknown_org(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = run(capsys, *ADD_CAROL)
    assert code == 1
    assert err == "dure: org acme does not exist\n"
    assert out == ""
    assert snapshot(db) == NOTHING


def test_principal_add_refuses_a_registered_principal(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    before = snapshot(db)
    code, out, err = run(
        capsys, "principal", "add", "--org", "acme", "--principal", "bob", "--team", "web", "--role", "admin"
    )
    assert code == 1
    assert err == "dure: already registered in org acme: bob\n"
    assert out == ""
    assert snapshot(db) == before


def test_principal_add_refuses_the_decomposed_spelling_of_a_registered_id(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    # Stored both ways, the two spellings would be two principals that print the same.
    composed, decomposed = "caf\u00e9", "cafe\u0301"
    add = ("principal", "add", "--org", "acme", "--team", "core", "--role", "member", "--principal")
    run(capsys, *SEED)
    added, _, _ = run(capsys, *add, composed)
    with pytest.raises(SystemExit) as exited:
        _ = main([*add, decomposed])
    err = capsys.readouterr().err

    assert added == 0
    assert exited.value.code == 2
    assert "argument --principal: principal id must be in Unicode normalization form NFC, got 'cafe\\u0301'" in err
    assert query(db, "SELECT principal_id FROM principals WHERE principal_id IN (%s, %s)", composed, decomposed) == [(composed,)]


def test_principal_add_counts_an_org_without_its_init_release_as_unknown(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    # The principal is already in the table, so only the org check, run first, can give this answer.
    execute(db, "INSERT INTO principals (org_id, principal_id, team_id, role) VALUES ('acme', 'bob', 'core', 'admin')")
    before = snapshot(db)
    code, _, err = run(
        capsys, "principal", "add", "--org", "acme", "--principal", "bob", "--team", "core", "--role", "member"
    )
    assert code == 1
    assert err == "dure: org acme does not exist\n"
    assert snapshot(db) == before


def test_principal_add_can_add_an_admin_who_lets_the_first_admin_step_down(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    code, _, _ = run(
        capsys, "principal", "add", "--org", "acme", "--principal", "carol", "--team", "core", "--role", "admin"
    )
    assert code == 0
    code, _, _ = run(capsys, "principal", "set-role", "--org", "acme", "--principal", "ada", "--role", "member")
    assert code == 0
    assert query(db, "SELECT principal_id FROM principals WHERE role = 'admin'") == [("carol",)]


def test_principal_add_library_call_refuses_an_unseeded_org(db: DbUnderTest) -> None:
    with autocommit(db) as conn, pytest.raises(UnknownOrgError):
        operator_registry.OrgOperator(conn, "acme").add_principal(PrincipalRecord("carol", "core", "member"))
    assert snapshot(db) == NOTHING


# The operator commands and the domain models (CallerPrincipal, ScopeRef, InternalCapability) check an org id with
# one rule (ORG_ID). An org the operator seeds is usable by its callers, its scopes and its internal capabilities,
# and an org id the operator refuses is refused by a caller with the same message.
def _seed_org(org_id: str) -> list[str]:
    return ["seed-org", "--org", org_id, "--admin", "ada", "--team", "core"]


def _caller_in(org_id: str) -> CallerPrincipal:
    return CallerPrincipal(org_id, "ada", "core", "admin", "human", frozenset({"memory:read"}))


@pytest.mark.parametrize("org_id", ["acme:eu", "*", "ACME"], ids=["separator", "star", "upper-case"])
def test_an_org_the_operator_seeds_is_usable_by_its_callers(
    db: DbUnderTest, capsys: pytest.CaptureFixture[str], org_id: str
) -> None:
    code, _, _ = run(capsys, *_seed_org(org_id))
    caller = _caller_in(org_id)
    scope = ScopeRef(org_id, "org", "*")
    capability = InternalCapability("auto_confirm", org_id, "r")

    assert code == 0
    assert query(db, "SELECT org_id FROM release_pointers") == [(org_id,)]
    assert caller.org_id == org_id
    assert scope.org_id == org_id
    assert capability.org_id == org_id


@pytest.mark.parametrize(
    ("org_id", "problem"),
    [
        ("", "org id must not be blank"),
        ("acme ", "org id must not have surrounding spaces, got 'acme '"),
        ("ac\tme", "org id must be printable, got 'ac\\tme'"),
        ("cafe\u0301", "org id must be in Unicode normalization form NFC, got 'cafe\\u0301'"),
    ],
    ids=["blank", "padded", "unprintable", "decomposed"],
)
def test_the_operator_and_its_callers_refuse_an_org_id_with_one_message(
    db: DbUnderTest, capsys: pytest.CaptureFixture[str], org_id: str, problem: str
) -> None:
    with pytest.raises(SystemExit) as exited:
        _ = main(_seed_org(org_id))
    err = capsys.readouterr().err
    with autocommit(db) as conn, pytest.raises(ValueError) as operator_refused:
        _ = operator_registry.OrgOperator(conn, org_id)
    with pytest.raises(ValueError) as caller_refused:
        _ = _caller_in(org_id)

    assert exited.value.code == 2
    assert f"argument --org: {problem}" in err
    assert str(operator_refused.value) == problem
    assert str(caller_refused.value) == f"invalid caller principal: {problem}"
    assert snapshot(db) == NOTHING


def test_principal_add_help_says_how_it_relates_to_seed_org_and_set_role(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["principal", "add", "--help"])
    assert exited.value.code == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "after `dure seed-org`" in out
    assert "rerunning the original `dure seed-org` is refused" in out
    assert "`dure principal set-role`" in out
    assert "`dure token issue`" in out


# --- every command ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        ("seed-org", "--org", "", "--admin", "ada", "--team", "core"),
        ("seed-org", "--org", "acme", "--admin", "", "--team", "core"),
        ("seed-org", "--org", "acme", "--admin", "ada", "--team", " "),
        ("seed-org", "--org", "acme", "--admin", "ada", "--team", "core", "--member", "bob::member"),
        ("token", "list", "--org", ""),
        ("token", "revoke", "--org", "acme", "--token-id", ""),
        ("principal", "set-role", "--org", "acme", "--principal", "", "--role", "admin"),
        ("principal", "add", "--org", "acme", "--principal", " ", "--team", "core", "--role", "member"),
        ("principal", "add", "--org", "acme", "--principal", "carol", "--team", "", "--role", "member"),
    ],
    ids=["org", "admin", "team", "member-team", "list-org", "token-id", "principal", "add-principal", "add-team"],
)
def test_blank_names_are_usage_errors(db: DbUnderTest, argv: tuple[str, ...]) -> None:
    with pytest.raises(SystemExit) as exited:
        main(list(argv))
    assert exited.value.code == 2
    assert snapshot(db) == NOTHING


def _add(principal: str = "carol", team: str = "core", role: str = "member", org: str = "acme") -> tuple[str, ...]:
    return ("principal", "add", "--org", org, "--principal", principal, "--team", team, "--role", role)


def _seed(admin: str = "ada", team: str = "core", *members: str) -> tuple[str, ...]:
    argv = ("seed-org", "--org", "acme", "--admin", admin, "--team", team)
    return argv + tuple(arg for member in members for arg in ("--member", member))


UNUSABLE_ARGUMENTS = {
    "add-principal-wildcard": _add(principal="*"),
    "add-principal-seed": _add(principal="seed"),
    "add-principal-engine": _add(principal="engine"),
    "add-principal-seed-capitalised": _add(principal="Seed"),
    "add-principal-engine-upper": _add(principal="ENGINE"),
    "add-principal-colon": _add(principal="a:b"),
    "add-team-colon": _add(team="co:re"),
    "add-team-wildcard": _add(team="*"),
    "add-principal-nul": _add(principal="carol\x00"),
    "add-principal-tab": _add(principal="carol\tada"),
    "add-principal-newline": _add(principal="carol\ntok_forged"),
    "add-principal-spaces": _add(principal=" bob "),
    "add-team-spaces": _add(team="core "),
    "add-org-nul": _add(org="ac\x00me"),
    "add-principal-decomposed": _add(principal="cafe\u0301"),
    "add-team-decomposed": _add(team="cafe\u0301"),
    "add-org-decomposed": _add(org="cafe\u0301"),
    "add-role": _add(role="owner"),
    "set-role-role": ("principal", "set-role", "--org", "acme", "--principal", "bob", "--role", "owner"),
    "list-principal-tab": ("token", "list", "--org", "acme", "--principal", "bob\tx"),
    "seed-admin-seed": _seed(admin="seed"),
    "seed-admin-seed-capitalised": _seed(admin="Seed"),
    "seed-member-engine-upper": _seed("ada", "core", "ENGINE:core:member"),
    "seed-admin-colon": _seed(admin="a:b"),
    "seed-team-colon": _seed(team="co:re"),
    "seed-team-wildcard": _seed(team="*"),
    "seed-admin-newline": _seed(admin="ada\nx"),
    "seed-member-engine": _seed("ada", "core", "engine:core:member"),
    "seed-member-team-wildcard": _seed("ada", "core", "bob:*:member"),
    "seed-member-spaces": _seed("ada", "core", "bob :core:member"),
    "seed-admin-decomposed": _seed(admin="cafe\u0301"),
    "seed-team-decomposed": _seed(team="cafe\u0301"),
    "seed-member-decomposed": _seed("ada", "core", "cafe\u0301:core:member"),
}


@pytest.mark.parametrize("argv", list(UNUSABLE_ARGUMENTS.values()), ids=list(UNUSABLE_ARGUMENTS))
def test_unusable_arguments_are_usage_errors(db: DbUnderTest, capsys: pytest.CaptureFixture[str], argv: tuple[str, ...]) -> None:
    with pytest.raises(SystemExit) as exited:
        main(list(argv))
    assert exited.value.code == 2
    assert "error: argument" in capsys.readouterr().err
    assert snapshot(db) == NOTHING


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_commands_need_the_migrator_url(
    fresh_db: DbUnderTest, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv(MIGRATOR_URL_ENV, raising=False)
    else:
        monkeypatch.setenv(MIGRATOR_URL_ENV, value)
    monkeypatch.setenv("DURE_DB_URL", fresh_db.migrator_url)  # the app URL is never read
    code, _, err = run(capsys, *SEED)
    assert code == 2
    assert f"{MIGRATOR_URL_ENV} is not set" in err
    assert snapshot(fresh_db) == NOTHING


@pytest.mark.parametrize(
    "argv",
    [
        ("seed-org", "--org", "other", "--admin", "eve", "--team", "t"),
        ("token", "issue", "--org", "acme", "--principal", "ada", "--kind", "human"),
        ("token", "list", "--org", "acme"),
        ("token", "revoke", "--org", "acme", "--token-id", "tok_unknown"),
        ("principal", "set-role", "--org", "acme", "--principal", "bob", "--role", "admin"),
        ("principal", "add", "--org", "acme", "--principal", "carol", "--team", "core", "--role", "member"),
    ],
    ids=["seed-org", "token-issue", "token-list", "token-revoke", "set-role", "principal-add"],
)
def test_app_role_credentials_cannot_run_operator_commands(
    fresh_db: DbUnderTest, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, argv: tuple[str, ...]
) -> None:
    monkeypatch.setenv(MIGRATOR_URL_ENV, fresh_db.migrator_url)
    run(capsys, *SEED)
    before = snapshot(fresh_db)
    monkeypatch.setenv(MIGRATOR_URL_ENV, fresh_db.app_url)
    code, out, err = run(capsys, *argv)
    assert code == 2
    assert "must be the migration role" in err
    assert out == ""
    assert snapshot(fresh_db) == before


def test_wrong_password_fails_without_leaking_it(
    fresh_db: DbUnderTest, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "not-the-password-9q8w7e"
    monkeypatch.setenv(MIGRATOR_URL_ENV, conninfo.make_conninfo(fresh_db.migrator_url, password=secret))
    code, out, err = run(capsys, *SEED)
    assert code == 2
    assert secret not in out + err


def test_unexpected_database_error_prints_one_line_without_the_driver_detail(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    # The duplicate policy row makes the seed fail with a unique violation, whose driver text has a DETAIL line
    # that quotes the key values.
    execute(
        db, "INSERT INTO scope_policies (org_id, scope_type, owner_id, updated_by) VALUES ('acme', 'org', '*', 'x')"
    )
    _, _, err = run(capsys, *SEED)
    assert err == (
        'dure: unexpected database error (23505): duplicate key value violates unique constraint "scope_policies_pkey"\n'
    )


def test_unexpected_database_error_exits_3_without_a_traceback(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    execute(db, "ALTER TABLE api_tokens RENAME TO api_tokens_moved")
    code, out, err = run(capsys, "token", "list", "--org", "acme")
    assert code == 3
    assert err.startswith("dure: unexpected database error (42P01)")
    assert "Traceback" not in err
    assert out == ""


@pytest.mark.parametrize("name", list(COMMANDS))
@pytest.mark.usefixtures("short_lock_wait")
def test_commands_give_up_when_the_org_lock_stays_held(db: DbUnderTest, capsys: pytest.CaptureFixture[str], name: str) -> None:
    run(capsys, *SEED)
    before = snapshot(db)
    with (
        org_lock_held(db, "acme"),
        bounded_autocommit(db) as conn,
        pytest.raises(operator_registry.OrgBusyError, match="org acme is busy"),
    ):
        COMMANDS[name](operator_registry.OrgOperator(conn, "acme"))
    assert snapshot(db) == before


@pytest.mark.usefixtures("short_lock_wait")
def test_a_held_lock_on_one_org_does_not_hold_up_another(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    with org_lock_held(db, "other"), bounded_autocommit(db) as conn:
        tokens = operator_registry.OrgOperator(conn, "acme").list_tokens()
    assert [token.record.principal_id for token in tokens] == ["ada"]


@pytest.mark.usefixtures("short_lock_wait")
def test_cli_exits_4_when_the_org_lock_stays_held(db: DbUnderTest, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    run(capsys, *SEED)
    # Cancelled after five seconds, so a command without its own limit fails the test instead of hanging it.
    monkeypatch.setenv(MIGRATOR_URL_ENV, conninfo.make_conninfo(db.migrator_url, options="-c statement_timeout=5s"))
    with org_lock_held(db, "acme"):
        code, out, err = run(capsys, "token", "list", "--org", "acme")
    assert code == 4
    assert err == (
        "dure: org acme is busy: another session held a lock this command needs for over 0.1s;"
        " nothing was written, run the command again\n"
    )
    assert out == ""


@pytest.mark.usefixtures("short_lock_wait")
def test_cli_exits_4_when_a_row_the_command_writes_stays_locked(
    db: DbUnderTest, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The org lock is free; the app role holds the token's row while it records a use, as the server does.
    _, out, _ = run(capsys, *SEED)
    token_id = token_id_of(db, printed_token(out))
    before = snapshot(db)
    monkeypatch.setenv(MIGRATOR_URL_ENV, conninfo.make_conninfo(db.migrator_url, options="-c statement_timeout=5s"))
    with psycopg.connect(db.app_url) as app:
        app.execute("UPDATE api_tokens SET last_used_at = now() WHERE token_id = %s", (token_id,))
        code, out, err = run(capsys, "token", "revoke", "--org", "acme", "--token-id", token_id)
        app.rollback()
    assert code == 4
    assert err.startswith("dure: org acme is busy:")
    assert out == ""
    assert snapshot(db) == before


def test_operator_refuses_a_connection_without_autocommit(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, *SEED)
    with psycopg.connect(db.migrator_url) as conn, pytest.raises(ValueError, match="autocommit"):
        operator_registry.OrgOperator(conn, "acme").list_tokens()


def test_operator_refuses_a_transaction_opened_after_it_was_built(db: DbUnderTest, capsys: pytest.CaptureFixture[str]) -> None:
    # Inside the caller's transaction the command's own would be a savepoint, and the caller's rollback would
    # remove a token whose plaintext was already handed out.
    run(capsys, *SEED)
    before = snapshot(db)
    with autocommit(db) as conn:
        op = operator_registry.OrgOperator(conn, "acme")
        with conn.transaction(), pytest.raises(ValueError, match="open transaction"):
            op.issue_token("bob", "human", None)
    assert snapshot(db) == before


@pytest.mark.parametrize("module", [operator_registry, cli], ids=["operator_registry", "cli"])
def test_no_assert_statements(module: ModuleType) -> None:
    # python -O removes assert, so a check written with it would vanish in production.
    source = Path(str(module.__file__)).read_text(encoding="utf-8")
    assert [node.lineno for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Assert)] == []
