"""The dure operator commands against a migrated database (#4)."""

from __future__ import annotations

import hashlib

import psycopg
import pytest

from dure_mem.adapters.cli import main
from dure_mem.domain.tokens import DEFAULT_ADMIN_SCOPES
from tests.db import DbUnderTest


@pytest.fixture
def db(fresh_db: DbUnderTest, monkeypatch: pytest.MonkeyPatch) -> DbUnderTest:
    monkeypatch.setenv("DURE_MIGRATOR_DB_URL", fresh_db.migrator_url)
    return fresh_db


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


def printed_token(out: str) -> str:
    return out.strip().splitlines()[-1]


def query(db: DbUnderTest, sql: str, *params: object) -> list[tuple[object, ...]]:
    with psycopg.connect(db.migrator_url) as conn:
        return conn.execute(sql.encode(), params).fetchall()


def counts(db: DbUnderTest) -> tuple[object, ...]:
    return query(
        db,
        "SELECT (SELECT count(*) FROM principals), (SELECT count(*) FROM api_tokens),"
        " (SELECT count(*) FROM releases), (SELECT count(*) FROM release_pointers),"
        " (SELECT count(*) FROM scope_policies)",
    )[0]


SEED = ("seed-org", "--org", "acme", "--admin", "ada", "--team", "core", "--member", "bob:core:member")


def test_seed_org_creates_the_org_and_prints_the_admin_token_once(db: DbUnderTest, capsys) -> None:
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

    [(token_hash, kind, scopes, principal)] = query(db, "SELECT token_hash, kind, scopes, principal_id FROM api_tokens")
    assert token_hash == hashlib.sha256(token.encode()).digest()
    assert (kind, principal) == ("human", "ada")
    assert set(scopes) == DEFAULT_ADMIN_SCOPES  # pyright: ignore[reportArgumentType]
    assert "memory:write:org" not in scopes  # pyright: ignore[reportOperatorIssue]


def test_seed_org_rerun_with_the_same_values_changes_nothing(db: DbUnderTest, capsys) -> None:
    run(capsys, *SEED)
    before = counts(db)
    code, out, _ = run(capsys, *SEED)
    assert code == 0
    assert "nothing changed" in out
    assert "dure_" not in out
    assert counts(db) == before


@pytest.mark.parametrize(
    "changed",
    [
        ("--team", "other"),
        ("--member", "bob:core:reviewer"),
        ("--member", "carol:core:member"),
    ],
)
def test_seed_org_rerun_with_different_values_fails_and_changes_nothing(
    db: DbUnderTest, capsys, changed: tuple[str, str]
) -> None:
    run(capsys, *SEED)
    before = counts(db)
    argv: list[str] = list(SEED)
    flag, value = changed
    if flag == "--team" or value.startswith("bob:"):
        argv[argv.index(flag) + 1] = value
    else:
        argv += [flag, value]
    code, _, err = run(capsys, *argv)
    assert code == 1
    assert "different values" in err
    assert counts(db) == before


def test_agent_token_never_gets_decision_scopes(db: DbUnderTest, capsys) -> None:
    run(capsys, *SEED)
    code, out, _ = run(capsys, "token", "issue", "--org", "acme", "--principal", "ada", "--kind", "agent")
    assert code == 0
    token = printed_token(out)
    [(scopes,)] = query(
        db, "SELECT scopes FROM api_tokens WHERE token_hash = %s", hashlib.sha256(token.encode()).digest()
    )
    assert set(scopes) == {"memory:read", "memory:write:personal", "memory:write:team"}  # pyright: ignore[reportArgumentType]

    for scope in ("memory:decide", "memory:retract", "memory:delete", "memory:policy", "memory:admin"):
        before = counts(db)
        code, _, err = run(
            capsys, "token", "issue", "--org", "acme", "--principal", "ada", "--kind", "agent", "--scope", scope
        )
        assert code == 1, scope
        assert "over the agent/admin cap" in err
        assert counts(db) == before


def test_write_org_only_when_asked_for_explicitly(db: DbUnderTest, capsys) -> None:
    run(capsys, *SEED)
    base = ("token", "issue", "--org", "acme", "--principal", "ada", "--kind", "human")
    _, out, _ = run(capsys, *base)
    default = printed_token(out)
    _, out, _ = run(capsys, *base, "--scope", "memory:write:org", "--scope", "memory:read")
    explicit = printed_token(out)
    rows: dict[object, object] = {row[0]: row[1] for row in query(db, "SELECT token_hash, scopes FROM api_tokens")}
    assert "memory:write:org" not in rows[hashlib.sha256(default.encode()).digest()]  # pyright: ignore[reportOperatorIssue]
    assert set(rows[hashlib.sha256(explicit.encode()).digest()]) == {"memory:write:org", "memory:read"}  # pyright: ignore[reportArgumentType]


def test_issue_rejects_unknown_scopes_and_unregistered_principals(db: DbUnderTest, capsys) -> None:
    run(capsys, *SEED)
    before = counts(db)
    code, _, err = run(
        capsys, "token", "issue", "--org", "acme", "--principal", "ada", "--kind", "human", "--scope", "memory:all"
    )
    assert (code, "unknown scopes" in err) == (1, True)
    code, _, err = run(capsys, "token", "issue", "--org", "acme", "--principal", "ghost", "--kind", "human")
    assert (code, "not registered" in err) == (1, True)
    assert counts(db) == before


def test_token_list_shows_no_secret_and_revoke_sets_revoked_at(db: DbUnderTest, capsys) -> None:
    _, out, _ = run(capsys, *SEED)
    token = printed_token(out)
    code, listing, _ = run(capsys, "token", "list", "--org", "acme")
    assert code == 0
    assert token not in listing
    assert hashlib.sha256(token.encode()).hexdigest() not in listing
    token_id = listing.split("\t", 1)[0]
    assert "\tactive\t" in listing

    assert run(capsys, "token", "revoke", "--org", "acme", "--token-id", token_id)[0] == 0
    assert query(db, "SELECT revoked_at IS NOT NULL FROM api_tokens WHERE token_id = %s", token_id) == [(True,)]
    assert "\trevoked\t" in run(capsys, "token", "list", "--org", "acme")[1]
    assert run(capsys, "token", "revoke", "--org", "acme", "--token-id", token_id)[0] == 1


def test_principal_set_role(db: DbUnderTest, capsys) -> None:
    run(capsys, *SEED)
    assert run(capsys, "principal", "set-role", "--org", "acme", "--principal", "bob", "--role", "reviewer")[0] == 0
    assert query(db, "SELECT role FROM principals WHERE principal_id = 'bob'") == [("reviewer",)]
    code, _, err = run(capsys, "principal", "set-role", "--org", "acme", "--principal", "ghost", "--role", "admin")
    assert (code, "not registered" in err) == (1, True)


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_commands_need_the_migrator_url(
    fresh_db: DbUnderTest, capsys, monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv("DURE_MIGRATOR_DB_URL", raising=False)
    else:
        monkeypatch.setenv("DURE_MIGRATOR_DB_URL", value)
    monkeypatch.setenv("DURE_DB_URL", fresh_db.migrator_url)  # the app URL is never read
    code, _, err = run(capsys, *SEED)
    assert (code, "DURE_MIGRATOR_DB_URL is not set" in err) == (2, True)
    assert counts(fresh_db) == (0, 0, 0, 0, 0)


def test_app_role_credentials_cannot_seed_or_issue(fresh_db: DbUnderTest, capsys, monkeypatch) -> None:
    monkeypatch.setenv("DURE_MIGRATOR_DB_URL", fresh_db.migrator_url)
    run(capsys, *SEED)
    before = counts(fresh_db)
    monkeypatch.setenv("DURE_MIGRATOR_DB_URL", fresh_db.app_url)
    for argv in (
        ("seed-org", "--org", "other", "--admin", "eve", "--team", "t"),
        ("token", "issue", "--org", "acme", "--principal", "ada", "--kind", "human"),
        ("principal", "set-role", "--org", "acme", "--principal", "bob", "--role", "admin"),
    ):
        code, out, err = run(capsys, *argv)
        assert code == 2, argv
        assert "permission denied" in err
        assert "dure_" not in out
    assert counts(fresh_db) == before


def test_wrong_password_fails_without_leaking_it(fresh_db: DbUnderTest, capsys, monkeypatch) -> None:
    from psycopg import conninfo

    secret = "not-the-password-9q8w7e"
    monkeypatch.setenv("DURE_MIGRATOR_DB_URL", conninfo.make_conninfo(fresh_db.migrator_url, password=secret))
    code, out, err = run(capsys, *SEED)
    assert code == 2
    assert secret not in out + err


def test_member_token_gets_the_member_cap(db: DbUnderTest, capsys) -> None:
    run(capsys, *SEED)
    code, out, _ = run(capsys, "token", "issue", "--org", "acme", "--principal", "bob", "--kind", "human")
    assert code == 0
    token = printed_token(out)
    [(scopes,)] = query(
        db, "SELECT scopes FROM api_tokens WHERE token_hash = %s", hashlib.sha256(token.encode()).digest()
    )
    assert set(scopes) == {"memory:read", "memory:write:personal", "memory:write:team"}  # pyright: ignore[reportArgumentType]
    before = counts(db)
    code, _, err = run(
        capsys, "token", "issue", "--org", "acme", "--principal", "bob", "--kind", "human", "--scope", "memory:decide"
    )
    assert (code, "over the human/member cap" in err) == (1, True)
    assert counts(db) == before
