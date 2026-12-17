"""The visibility rule for scopes. Standard library only.

The store applies the same rule in SQL, written separately on purpose, so that a contract test can compare
the store's results with this function for every caller and scope and a mistake in either one shows up as a
mismatch.
"""

from __future__ import annotations

from dure_mem.domain.models import CallerPrincipal, ScopeRef


def can_see_scope(caller: CallerPrincipal, scope: ScopeRef, *, admin_review: bool = False) -> bool:
    """Whether rows in scope are visible to caller.

    A caller sees the org scope, their own team's scope and their own personal scope, all in their own org.
    Admin review lets an admin see every scope in their own org; it never crosses orgs, and for any other
    role it changes nothing. Only the bool True turns it on: any other value, such as a JSON "false" or 1
    passed through untyped, raises TypeError rather than being read by truthiness.
    """
    if not isinstance(admin_review, bool):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(  # pyright: ignore[reportUnreachable]
            f"admin_review must be a bool, got {type(admin_review).__name__}"
        )
    if scope.org_id != caller.org_id:
        return False
    if admin_review is True and caller.role == "admin":
        return True
    match scope.scope_type:
        case "org":
            return True
        case "team":
            return scope.owner_id == caller.team_id
        case "personal":
            return scope.owner_id == caller.principal_id
