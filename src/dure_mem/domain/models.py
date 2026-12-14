"""Domain value objects. Standard library only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ScopeType = Literal["personal", "team", "org"]


@dataclass(frozen=True)
class ScopeRef:
    org_id: str
    scope_type: ScopeType
    owner_id: str  # org: "*", team: team_id, personal: principal_id
