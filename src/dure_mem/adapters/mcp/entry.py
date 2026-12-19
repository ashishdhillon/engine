"""Checks every tool call passes before its handler runs: unknown arguments, then the token's scopes, then the
role the tool needs. The transport has already checked the token itself.

Row visibility and owner rules (a forged scope or owner_id) need the storage layer's scope rule and are checked
inside each tool, not here.
"""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import NoReturn, TypeIs, override

import anyio.to_thread
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.shared.exceptions import MCPError
from mcp.types import (
    CallToolResult,
    Icon,
    InputRequiredResult,
    TextContent,
    Tool,
    ToolAnnotations,
)
from pydantic import ValidationError
from starlette.requests import Request

from dure_mem.adapters.mcp.auth import caller_of
from dure_mem.domain.models import CallerPrincipal
from dure_mem.domain.tokens import Scope
from dure_mem.errors import DureError, ErrorCode, StoreUnavailableError
from dure_mem.ports.audit import AuditPort, EntryRejection


@dataclass(frozen=True)
class EntryRule:
    """any_of: the call needs at least one of these scopes. admin_only: the call also needs the admin role.

    Write tools check one of the write scopes here; the exact scope for the target range is checked after the
    target is resolved.
    """

    any_of: frozenset[Scope]
    admin_only: bool = False


READ = EntryRule(frozenset({"memory:read"}))
WRITE = EntryRule(frozenset({"memory:write:personal", "memory:write:team", "memory:write:org"}))

# The scope and role each tool needs.
TOOL_RULES: Mapping[str, EntryRule] = MappingProxyType(
    {
        "memory_record": WRITE,
        "propose": WRITE,
        "memory_recall": READ,
        "memory_check_current": READ,
        "memory_pending": READ,
        "report_feedback": READ,
        "memory_decide": EntryRule(frozenset({"memory:decide"})),
        "memory_retract": EntryRule(frozenset({"memory:retract"})),
        "memory_delete": EntryRule(frozenset({"memory:delete"}), admin_only=True),
        "memory_policy": EntryRule(frozenset({"memory:policy"}), admin_only=True),
    }
)

# Rows that depend on the action argument. Only an exact match selects one; any other value, a missing action
# or one of another type gets the tool's own row, which is the stricter one.
ACTION_RULES: Mapping[tuple[str, str], EntryRule] = MappingProxyType({("memory_delete", "request_delete"): WRITE})

REJECTIONS: Mapping[EntryRejection, tuple[ErrorCode, str]] = MappingProxyType(
    {
        "rejected_scope": ("INSUFFICIENT_SCOPE", "the token does not carry the scope this tool needs"),
        "rejected_role": ("PERMISSION_DENIED", "this tool needs the admin role"),
    }
)


def _is_http_request(value: object) -> TypeIs[Request]:
    # isinstance alone narrows to Request[Unknown]: the SDK types the request as Any, and Request is generic.
    return isinstance(value, Request)


def tool_caller(ctx: Context) -> CallerPrincipal:
    """The authenticated caller, as the bearer middleware resolved it. Tools take identity from here only, never
    from their arguments or from clientInfo. Raises when the call did not come through an HTTP request."""
    request = ctx.request_context.request
    if not _is_http_request(request):
        raise TypeError("tool called outside an HTTP request")
    return caller_of(request)


class DureMCPServer(MCPServer):
    def __init__(self, audit: AuditPort, rules: Mapping[str, EntryRule] = TOOL_RULES) -> None:
        super().__init__(name="dure-mem")
        self._audit = audit
        self._rules: Mapping[str, EntryRule] = rules

    @override
    def add_tool(
        self,
        fn: Callable[..., object],
        name: str | None = None,
        title: str | None = None,
        description: str | None = None,
        annotations: ToolAnnotations | None = None,
        icons: list[Icon] | None = None,
        meta: dict[str, object] | None = None,
        structured_output: bool | None = None,
    ) -> None:
        """The @tool() decorator registers through here, so a tool without an entry rule fails at registration
        and can never be called."""
        tool_name = name or fn.__name__
        if tool_name not in self._rules:
            raise RuntimeError(f"tool {tool_name} has no entry rule")
        super().add_tool(
            fn,
            name=tool_name,
            title=title,
            description=description,
            annotations=annotations,
            icons=icons,
            meta=meta,
            structured_output=structured_output,
        )

    @override
    async def call_tool(
        self, name: str, arguments: dict[str, object], context: Context | None = None
    ) -> CallToolResult | InputRequiredResult:
        tool = next((t for t in await self.list_tools() if t.name == name), None)
        if tool is None:
            return await super().call_tool(name, arguments, context)  # unknown tool: the SDK's own error
        try:
            await self._check_entry(tool, arguments, context)
            return await super().call_tool(name, arguments, context)
        except DureError as e:
            return _error_result(e)
        except UnexpectedToolError as e:
            # The tool crashed. A DureError it raised on purpose, or a store failure the caller may retry, gets the
            # envelope; anything else stays a server error, logged by the SDK, and the caller sees only that the
            # tool failed.
            error = _tool_error(e.__cause__)
            if error is None:
                raise
            return _error_result(error)
        except ToolError as e:
            # Only the SDK's own argument validation is the caller's fault.
            if isinstance(e.__cause__, ValidationError):
                field = ".".join(str(p) for p in e.__cause__.errors()[0]["loc"])
                return _error_result(DureError("INVALID_ARGUMENT", "the arguments do not match the tool schema", field=field))
            raise
        except MCPError:
            raise
        except Exception as e:
            # Raised by the entry check itself (audit store down, no caller): keep its text on the server.
            raise UnexpectedToolError(f"Error executing tool {name}") from e

    async def _check_entry(self, tool: Tool, arguments: Mapping[str, object], context: Context | None) -> None:
        if context is None:
            raise TypeError(f"tool {tool.name} called without a request context")  # no caller: fail closed
        caller = tool_caller(context)
        # Unknown fields (user_id, role, team, ...) are refused, not ignored, and not audited.
        unknown = sorted(set(arguments) - set(tool.input_schema.get("properties", {})))
        if unknown:
            raise DureError("INVALID_ARGUMENT", f"unknown argument {unknown[0]}", field=unknown[0])
        rule = self._rules[tool.name]
        action = arguments.get("action")
        if isinstance(action, str):
            rule = ACTION_RULES.get((tool.name, action), rule)
        if not (rule.any_of & caller.scopes):
            await self._reject(caller, tool.name, "rejected_scope")
        if rule.admin_only and caller.role != "admin":
            await self._reject(caller, tool.name, "rejected_role")

    async def _reject(self, caller: CallerPrincipal, tool: str, result: EntryRejection) -> NoReturn:
        code, message = REJECTIONS[result]
        # The audit port is sync and its writer may block, so it runs in a worker thread, off the event loop.
        await anyio.to_thread.run_sync(self._audit.record_entry_rejection, caller, tool, result, code)
        raise DureError(code, message)


def _tool_error(failure: BaseException | None) -> DureError | None:
    """The envelope error for what a tool raised, or None when the caller is only told that the tool failed. A
    store failure that is not retryable stays a server error: after a write lost its connection, whether it
    committed is unknown, and no error code says so."""
    match failure:
        case DureError():
            return failure
        case StoreUnavailableError(retryable=True):
            return DureError("STORE_UNAVAILABLE", "the database is unavailable; the same call may be sent again")
        case _:
            return None


def _error_result(error: DureError) -> CallToolResult:
    envelope = error.envelope()
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(envelope))], structured_content=envelope, is_error=True
    )
