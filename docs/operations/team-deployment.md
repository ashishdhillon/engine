# Team deployment

How to run one engine for a team on a shared host: the engine on the loopback address, a TLS reverse proxy in front
of it, and one token per person.

```text
client ──https──▶ nginx (TLS, :443) ──http──▶ engine (127.0.0.1:8000) ──▶ Postgres
```

## What this setup guarantees, and what it does not

- **The engine is reachable only through the proxy.** It binds to `127.0.0.1`. Plain HTTP is never served: the
  proxy closes a port 80 connection for the engine's name without answering, and does not redirect, because a client
  that follows a redirect has already sent its token in clear.
- **Identity comes from the bearer token alone.** The proxy forwards a fixed list of headers and drops every other
  one, so `Forwarded`, `X-Forwarded-*`, `X-Real-IP`, `X-Remote-User` and cookies never reach the engine. The engine
  does not read them either.
- **Token text stays out of the logs** when the token is sent the supported way, in the `Authorization` header. See
  [Logs](#logs) for the one case the proxy cannot cover.
- **A token proves who holds it, not that a person approved anything.** A person who puts their token into an agent
  makes the agent's calls look like their own. Give each person their own token, and give agents tokens without
  `memory:decide` where that fits the team's work.

## Settings

The engine reads these from the environment. An empty variable counts as unset.

| Variable | Default | On a team deployment |
|---|---|---|
| `DURE_DB_URL` | required | The `dure_app` role's connection string. `dure-serve` refuses to start with any other role. |
| `DURE_PORT` | `8000` | The loopback port the proxy forwards to. |
| `DURE_ALLOWED_HOSTS` | unset: only loopback `Host` headers are accepted | The name the proxy forwards as `Host`, for example `mem.example.com`. Lowercase, no scheme, comma-separated if there are several. Once set, only these are accepted; any other `Host` gets 421. |
| `DURE_ALLOWED_ORIGINS` | unset | `https://mem.example.com`. Only `https://` origins are accepted. A request with another `Origin` header gets 403; a request without one, as MCP clients outside a browser send it, is not checked for it. Needs `DURE_ALLOWED_HOSTS`. |
| `DURE_MAX_REQUEST_BODY_BYTES` | `4194304` (4 MiB) | Keep `client_max_body_size` in the proxy the same. Above it: 413. |
| `DURE_REQUEST_TIME_LIMIT_S` | `120` | Keep `proxy_read_timeout` in the proxy above it. After it: 504 `{"error": "timeout"}`. |

Without `DURE_ALLOWED_HOSTS` the engine answers every request that comes through the proxy with 421: on the
loopback address the MCP SDK accepts only loopback `Host` headers, to protect against DNS rebinding.

**What the time limit stops, and what it does not.** It ends the caller's wait, not the work:

- A tool call answers 504 at the limit. An async tool is cancelled there. A sync tool keeps running to its end in a
  worker thread, holding its database connection, and anything it writes still commits.
- A slow token lookup cannot be interrupted, so its 504 is sent when the lookup returns. The database statement
  timeout bounds it, and the proxy's `proxy_read_timeout` is the outer bound.

So a 504 does not mean nothing happened. A client must not send a write again after a 504 without first checking
whether the first one took effect.

## The engine

`dure-serve` starts the engine: one process, bound to `127.0.0.1` on `DURE_PORT`. Before it serves, it checks
that `DURE_DB_URL` connects as the restricted `dure_app` role and stops with exit status 2 otherwise, or when a
setting is missing or invalid. It reads the bind address from no setting, so a deployment cannot open it to the
network by mistake.

It runs a single process on purpose, with no worker option. The LLM cost budget and the per-key concurrency limit
are kept in process memory, so a second process would double both, and each process would open its own database
pool. Restarting it is the host's job, for example with systemd. Exit status 2 means a setting or the database
role is wrong, which a restart cannot fix: the unit does not restart on it, and an operator has to look at the
journal.

```ini
# /etc/systemd/system/dure-mem.service
[Unit]
Description=dure memory engine
After=network-online.target

[Service]
User=dure
EnvironmentFile=/etc/dure-mem/env
ExecStart=/opt/dure-mem/.venv/bin/dure-serve
Restart=on-failure
RestartSec=5
# A setup error: restarting would only fail again.
RestartPreventExitStatus=2
NoNewPrivileges=yes
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes

[Install]
WantedBy=multi-user.target
```

`/etc/dure-mem/env` holds `DURE_DB_URL`, with the `dure_app` password, and the settings above. systemd reads it as
root before starting the service, so make it owned by root and readable by root only (`chown root:root`,
`chmod 600`); the service user does not need to read it. Keep it out of version control. It must not hold `DURE_MIGRATOR_DB_URL`:
the serving process never needs the migration role. In a container, a restart policy such as `restart:
unless-stopped` does the same job.

`dure-serve` does not write an access log; the proxy keeps one. It does not trust `X-Forwarded-*` headers either:
identity comes from the token, and the proxy does not send them.

## The proxy

[`deploy/nginx/dure-mem.conf`](../../deploy/nginx/dure-mem.conf) is a template for nginx 1.25.1 or later. It was
chosen over other proxies because nginx can forward a fixed allowlist of request headers
(`proxy_pass_request_headers off` plus one `proxy_set_header` per header); other proxies remove headers by name, and a
header nobody thought of passes through.

1. Replace `mem.example.com` and the certificate paths. Get the certificate the way the host gets others, for example
   with certbot using the DNS or TLS-ALPN challenge: the template does not serve port 80, so the HTTP challenge does
   not work with it.
2. Keep `client_max_body_size` equal to `DURE_MAX_REQUEST_BODY_BYTES` and `proxy_read_timeout` above
   `DURE_REQUEST_TIME_LIMIT_S`.
3. Check the syntax: `deploy/nginx/check.sh` runs `nginx -t` on the template in a container with a throwaway
   certificate. On the host itself, run `nginx -t` after installing the file.
4. Open only 443 (and 80, which the template refuses) in the host firewall. Port 8000 stays closed: it listens on
   loopback anyway.

**Flood limits.** Every request to `/mcp` takes one of the engine's database connections for its token check,
forged tokens included, and a tool call refused for its scope or role writes an audit row. A flood from one address
could fill the pool, after which valid callers get 503 until it drains, and could fill the audit log. The template
limits each client address to 20 requests a second (bursts of 40) and 20 open connections on `/mcp`, and 2 a second
on `/healthz`; above that nginx answers 429. A small team's agents stay well below these. Clients behind one NAT
address share the limits, so raise them if the whole team comes through one address.

**Idle connections.** nginx keeps connections to the engine open between requests. Its `keepalive_timeout` in the
upstream block (4 s) must stay below uvicorn's idle timeout (5 s); otherwise nginx can send a request on a
connection the engine is just closing, and the client gets an occasional 502.

## Check after each change

Run these from a machine outside the host. Read the token into a shell variable without echoing it, and pass it
to commands only through standard input, never as an argument: arguments are visible to every user of the machine
in `ps`.

```sh
read -rs TOKEN    # paste the token, then Enter; nothing is shown
```

| Check | Command | Expected |
|---|---|---|
| HTTPS works | `curl -s https://mem.example.com/healthz` | `{"status":"ok"}` |
| HSTS is sent | `curl -sI https://mem.example.com/healthz \| grep -i strict-transport-security` | one line |
| Plain HTTP is refused | `curl -s http://mem.example.com/mcp` | empty reply (curl exit status 52), no redirect |
| The engine is not reachable directly | `curl -s --max-time 5 http://mem.example.com:8000/healthz` | connection refused or timed out |
| A token is needed | `curl -s -o /dev/null -w '%{http_code}' -X POST https://mem.example.com/mcp` | `401` |
| The token works through the proxy | `mcp_initialize` below | `200`, not `421` |
| A foreign origin is refused | `mcp_initialize -H 'Origin: https://evil.example'` | `403` |
| A query string is refused | `curl -s -o /dev/null -w '%{http_code}' -X POST 'https://mem.example.com/mcp?x=1'` | `400` |
| Other paths are closed | `curl -s -o /dev/null -w '%{http_code}' https://mem.example.com/docs` | `404` |
| No token in the logs | on the host, see below | `0` |

`mcp_initialize` sends an MCP `initialize` request. curl reads the `Authorization` header from standard input
(`-H @-`), so the token is not in its arguments:

```sh
mcp_initialize() {
  printf 'Authorization: Bearer %s\n' "$TOKEN" | curl -s -o /dev/null -w '%{http_code}\n' https://mem.example.com/mcp \
    -H @- -H 'Accept: application/json, text/event-stream' -H 'Content-Type: application/json' "$@" \
    -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"check","version":"1"}}}'
}
mcp_initialize
```

On the host, count the token in the logs the same way, giving grep the token as a pattern file on standard input
(`-f -`) rather than as an argument:

```sh
printf '%s\n' "$TOKEN" | grep -cFf - /var/log/nginx/dure-mem.access.log /var/log/nginx/dure-mem.error.log
journalctl -u dure-mem | grep -cFf <(printf '%s\n' "$TOKEN")
```

`printf` is a shell builtin, so it does not appear in `ps` either. When done, `unset TOKEN`.

## Logs

- **nginx access log**: the `dure_mem` format writes the method, the path without its query string, the status and
  the timing. No header value.
- **nginx error log**: at `warn`, never `debug`; the debug log writes every request header. Some errors write the
  whole request line, query string included. The template refuses any `/mcp` request with a query string before it
  reaches the engine, so an engine failure does not log one. One case remains: a body above `client_max_body_size` is
  refused before that rule runs, so an oversized request with a token in its URL has the token logged. The engine never
  reads a token from the URL; tell clients to send it only in the `Authorization` header.
- **The engine**: `dure-serve` logs to standard error, which systemd keeps in the journal. Authentication failures go
  to the `dure_mem.security` log with a reason code and a token id, never the token. The engine does not write an
  access log of its own; the proxy keeps one.

## Issuing and handing over tokens

One token per person, issued by an operator with the `dure` operator commands. These connect with
`DURE_MIGRATOR_DB_URL`, the migration role, which the serving engine never has.

1. **Register the person** if they are not yet: `dure principal add --org <org> ...` (see
   `dure principal add --help`).
2. **Issue the token**: `dure token issue --org <org> --principal <id> --kind human` (or `--kind agent` for an agent
   the person runs). The default scopes are the person's role cap without `memory:write:org`; pass `--scope` for
   fewer. The command prints the token once. The engine stores only its digest, so it cannot be shown again.
3. **Hand it over through the team's password manager.** Create an item that holds only the token, share it with
   that person alone, and delete the item once they confirm in step 5 that the token works. If the team has no
   password manager, use an end-to-end encrypted message that expires on its own, sent to that person only. Never
   use chat channels, email, tickets, wikis or shared documents: they keep copies that others can read. Before
   sharing, confirm through a second channel (in person, or a call) that the account you share with is that
   person's.
4. **Leave no copy behind.** Clear the terminal scrollback, and do not paste the token into a file, a note or a
   command line. If the terminal session is recorded (`script`, tmux logging), turn that off before issuing.
5. **The recipient** puts it into their MCP client's configuration or their system keychain, not into a repository,
   and runs the `initialize` check above once. If it fails, the operator revokes the token and issues a new one rather
   than sending the same one again.
6. **Revoke** with `dure token revoke --org <org> --token-id <id>` (`dure token list` shows the ids) when a token
   may have leaked, when a device holding it is lost, and when the person leaves the team. Revocation takes effect from
   the next request.
7. **A role change** with `dure principal set-role` narrows the person's existing tokens from the next request: a
   token keeps only the scopes the new role allows. The command lists the tokens that carry more, so they can be
   revoked and replaced with ones that match the new role.

Tokens issued this way do not expire, and there is no scheduled rotation. Replacing a token means issuing a new one
and revoking the old one, as in step 6. An expiry and rotation policy is still to be decided before a real team
deployment.
