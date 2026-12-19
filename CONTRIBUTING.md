# Contributing

한국어: [CONTRIBUTING.ko.md](CONTRIBUTING.ko.md). This English file is the source of truth; a PR that changes one changes the other.

## Workflow

1. **Start from an issue.** Pick one or open one with the bug, feature or task form. A follow-up that comes out of a review is a task.
2. **Branch from `main`.** Name the branch `type/short-name`, for example `feat/evidence-engine`.
   If your branch is stacked on another branch that is not merged yet, move it after that one is squash-merged: `git rebase --onto origin/main <base-branch> <your-branch>`. The squash commit on `main` replaces the base branch's commits, so changing the PR base alone leaves them in your PR.
3. **Open a pull request** and fill in the template. Link the issue with `Fixes #123`, or `Part of #123` when the PR does not finish it.
4. **Merge by squash** once CI passes and a reviewer approves. The branch is deleted automatically.

## Pull requests

We squash-merge, so each PR becomes one commit on `main`: the PR title is the commit subject and the PR description is the commit body.

- **Title**: `type(scope): description`, for example `fix(server): reject an empty team`. The scope is optional. CI checks the format.
- **Types**: `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `ci`, `build`, `chore`, `revert`.
- **Description**: write it for someone reading `git log` a year from now. Say what changes and why, and how you tested it. Put questions for the reviewer, screenshots and other discussion in PR comments, not in the description.
- **One PR, one change.** Leave unrelated cleanup for another PR.
- Write titles, descriptions and commit messages in English.

## Development

Python 3.14, [uv](https://docs.astral.sh/uv/), and PostgreSQL with the pgvector extension. The repository is a single uv project, `dure-mem`.

Only Python 3.14 is supported. The engine normalizes text with the Unicode data of the running Python before it hashes it, so a stored hash can stop matching under another Python minor.

```bash
uv sync                 # install the development tools
uv run ruff check .     # lint
uv run basedpyright     # type check
```

Run these before you push.

### Database

The supported PostgreSQL versions are 17 and 18, with pgvector 0.8.7. CI runs the tests on both. `compose.yaml` starts 18 by default; set `DURE_PG_TAG=0.8.7-pg17` for 17, and `DURE_PG_PORT` if port 5432 is taken.

```bash
docker compose pull             # fetch the current image for the tag
docker compose up -d --wait     # start PostgreSQL and wait until it is ready
DURE_TEST_DB_URL=postgresql://dure_migrator:dure_migrator@127.0.0.1:${DURE_PG_PORT:-5432}/dure uv run pytest -n auto
```

Without `DURE_TEST_DB_URL` the database tests are skipped, or fail when `CI` is set.

Pull the image again after each PostgreSQL minor release. The tag, such as `0.8.7-pg18`, stays the same when the server inside it is updated, and `docker compose up` keeps using the image you pulled before. The container has no volume, so starting it from a new image also starts with an empty database.

Follow the code conventions in [CONVENTIONS.md](CONVENTIONS.md). Reviews refer to them.

## Use of AI

AI tools are welcome here, including agents that open issues and pull requests and write their descriptions.

- **You are responsible for what you submit.** Read the whole diff before you ask for review, be able to explain every change in it, and answer review comments yourself.
- **Disclose it in the PR.** Check "AI assistance was used to create this PR" in the template and name the tool. Because the PR description becomes the commit body, this is also the record in git history.
- **Do not credit a model in commits.** No `Co-Authored-By` or similar trailer for an AI tool. The repository's `.claude/settings.json` turns this off for Claude Code; if you use another tool, turn it off there.

Instructions for coding agents are in [AGENTS.md](AGENTS.md).
