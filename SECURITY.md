# Security policy

## Supported versions

There is no release yet. Security fixes go to the `main` branch only, so the supported version is the latest commit on `main`.

When releases begin, this section will list which of them receive fixes.

## Reporting a vulnerability

Report it privately through GitHub: open the [Security tab](https://github.com/dure-ai/engine/security) and choose **Report a vulnerability**, or go straight to the [new advisory form](https://github.com/dure-ai/engine/security/advisories/new). Only you and the maintainers can see the report.

Do not open a public issue, pull request or discussion about a vulnerability before it is fixed.

Include what you can of:

- the affected file, function or tool, and the commit you tested
- the steps to reproduce it, or a proof of concept
- what an attacker gains: for example, reading another team's memories, using a token beyond its scopes, or reading a secret such as an API key or a database password

If you found a leaked secret, report it the same way and do not use it.

We reply in the advisory, fix the issue in a private fork where needed, and publish the advisory once the fix is on `main`. We credit you in the advisory unless you ask us not to.
