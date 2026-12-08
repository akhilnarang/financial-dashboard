# Authentication

Every route needs a credential. Only the sign-in pages under `/auth/` and the files under `/static/` are open.

- **Web UI: passkeys.** The browser signs in with a WebAuthn passkey and gets a session cookie. The session lasts 7 days, and each use extends it. A passkey works only on the host name it was added on (for example `dash.example`), and the page must be served over HTTPS or from `localhost`.
- **Machine clients: API tokens.** A client sends `Authorization: Bearer fd_...`. A token can use every `/api/` route. `/api/mcp` takes a token only, never the session cookie. HTML pages do not take a token.
- **Cross-site writes are refused.** A browser request that can change state must come from this site (`Sec-Fetch-Site`, or `Origin` matching `Host`).

Add the first passkey from the server shell:

```bash
uv run python -m scripts.auth enroll --origin https://dash.example   # one-time link, valid 15 minutes
```

Open the link and follow the browser prompt. The code is in the URL fragment, so it never reaches the server or its logs, and the page clears it from the address bar. Without `--origin`, the link uses the `app.base_url` setting. If that is empty too, the command prints the code to type on `/auth/enroll`. Do the same to recover if every passkey is lost. When you are signed in, **Settings → Passkeys → Add a passkey** needs no code.

Make and revoke API tokens in **Settings → API tokens**, or from the shell:

```bash
uv run python -m scripts.auth token create "sms forwarder"   # prints the token once
uv run python -m scripts.auth token list
uv run python -m scripts.auth token revoke "sms forwarder"
```

The dashboard stores only the SHA-256 of each token. The old `AUTH_USERNAME`, `AUTH_PASSWORD` and `MCP_TOKEN` keys do nothing; startup logs a warning until you remove them from `.env`. **Settings → Passkeys → Sign out everywhere** ends every web session.
