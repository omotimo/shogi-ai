# Public Repository Safety Rules

This repository (`omotimo/shogi-ai`) is safe for public hosting under the MIT license. Every developer and AI agent (including `/swarm` workers) MUST follow these rules on every commit and push:

1. **No credentials or secrets**: Never commit passwords, Floodgate tripcode secrets, API keys, tokens, private keys, or `.env` files. Use obvious placeholders such as `YOUR_USER` and `floodgate-300-10F,YOUR_SECRET_TRIP` in docs, `Makefile`, and `.env.example`.
2. **No personal information or local paths**: Never commit personal email addresses, real names, or machine-specific paths (e.g., `/Users/...`). Always verify the repo-local git email is set to `241403648+omotimo@users.noreply.github.com` before committing.
3. **No datasets, weights, logs, or game records**: Keep `data/`, `weights/*.nnue`, `games/*.csa`, `logs/`, and large binaries out of git (respect `.gitignore`).
4. **License hygiene**: Do not copy GPL or proprietary third-party engine code into this MIT-licensed repository.
5. **Pre-push check**: Before running `git push`, inspect staged changes to confirm no secret, real email, or local home path is included.
