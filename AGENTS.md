# AGENTS.md

Instructions for AI coding agents working on this publisher.

## Rules

- Be concise. Lead with the answer; tag claims High/Medium/Low by what was verified (docs, code,
  command output). Default Low.
- US English everywhere (comments, docs, strings).
- **Commits, pushes, releases and uploads happen only when the owner says so, each time.** Never
  run `gh release create` or another `gh` write, never create a GitHub repo, never use `--no-verify`.
- No secrets anywhere: no token, no Kaggle credential. The publisher uses the owner's own `gh`
  login; there is no CI secret and no CI that publishes.
- Treat everything downloaded as untrusted. A source is hash-checked before anything reads it; a
  pickle is loaded only by a `convert.py` inside the sandbox; the parity reference is read with
  `allow_pickle=False`; an output that is not a regular file is refused. Never weaken the sandbox
  (no network, empty environment but `PATH`, writes only in the output) or add an unsandboxed
  fallback.
- A recipe with `license_confirmed = false` is never published; only the owner flips it, after the
  license is settled.
- Hashes are never invented: a value is read from the host's own metadata or from a file that was
  checked. Lock files come from `uv lock`; never edit one by hand.
- Tests use fakes and tiny fixtures only: no network, no model weights, each under 1 s.
  No skipped tests, except the macOS-only `sandbox-exec` ones.
- Keep it small: no unrequested feature, no dead code.
- Before finishing: `just lint` and `just test`.
