# AGENTS.md

Rules for AI coding agents working on this publisher.

- **Commit, push, release or upload only when the owner says so, each time.** A release is public
  as soon as it uploads. Never run a `gh` command that writes, and never use `--no-verify`.
- Never weaken the conversion sandbox or add an unsandboxed fallback: everything downloaded is
  untrusted.
- Never invent a hash, and never edit a lock file by hand.
- Only the owner sets `license_confirmed = true`.
- Tests use no network and no model weights.
- Before finishing: `just lint` and `just test`.
