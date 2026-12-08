# Security policy

## Supported versions

Security fixes are applied to the latest `0.1.x` release. Older versions may
not receive fixes.

## Reporting a vulnerability

Report vulnerabilities privately through GitHub Security Advisories:

https://github.com/Ravino/gigaam-voice-gateway/security/advisories/new

Do not open a public issue for a vulnerability before a fix is available.
Include the affected version, a description, and steps to reproduce. If the
issue involves a model file, include its checksum rather than the file.

This is a small volunteer project, so response times are best effort. There
is no bug bounty.

## Scope

The gateway is a local service:

- It binds to `127.0.0.1` by default.
- It has no authentication or authorization.
- It processes audio in memory and does not log audio content.
- It reads model files and does not need write access to the repository.

The main deployment risk is exposing the listener to a network without an
authenticated proxy. Reports about that configuration are treated as
documentation and hardening issues, not as a bypass of a security boundary.

Useful reports include:

- memory corruption or denial of service caused by crafted WebSocket input;
- a path traversal or file read/write caused by environment variables or
  model paths;
- model loading code that executes untrusted content from a model file;
- privilege or sandbox escape from the provided systemd unit;
- a dependency vulnerability that is reachable through the gateway.

## Hardening

- Keep the service on loopback.
- Run it as an unprivileged user.
- Keep the provided systemd sandbox options.
- Download models only from the official release and verify `SHA256SUMS`.
- Treat model files, audio and transcripts as sensitive local data.
