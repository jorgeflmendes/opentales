# Security Policy

## Supported Versions

Security fixes are applied to the latest commit on the default branch. Older commits and local
model or vendor revisions are not maintained by this repository.

## Scope

This repository contains a local-first media-production engine that orchestrates offline models
and processes declarative timeline files. It is not designed to be deployed as a public-facing
web service or production API.

## Publication Boundary

To maintain a secure and clean repository, the following are strictly excluded from version control:

- Large generated audio binaries
- Machine learning model weights
- Proprietary assets
- Local system paths and operational credentials

## Reporting a Vulnerability

Use GitHub's private vulnerability reporting or a private repository security advisory when
available. Do not publish credentials, private media, weaponized payloads, or exploitable details
in a public issue. If private reporting is unavailable, open an issue containing only enough
information to request a private contact channel.

Because this is a local processing tool rather than a networked service, typical network attack
vectors (for example, SSRF and SQL injection) are out of scope unless they can be triggered by a
malicious `.ot` script processed locally.

Model files, retrieved metadata, `.ot` scripts, planner responses, archival media, and worker
job files must all be treated as untrusted input. Run workers without unnecessary privileges and
keep the planner endpoint bound to loopback.

The compiler confines local asset and voice-reference paths to the directory containing the `.ot`
file and verifies declared SHA-256 digests before lowering. The render pipeline rechecks voice and
media references before dispatching worker jobs. These controls do not make an untrusted script
safe to run with unnecessary filesystem or process privileges.
