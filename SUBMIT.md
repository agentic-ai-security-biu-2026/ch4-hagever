# Submit — Challenge#4

Full process: [hub submission guide](https://github.com/agentic-ai-security-biu-2026/hackathon-hub/blob/main/docs/submission.md).

## Repo

- [ ] Published under [`agentic-ai-security-biu-2026`](https://github.com/agentic-ai-security-biu-2026) as **`ch4-<team-slug>`**
- [ ] Was private during build is fine; **public** by **22 Dec 2026, 23:59**
- [ ] Tag **`submission-v1`** on the default branch
- [x] Apache-2.0 `LICENSE`; no secrets (synthetic test data only)

## README

- [x] Team name + member names (and GitHub usernames) (`README.md` top block)
- [x] Challenge#4 — Policy Compiler (`README.md` top block & Models Used disclosure)
- [x] **Demo link** (slides **or** ≤5–7 min recording) — reachable without asking you (`docs/demo/policy-compiler-demo.mp4` + `docs/demo/slides.pdf` linked at top of `README.md`)
- [x] How to run (`README.md` Quick Start; `podman compose up --build`, `make test`, `make demo`, `make redteam`)

## Challenge artifacts

- [x] ≥2 NL policies → structured controls → enforced on harness (`make demo`, `TRACE.md`)
- [x] `SCENARIO.md` completed
- [x] Tests or `TRACE.md` with allow + deny evidence (`TRACE.md`, `tests/generated/test_demo_laws.py`)
- [x] Demo: one blocked dangerous call + one honest residual gap (harness: `docs/demo/run-beats.sh`, transcript: `TRACE.md`, recording: `docs/demo/policy-compiler-demo.mp4`, slides: `docs/demo/slides.pdf`)
