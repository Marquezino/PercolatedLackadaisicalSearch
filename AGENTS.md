# AGENTS.md

- `agent-spec.md` is the contract. Read it before any work; it is self-contained and overrides guesses. If it does not answer something, ask — do not decide.
- At the start of every session, read the "Open decisions" list at the top of `roadmap.md` and report any item past its date before doing anything else.
- Work the lowest-numbered open task in Section 5 (S1 → S2 → S3), one task per session. If a task is blocked, report that; do not skip ahead.
- Every task, in order: state the approach and the files it will touch, then wait for my reply; write the Section 7 checks as failing tests first; then the code; finish with `make test` green and the artifact in `out/`; append a block to `progress.md`; stop.
- `make test` runs the Section 7 checks (`tests/`). `make t1`, `make f1`, `make f2`, `make f5` build one artifact each into `out/`; `make all` builds all four.
- Layout is fixed by Section 9: model and engines in `src/`, one runnable script per task in `scripts/`, one script per artifact in `figures/`. Computing and drawing stay separate programs.
- `verification-code/` is the independent reference implementation. Read it and adapt from it; never edit it. Fix things in `src/`.
- `pubrepo/` is a read-only clone of the published repository, used by check C4 only. Untracked.
- Produce nothing outside the artifact register in Section 2: T1, F1, F2, F5. F3 and T4 are deferred — do not build them. If a register entry turns out to be impossible, stop and report it; do not substitute something else.
- Tables and figures are generated, never typed, and each writes its provenance sidecar to `out/`. Raw data in `data/raw/` is never edited by hand.
- `roadmap.md` and `progress.md` are untracked and private: never commit them, never quote them in commit messages or in code comments.
- `matplotlib` defaults only. No styling beyond units, labels and scale.
- If you have the Superpowers plugin: use only `test-driven-development`, `verification-before-completion` and `systematic-debugging`, and only where they agree with this file. Never use `brainstorming`, `writing-plans`, `executing-plans`, `subagent-driven-development`, `dispatching-parallel-agents`, `using-git-worktrees` or `finishing-a-development-branch`; no `docs/superpowers/` files. This file wins any conflict.
