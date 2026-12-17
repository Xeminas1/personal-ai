# XemAi project state — public-safe handoff index

**Snapshot checked:** 2026-11-08 (UTC). This page is a **manual checkpoint, not a live GitHub API feed**. Before taking action, compare it with the actual latest `main` SHA, `app/version.py`, the manifest, open issues/draft PRs and recent CI, following [HANDOFF_PROTOCOL.md](HANDOFF_PROTOCOL.md). Newer verified GitHub changes take precedence over this snapshot.

## 2026-11-08 — v0.9.59, v0.9.60 and v0.9.61 (Claude session)

- **v0.9.59** ([PR #86](https://github.com/Xeminas1/personal-ai/pull/86)) shipped the already-merged #80, #84 and #85. Frozen `release-v0.9.59` = `6871da8e93b62ada25d949811e0a69bc495d715b`; merged `main` tree `63393ff11ecc7cafdc789e8168943c190786547c` equals the frozen tree. Adds `build_release_manifest.py` (developer tool) so manifest hashes are computed from disk.
- **v0.9.60** ([PR #87](https://github.com/Xeminas1/personal-ai/pull/87)) fixed the inaudible reply chime (peak 0.035 at 523/659 Hz → 0.25 at 880/1175 Hz, preview on toggle-on). Frozen `release-v0.9.60` = `0a60cdd6e6751b11e83476da732d88e7f0a1b414`; `main` tree `b7263f902d5e01ebef73fb4cb1fb8c720fa8a6c6` equals it. Real-Chromium sound tests now run in `reliability-regressions.yml`.
- **v0.9.61** ([PR #88](https://github.com/Xeminas1/personal-ai/pull/88), issue #61): owner-approved weight training — see [WEIGHT_TRAINING.md](WEIGHT_TRAINING.md). CI-verified with real CPU training of tiny Qwen3.5 models; **not yet verified on the owner's RTX 5080 / Ollama**.
- **v0.9.62**: the PC worker restarts itself onto updated files (owner hit "Unknown worker endpoint" on `weights setup` because the worker kept old code in memory after v0.9.61 installed). Real end-to-end restart verified on Linux with a throwaway copy. Workers older than v0.9.62 need one PC restart to load it.
- **v0.9.63**: owner's live chat showed replies about scenarios never mentioned. Cause: `lesson_context` injected the two newest approved conversation lessons into every ordinary turn; lessons now need ≥2 shared content words and are fenced as not-the-conversation; self-update questions/pronoun follow-ups route to release notes. Regression: `test_conversation_context_leak.py` (fails on old code).
- **v0.9.64**: model scoreboard (`app/scoreboard.py`, `app/scoreboard_tasks.py`) — 42 invented, auto-graded tasks; plain vs XemAi-prompt condition; candidate list researched Nov 2026. Step 1–2 of the owner's plan (independent assistant with search and coding). Note: host/worker model routing is still Qwen-only; switching XemAi to a non-Qwen winner needs a separate change.
- **v0.9.65** (2026-12-07): owner's chat showed XemAi (laptop qwen3:1.7b) denying weight training. Cause: stale self-description (prompts.py rule 34, self_knowledge limits) from before v0.9.61. Fixed text + application-answered training questions (`weight_training.asks_about_training`). First scoreboard (owner's PC, 2026-11-14): qwen3:30b 96.7, qwen3:8b 96.3 (99.6 tok/s), ministral-3:14b 96.2, qwen3.5:9b-q8_0 93.7 with XemAi prompt / 86.7 plain; suite is near ceiling on conversation/instructions and needs harder tasks.
- **v0.9.66** (2026-12-07): owner's PC (Ollama 0.40.21) rejected every worker chat with HTTP 400 — runner `n_ctx = 4096` (server.log) vs XemAi's ~3.4k-token system prompt + memories/tools/history; host fell back to laptop qwen3:1.7b. Fix: `llm.CONTEXT_TOKENS = 16384` on every chat call, worker fills it for older hosts and logs Ollama errors (debug). Owner approved PC default qwen3:8b (`worker_server.EVERYDAY_PREFERENCE`); owner choice via `scoreboard [laptop] use <model>` (`app/model_choice.py`, data/everyday_model.json). Scoreboard: 56 tasks, plain+XemAi for every model, laptop scoring.
- **v0.9.67** (2026-12-11): owner's search failed — Ollama cloud web search refused the account (subscription). `app/open_search.py`: keyless reputable sources (Wikipedia, GOV.UK, PubMed, arXiv, Crossref, Stack Overflow, GitHub) chosen by query, parallel, failure-isolated; default `search_provider: open`. Parsers built from documented formats with synthetic fixtures — **not live-tested** (cloud and device shells block these hosts); first real searches log `Open search | sources=… results=… failed=…` on the host. Next: SearXNG on the PC for general web.
- **v0.9.68** (2026-12-11): after v0.9.67 the owner's chat still claimed a subscription problem — the model repeated its earlier failure replies without calling search, and `/webtest` existed only in `main.py`'s desktop CLI. `app/search_retry.py` (app-handled `/webtest` and demo; retry phrases force research on the earlier question), prompt rule 33b. Fixed `test_teacher_review.py`, broken since v0.9.67 because "no Ollama key" no longer disables research.
- **v0.9.69** (2026-12-11): first live search confirmed working on the owner's laptop (`/webtest`), but results were poor (whole-sentence queries, GOV.UK fallback). Keyword queries, UK-only GOV.UK, relevance filter/ordering. Fixed the last stale "weights are not trained" text (`self_knowledge` learning answer).
- **v0.9.70** (2026-12-11): owner approved a sandboxed build workspace (plan step 4). `app/code_runner.py`: separate `python -I` process, PEP 578 audit hook (workspace-only writes; reads limited to workspace + Python's own module path; blocks network, process creation, ctypes/winreg, input), time limit, output cap. Tools `run_python`, `run_tests`; build turns get 14 tool rounds and a write-run-fix instruction. Escape-attempt tests in `test_code_runner.py`. Not a security boundary against malicious code (documented).
- **v0.9.71** (2026-12-11): owner test showed qwen3:8b describing code without calling tools. `gui_backend._build_answer` + `code_runner.RunRecorder/run_reply_code`: retry once, then app-run the reply's code and append real results; sub-folder imports fixed.
- **v0.9.72** (2026-12-17, issue #100, PR #101): owner approved `gpt-oss:20b` for build requests after a coding comparison (XemAi v0.9.71 and the omp harness, each with qwen3:8b and gpt-oss:20b; ten invented jobs, hidden tests, two tries: 7/20, 12/20, 7/20, 15/20). `app/coding_model.py` (per-build switch, PC reports `coding_model` in health, worker accepts only that non-Qwen model), `app/workspace_files.py` (search, exact edits, line reads, wipe guard), garbled tool-call retry, closing answer at 30 steps, real run results and side-effect notes. Rerun before release (commit `2806c37`): 16/20 on the same jobs, 12/12 on six unseen ones (v0.9.71: 5/12 qwen3:8b, 7/12 gpt-oss:20b). `near_line`, lost-function and wide-change notes were added after that rerun: unit-tested, **not yet measured with a real model**.
- Each release: Windows/Linux CI on the exact head, `verify_release_manifest.py` over HTTPS, and an updater dry-run on a throwaway previous-version copy with synthetic data/logs/config left byte-identical. Installation on the owner's machines is not observable from GitHub.

## 2026-10-13 — specialist agents phase 1 merged, not released

[PR #71](https://github.com/Xeminas1/personal-ai/pull/71) merged to `main` as **`ca212ad4fe3c35c8e1a96c62557adbca0cdc2879`** after the final PR source head `f6c790ce4151eed63849858cf7cac5665acd64be` passed the dedicated [specialist tests](https://github.com/Xeminas1/personal-ai/actions/runs/38327764770) and full [Windows/Linux developer-mode regressions](https://github.com/Xeminas1/personal-ai/actions/runs/38327764802). The old five-team catalog assertion was revised to preserve its original team identities while accepting additional approved teams.

Source now contains three **explicitly invoked, read-only** teams: Conversation Specialist, Task Execution Planner and Performance Optimiser, each with three bounded model prompt roles. **Only phase 1** (catalog, routing, role guidance and synthetic tests) is merged. These do **not** autonomously execute tasks, keep durable task checkpoints, collect performance telemetry or establish measured conversational improvements. Phase 2 (owner-controlled task state, performance instrumentation, held-out evaluation and runtime validation) remains tracked in [issue #70](https://github.com/Xeminas1/personal-ai/issues/70).

**No new app version or updater release followed the source merge.** `app/version.py` and `update_manifest.json` still report **v0.9.57**, and the prior release-history safety block remains binding. GitHub does not establish that a computer is running the new teams; do not claim installed availability or bypass the release restriction. The separate conversational evaluation [PR #69](https://github.com/Xeminas1/personal-ai/pull/69) remains an independent unreleased test-only branch.

## 2026-10-28 — v0.9.58 released (merged work since v0.9.57)

[PR #81](https://github.com/Xeminas1/personal-ai/pull/81) merged to `main` as **`5bb1c19182f3585f0ffd35ece2fc9ce54e80d81f`**. Frozen release branch `release-v0.9.58` is at `1f1856dd33a584cade0b770f7a07420f420801ec`; its Git **tree** equals merged `main`'s (`0ed06135dbdc23907cf002f63bf99b41fdccfed7`). Scope: only changes already merged since v0.9.57 (#68, #71, #74, #75, #69, #79). Draft PRs #62, #64, #65 and #80 are **not** included.

**Verified on the exact release head:** Windows/Linux developer-mode regression and specialist-agent regression passed; the manifest workflow passed when run on demand; `verify_release_manifest.py` downloaded and hash-checked all **170** pinned assets over HTTPS. A real updater run on a throwaway v0.9.57 copy (synthetic data/logs/config) upgraded to 0.9.58, matched every manifest hash, left `data/`, `logs/` and `config.json` byte-identical, and wrote a rollback backup. `main`'s manifest now offers 0.9.58 to a v0.9.57 client.

**Not verified:** installation on the owner's laptop or desktop (check the host-reported version), a live-model check of the new behaviour, and the Windows runtime of the updater. `test_auto_updates.py` (3 failures) and `test_reply_http.py` (1 error) fail on unmodified `main` and are not run by any workflow; they predate this release and need separate triage.

**Release-history restriction:** the write to `app/self_knowledge.py` that an earlier tool refused (see issue #76) was made in this release (PR #81) and **was not refused**. No workaround was used. This is one observation, not an explanation of the earlier refusal.

## Last verified released XemAi application

| Field | Verified snapshot |
| --- | --- |
| Published XemAi app version | **v0.9.58** |
| `main` merge SHA at v0.9.58 release | `5bb1c19182f3585f0ffd35ece2fc9ce54e80d81f` (v0.9.57: `775863bea3a7eba8dac494d81e39a75c6b7ba9e1`) |
| Frozen release `release-v0.9.58` SHA | `1f1856dd33a584cade0b770f7a07420f420801ec` (v0.9.57: `621b7205df892833b311f3d833ade2a240565190`) |
| Release/merge relationship | Matching repository **tree** verified for those commits after **PR #63** merge |
| Release PR | [#63 — Owner-reviewed private bridge correction export](https://github.com/Xeminas1/personal-ai/pull/63) |
| Latest verified release manifest | v0.9.58, **170 SHA-256 pinned assets** |
| Release CI at final tested source head | Windows/Linux regressions and full manifest verification **passed** at frozen head |
| Installed version on an owner's computer | **Unknown from GitHub alone** |

The code repository's newer **documentation-only** commits are not necessarily new app releases; the authoritative installed app version is the running host's report. GitHub merges cannot verify automatic installation on the laptop/PC.

## 2026-10-12 — v0.9.57 private bridge corrections released

**Observed GitHub release:** Narrow PR #63 merged as `775863bea3a7eba8dac494d81e39a75c6b7ba9e1`. Frozen release ref `release-v0.9.57` points to `621b7205df892833b311f3d833ade2a240565190`, and the merge and release have **matching Git trees** (`9b3ffbc1a21c2039e0bbfaafe97d8727694eb9b9`). Exact release-head Windows/Linux app regression [passed](https://github.com/Xeminas1/personal-ai/actions/runs/38304215857), as did the full 164 HTTPS/SHA-256 asset [verification](https://github.com/Xeminas1/personal-ai/actions/runs/38304215866).

Manual user commands `bridge weight status`, `bridge weight draft N: CORRECTED ANSWER`, `bridge weight approve N CODE`, `bridge weight revoke N` and `bridge weight export` allow the owner to review and export separately opted-in local bridge candidates. They do **not** automatically pull conversations, contact GitHub, access other chats, move files to the separate GPU PC, train models or deploy adapters. The feature's installed-host acceptance and whether `bridge learning on` has archived any candidate remain **unknown** to GitHub. Model-weight learning remains planned/experimentally proven only for a distinct fictional 4B smoke run. No live 9B model weights changed.

Broader experimental training PR [#62](https://github.com/Xeminas1/personal-ai/pull/62) is **still draft/unmerged**, and based on the older main; reconcile the now-shipped manual bridge review commands before merging it, and separately validate a memory-compatible 9B training method.

## 2026-10-12 — Bridge learning development, direct private GitHub access and truthful handoff

**Public-safe full handoff:** [BRIDGE_WEIGHT_TRAINING_HANDOFF.md](BRIDGE_WEIGHT_TRAINING_HANDOFF.md). Public [issue #61](https://github.com/Xeminas1/personal-ai/issues/61) and its newest checkpoints remain the live tracker. **v0.9.57 is still the only verified released app**; documentation-only GitHub updates do not alter the installed application.

- The user has demonstrated on the running app that private bridge learning collection and the `bridge weight` commands are functional, including explicit approval of an individual owner-reviewed SFT correction. This does **not** establish independent accuracy, exported dataset, gradient training or any 9B model improvement.
- Existing bridge question excerpts can exceed the v0.9.57 review limit and be incomplete. [Draft PR #64](https://github.com/Xeminas1/personal-ai/pull/64) adds explicit **owner-written, complete question + corrected answer** replacement rather than reconstructing missing text. Last code-head `466a3670243d34635853908c2720ca88da2e5ade` passed [Windows/Linux app CI](https://github.com/Xeminas1/personal-ai/actions/runs/38307704518), but #64 **is not merged or released**. New release-history maintenance hit a tool safety block; do not circumvent it, and do not tell the user the new `bridge weight rewrite` command is installed.
- A directly connected GitHub assistant can read/reply in the separately authorised **private** XemAi dialogue, removing the need to manually relay every conversational turn. A separate private proposal staging issue exists with unverified, unapproved example suggestions; it does **not** feed the local training archive automatically. [Draft PR #65](https://github.com/Xeminas1/personal-ai/pull/65) contains incomplete untested opt-in proposal inbox research stacked on #64. Its background integration and further hardening were blocked by safety checks. **No release or automated import**.
- [Draft PR #62](https://github.com/Xeminas1/personal-ai/pull/62) contains offline owner-gated training infrastructure. A **separate Qwen3.5 4B LoRA synthetic pilot** demonstrably changed adapter tensors and lowered NLL on four tiny fictional holdout cases, not on owner's private dialogue or the live 9B model. 9B BF16 LoRA requires more memory than the owner's known 16 GiB GPU under the published reference estimate; a compatible 9B technique is not yet validated.
- Never conflate hourly ChatGPT private-issue replies, owner-reviewed *local candidates*, owner-approved training **data**, successful **4B** pilot, and actual production **9B** model-weight changes. None of these transitions occurs automatically.
- Changes to private access, autonomous data sharing, approvals or model weights require specific owner permission. Tool safety blocks are binding; no alternative method may be used to bypass them.

## Pending / unfinished work

| ID | Item | State at snapshot | What remains |
| --- | --- | --- | --- |
| [Issue #61](https://github.com/Xeminas1/personal-ai/issues/61) | Owner-controlled bridge → Qwen weight training | **Open; split drafts #62/#64/#65** | Resolve release/inbox safety blockers; test and separately authorise private example import and actual 9B training. Current app stays v0.9.57. |
| [Draft PR #64](https://github.com/Xeminas1/personal-ai/pull/64) | Owner-written complete questions for clipped archive entries | **Draft; Windows/Linux code tests passed, release blocked** | Authoritative version history write blocked. No v0.9.58 manifest or installed upgrade. |
| [Draft PR #65](https://github.com/Xeminas1/personal-ai/pull/65) | Private correction proposal inbox research | **Draft, incomplete and untested** | Needs permitted security/design review, approval gates and exact-head CI; do not deploy or bypass blocked integration. |
| [Issue #54](https://github.com/Xeminas1/personal-ai/issues/54) | Repair private bridge response-size failure with safe comment pagination | **Closed; shipped v0.9.56** | Confirm installed host successfully polls and posts to the existing private issue |

**Issue #54 is fixed in published v0.9.56.** Frozen-source regression and manifest checks passed and match the merged release tree. A real host acceptance check is still needed to confirm XemAi's running version, private issue polling and whether it replies; installed-host state cannot be inferred from GitHub.

### Cross-session collaboration itself

The following tracked repository documents describe how ChatGPT/Codex can resume interrupted work:

- [`AGENTS.md`](../AGENTS.md) — first-read instructions and resume prompt;
- [`docs/AI_COLLABORATION_RULES.md`](AI_COLLABORATION_RULES.md) — owner preferences, delegated routine update permission, protected actions and privacy;
- [`docs/HANDOFF_PROTOCOL.md`](HANDOFF_PROTOCOL.md) — draft PR/checkpoint mechanism and exact handoff template;
- [`.github/ISSUE_TEMPLATE/development-work.md`](../.github/ISSUE_TEMPLATE/development-work.md) — new-task issue template.

These are **shared instructions, not software that transparently migrates chat context**. Both assistants must read the latest connected GitHub state each time; a session unable to access GitHub must say so.

## Long-running XemAi priorities (goals, not shipped claims)

- **Natural conversation:** correct latest user intent, reference resolution, warmth/humour, useful next steps; avoid endless meta-analysis. Use existing `conversation test` evaluation and fresh held-out examples, not coached bridge messages alone.
- **Honesty and evidence:** truth and calibrated uncertainty over agreement; reproducible coding and research results.
- **Durable learning:** separate app prompts, memory, approved lessons, owner-reviewed SFT datasets and actual neural-weight updates. A tiny **separate 4B** LoRA pilot completed, but bridge-derived 4B/9B training has not been demonstrated and live 9B weights remain unchanged. Feedback scores alone cannot update weights.
- **Private dialogue:** owner-enabled private XemAi ↔ ChatGPT discussion, adaptive by actual model/compute, with scored feedback and an independent scheduled ChatGPT check. No private issue data is published in this repository.
- **Data preservation:** chats, memory, models, saved settings, pairing and unrelated projects must survive routine updates.
- **Separate project:** XemTV source, device deployments and unfinished Codex builds are outside this repository's automatic update authority.

## Working method / how to pick up the next task

Open [GitHub PRs](https://github.com/Xeminas1/personal-ai/pulls?q=is%3Aopen) and [GitHub issues](https://github.com/Xeminas1/personal-ai/issues?q=is%3Aopen). Follow the latest meaningful linked issue/PR checkpoint before creating a branch. The owner may direct work to a particular task, in which case that instruction takes priority within existing safety limits.

**After significant progress** update the issue/PR checkpoint with exact SHAs, completed changes, unrun/passed/failed checks and a concrete next operation. **After publishing a release** refresh this page's verified version and pointers. Do not overwrite a more recent Codex checkpoint with outdated ChatGPT context.

## Privacy note

This page is intentionally free of personal chats, private bridge message IDs/content, credentials, local machine paths, host access details, private test datasets and unpublished XemTV state. Use private approved channels for sensitive evidence; use synthetic public fixtures in code and tests.
