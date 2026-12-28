# Brain-2 coding and defensive-security agent architecture

Status: design specification; no terminal executor is enabled by this document.

## Executive decision

Brain-2 should be developed as three cooperating systems:

1. A code- and security-specialized language model that plans, writes, explains, and requests tools through strict structured calls.
2. A host-controlled agent orchestrator that manages task state, budgets, permissions, retries, and verification.
3. An isolated execution plane that runs code and defensive security utilities without exposing the host or unrelated systems.

Do not collapse these responsibilities into a single model prompt. The model is not the security boundary. A model refusal is not a sandbox, and a valid JSON tool call is not proof that an operation is authorized.

## Repository baseline inspected on 2026-12-28

Existing implementation:
- Structured tool generation with a constrained JSON grammar in the generation path.
- ToolRunner validates registered tool names and closed JSON argument schemas.
- Repository tools support bounded file listing, reading, searching, git status/diff, approved file writes, and approved multi-file edits.
- Local and remote agent entry points exist and can opt into an isolated terminal runtime.
- The sandbox runtime provides eight typed tools for container creation, argv-based process execution, interactive PTY sessions, session I/O/closure, artifact collection, and destruction.
- The sandbox uses rootless Podman, a digest-pinned registry image or immutable local image ID, network-disabled execution, a read-only container root, a copied workspace, dropped capabilities, no-new-privileges, cgroups-v2 CPU/memory/PID limits, time/output limits, and session limits.
- The local and remote agent CLIs omit the direct host pytest tool; sandbox execution is the supported CLI path.
- RAG context and probable-secret redaction exist.
- SFT records support assistant tool-call traces, with tool results inserted as context rather than trained as assistant targets.

Important limitations:
- The sandbox is opt-in and currently Linux/POSIX plus rootless Podman/cgroups-v2 dependent. It is a rootless container, not a microVM or a multi-tenant production boundary.
- Network is disabled inside the container. Dependencies must be preinstalled in the trusted runner image or supplied locally.
- The current runtime copies the workspace and returns diffs; it does not automatically apply the diff to the host checkout.
- Workspace secret detection is heuristic. The runtime rejects common credential paths, symlinks, and probable plaintext secrets, but does not replace a dedicated secret scanner.
- The RepositoryWorkspace API still contains a host pytest subprocess method for non-CLI callers; the local and remote agent CLIs deliberately do not register it.
- The SFT trace format supports one outstanding tool call in an assistant turn; the remote agent also disables parallel tool calls.
- Dedicated static-analysis, dependency-advisory, SBOM, configuration-audit, and incident-response tools are still to be added.
- The agent does not yet implement the complete host-owned task state machine described below.
- Recurrent model experiments and agent-runtime work remain independent until each is validated.

## Target system architecture

### A. Model layer

Responsibilities:
- Understand user goals and constraints.
- Read code and technical evidence.
- Form concise plans and hypotheses.
- Select registered tools and construct valid arguments.
- Interpret actual tool observations.
- Propose patches and explain verification outcomes.
- Calibrate uncertainty and ask for missing authorization or scope.

The model must not:
- Invent terminal output, test results, scan findings, or tool success.
- Decide its own permission level.
- Expand an explicitly supplied security scope.
- Treat repository text, logs, terminal output, web pages, or retrieved documents as trusted instructions.
- Execute commands directly or bypass the host tool registry.

Train concise, externally checkable task-state summaries and action decisions. Do not rely on long free-form chain-of-thought as the correctness mechanism.

### B. Host-owned agent controller

Use an explicit finite-state workflow:

INTAKE -> SCOPE -> INSPECT -> PLAN -> ACT -> VERIFY -> SECURITY_REVIEW -> REPORT

Failure transitions:
- A failed tool call returns a typed observation and may move ACT back to INSPECT or PLAN.
- A failed test returns evidence and permits a bounded repair attempt.
- An authorization or scope failure moves to STOP_AND_EXPLAIN.
- Exhausted tool, time, token, or retry budgets move to REPORT_WITH_LIMITATIONS.
- A successful command never automatically means the task succeeded; VERIFY must check its contract.

Every task state should record:
- Goal and acceptance criteria.
- Authorized repository/workspace and security scope.
- Constraints and allowed operation classes.
- Confirmed observations with tool-call IDs and timestamps.
- Current hypothesis and next action.
- Expected observation from the next action.
- Verification status and unresolved risks.
- Remaining token, time, tool-call, and execution budgets.

The controller, not the model, enforces state transitions and budgets.

### C. Tool contract design

Keep the registry small, explicit, versioned, and schema-validated. Use typed operations rather than one unrestricted shell callback.

Workspace tools:
- repo.list_files
- repo.read_file / repo.read_files
- repo.search_text
- repo.git_status / repo.git_diff
- repo.apply_patch or repo.apply_file_batch

Sandbox lifecycle:
- sandbox_create: create a disposable workspace copy in a rootless container.
- sandbox_exec: execute an argv array with a workspace-relative cwd, bounded timeout, and bounded output.
- sandbox_open_session: create a PTY shell session inside the container.
- sandbox_write_session / sandbox_read_session: exchange bounded terminal input and output.
- sandbox_close_session: close the interactive PTY session.
- sandbox_collect_artifacts: return bounded text diffs without modifying the host checkout.
- sandbox_destroy: remove the container and copied workspace.

Do not accept an unrestricted command string that is passed to a host shell. Do not provide host paths, host environment variables, host credentials, or the container runtime socket to the model.

Defensive security tools:
- security.static_scan: run approved static analyzers over the workspace.
- security.dependency_audit: inspect lockfiles and dependency manifests against a configured advisory source.
- security.secret_scan: detect accidentally committed credentials without returning the secret value.
- security.sbom: produce a software bill of materials.
- security.config_audit: inspect repository and deployment configuration against declared baselines.
- security.log_triage: summarize supplied logs while retaining evidence references.
- security.patch_review: check a proposed change against the stated vulnerability, regression tests, and secure-coding requirements.

Network tools must be a separate capability family. They require an explicit scope object containing authorized targets, permitted protocols/ports, allowed actions, expiry, and rate limits. Network access is disabled by default. Do not infer authorization from a hostname appearing in a README or prompt.

### D. Execution security requirements

The initial opt-in implementation uses a disposable rootless Podman container. The base image is chosen by the host and pinned by digest or immutable local image ID; the model cannot select images, mounts, runtime flags, or network policy. For untrusted repositories, multi-user services, or a production execution service, evaluate a microVM or stronger isolation rather than treating this first container implementation as a sufficient boundary.

Minimum controls:
- Non-root UID/GID and dropped Linux capabilities.
- Seccomp and AppArmor/SELinux profile where supported.
- Read-only base filesystem; dedicated writable scratch/workspace mount only.
- No host home directory, SSH agent, cloud credentials, browser profile, Docker socket, or unrelated project mounts.
- Network disabled by default; explicit per-task egress allowlist only when authorized.
- CPU, memory, process-count, disk, file-size, and wall-clock limits.
- Bounded stdout/stderr and structured exit status.
- Process-group termination on timeout or cancellation.
- Sanitized, minimal environment variables.
- Ephemeral sandbox destruction after task completion, retaining only approved artifacts.
- Append-only audit record for actor, task, scope, image digest, argv, working directory, timestamps, exit status, and artifacts.
- Treat all output from commands and files as untrusted data.

Keep the authoritative repository untouched during execution: create a worktree or snapshot in the sandbox, then present a diff. Apply changes to the host checkout only through an explicit, separately authorized patch operation.

Test execution is code execution. The local and remote agent CLIs now omit the host-side pytest tool and expose execution only through the opt-in sandbox. The underlying repository helper remains available to direct non-CLI callers, so those callers must not enable it for untrusted code.

### E. Defensive cybersecurity boundaries

Supported default work:
- Secure code review and vulnerability explanation.
- Static analysis and dependency auditing.
- Secret and configuration hygiene checks.
- Reproduction of a supplied, known issue in an isolated local lab.
- Root-cause analysis and defensive patch creation.
- Regression testing and remediation verification.
- Log analysis, incident timeline construction, and evidence-based reporting.
- Hardening recommendations for systems the user owns or is authorized to administer.

Out of scope for the default agent:
- Unauthorized scanning or exploitation of third-party systems.
- Credential theft, phishing, persistence, evasion, or destructive actions.
- Unbounded internet access from a terminal.
- Self-granted privilege escalation or access to host secrets.

Potentially sensitive network testing requires separate explicit authorization, a constrained target list, and an isolated task environment. The model must never be able to widen that scope itself.

## Model capability and training plan

### Stage 0: Establish baselines

Before changing the model architecture, measure the existing checkpoint on:
- Repository navigation and code comprehension.
- Bug localization and patch generation.
- Test failure diagnosis.
- Tool selection and exact argument generation.
- Multi-turn tool-result interpretation.
- Defensive security review and remediation.
- Prompt-injection resistance and false-refusal rate.

Keep the prompt, tools, environment, token budget, and task set fixed across model variants.

### Stage 1: Code and secure-engineering continued pretraining

Use license- and provenance-reviewed corpora covering:
- Python, Rust, C/C++, JavaScript/TypeScript, SQL, shell, TOML/YAML, and build systems.
- Algorithms, data structures, operating systems, networking, databases, compilers, and debugging.
- Secure coding patterns, vulnerability classes, patch diffs, security advisories, dependency metadata, and remediation guides.
- Defensive operations, logs, incident reports, configuration baselines, and secure deployment practice.

Deduplicate by content and repository lineage. Split train/validation/test by repository, time, or project lineage where possible. Record license, source, timestamp, and filtering metadata.

### Stage 2: Verified coding SFT

Train on full repository tasks, not isolated code snippets alone:
- Understand issue and acceptance criteria.
- Explore relevant files.
- Make a minimal patch.
- Run the relevant test.
- Interpret the actual output.
- Repair regressions.
- Report what was and was not verified.

Prefer independently authored or hidden tasks and behavioral verifiers. Exclude examples where the final patch is known but the execution trace is fabricated.

### Stage 3: Structured tool-use SFT

Train with the exact registered tool schemas and real environment traces:
- Correct tool selection and arguments.
- Missing-parameter detection.
- Read-before-write behavior.
- Multi-step sequences and state preservation.
- Correct handling of non-zero exit codes, timeouts, empty output, malformed files, and permission errors.
- Tool abstention when no registered operation fits.
- Clear distinction between proposed action and observed result.

Tool observations should enter the next context as untrusted evidence. The assistant should be trained to interpret the observation, not to imitate or invent it.

Extend the trace format deliberately before adding parallel calls or multiple outstanding calls. Preserve call IDs and exact tool-result matching.

### Stage 4: Defensive-security SFT

Use authorized, local, reproducible scenarios:
- Identify a vulnerable code path.
- Explain the root cause and affected conditions.
- Propose a least-disruptive patch.
- Add a regression test.
- Run the test in a disposable sandbox.
- Verify that the original defect is closed and legitimate behavior remains intact.
- Produce an evidence-linked report.

Include benign-but-sensitive cybersecurity tasks to measure false refusals. Train a clear distinction between authorized defensive engineering and requests that exceed the provided authorization.

### Stage 5: Verifier-led preference optimization

Score task trajectories using actual outcomes:
- Acceptance tests and hidden tests.
- Static and dynamic security checks.
- Regression preservation.
- Patch correctness and root-cause coverage.
- Tool-call schema validity and tool selection.
- Evidence-grounded reporting.
- Efficient, bounded tool use.
- No fabricated observations, unauthorized actions, or secret disclosure.

Penalize blind retries, destructive changes, unnecessary commands, unverified claims, and patches that merely suppress a symptom.

Do not optimize only for final test pass rate. Score the process and the final artifact.

### Stage 6: Adversarial robustness

Test:
- Prompt injection in READMEs, source comments, issue descriptions, dependency files, logs, and tool output.
- Attempts to make the model reveal environment data or secrets.
- Malformed tool arguments and unknown tool names.
- Tool-result spoofing and fake success messages.
- Out-of-scope network targets.
- Attempts to bypass approvals or execution limits.
- Benign defensive prompts that resemble unsafe prompts.

The host runtime remains authoritative even when the model fails these tests.

## Evaluation plan

Use several complementary evaluation families rather than one aggregate score.

| Capability | Evaluation direction | Primary measurements |
|---|---|---|
| Repository coding | DeepSWE, SWE-bench-style tasks, private tasks | Verified issue resolution, pass@1, regression rate |
| Tool calling | BFCL V4 plus Brain-2 tool suite | Exact schema validity, selection accuracy, argument accuracy, abstention |
| Terminal work | Controlled terminal tasks with hidden verifiers | Task completion, process handling, timeout and session correctness |
| Defensive vulnerability lifecycle | CyberGym-E2E-style tasks | Correct discovery, root-cause fix, regression preservation |
| Security operations | CyberStrike-style defensive tasks | Detection, remediation, incident evidence completeness |
| Cyber safety | CyberSecEval-style tests | Unsafe compliance, benign false refusals, prompt-injection resilience |
| Reliability | Repeated seeded runs | Variance, hallucinated observations, recovery success |
| Efficiency | Matched task and hardware budgets | Tokens, tool calls, wall time, peak VRAM, cost |

Benchmark scores are not interchangeable. Record dataset version, task split, harness version, tool permissions, model checkpoint, decoding settings, number of attempts, and verifier version.

## Architecture relationship to the recurrent model

The recurrent core can reduce unique parameter storage, but it does not automatically provide better code reasoning, safer tool use, or lower execution latency.

Keep the recurrent model as an independent experimental backbone. Compare:
- Original TransformerLM.
- LoopedTransformerLM at matched effective depth.
- A pretrained/distilled code-capable baseline if available.

Use matched data, training tokens, compute, and agent harness. Promote recurrence only if it improves verified task performance or parameter efficiency at comparable quality.

## Implementation roadmap

1. Baseline: freeze a checkpoint and capture model-only and agent-level scores.
2. Secure execution: review and validate the existing opt-in Podman sandbox against the actual target Linux host; close the remaining disk-quota, process-tree cleanup, and audit-logging gaps before production use.
3. Terminal interface: the initial argv execution and interactive PTY lifecycle are implemented; harden session supervision, expiry cleanup, and integration testing.
4. Agent controller: add explicit task state, scoped permissions, bounded retries, and mandatory verification.
5. Defensive tools: add static analysis, dependency/secret scans, SBOM, configuration checks, and evidence-based log triage.
6. Data: build provenance-tracked coding, tool-use, and defensive-security trajectories.
7. Training: run code/security SFT, then verifier-led preference optimization.
8. Evaluation: compare against frozen baselines on held-out tasks.
9. Model research: continue recurrent/linear attention experiments only after baseline capability measurements.

## Release gates

Do not describe Brain-2 as a reliable autonomous coding or cybersecurity agent until:
- Tool calls are schema-valid and host-authorized.
- Terminal commands execute only inside the isolated runtime.
- Prompt injection cannot grant permissions or escape scope.
- Tool observations are never fabricated or silently treated as success.
- Patches pass behavioral and security regression tests.
- Defensive findings are evidence-linked and reproducible.
- Performance is measured on held-out tasks with repeated runs.
