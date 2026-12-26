# Security: Python Code Execution Sandbox

## Threat Model

ResearchPilot-Agent uses a Plan-and-Execute architecture where an LLM (Planner) generates sub-tasks and an Executor resolves them using tools — including the `execute_python` tool, which runs LLM-generated Python code.

**Primary threat**: The LLM can generate arbitrary Python code. If this code runs without isolation, it can:

- **Crash the application** (infinite loop, segfault, memory exhaustion)
- **Access secrets** (API keys in environment variables or `.env`)
- **Read/write the filesystem** (overwrite app code, read user data)
- **Make network requests** (exfiltrate data, connect to external services)
- **Spawn subprocesses** (execute arbitrary shell commands)
- **Interfere with Streamlit** (corrupt shared `sys.stdout`, break the event loop)

## Three-Tier Isolation Model

The sandbox provides defense-in-depth through three tiers of isolation. Each tier has different strength guarantees. **No single tier is relied upon as the sole security boundary.**

### Tier 1: Python-Level Controls (source-level restrictions)

These controls prevent dangerous code from reaching the Python interpreter:

| Control | Mechanism | Strength |
|---------|-----------|----------|
| **AST validation** | Parse code as AST; reject dunder, private (`_x`) and frame/code attributes, dangerous names, non-whitelisted imports | **Moderate** — sees syntax only, so it misses attributes named by strings inside library code; escapes were found in 2026-09, 2026-11 and 2026-12 |
| **String blocklist** | Pattern matching against known dangerous strings | **Moderate** — defense-in-depth; evadable by encoding |
| **Restricted builtins** | Limited `__builtins__` dict (no `getattr`, `setattr`, `hasattr`, `type`) | **Moderate** — enforced at runtime in worker |
| **Import allowlist** | `_controlled_import` only allows whitelisted modules and three named submodules | **Moderate** — runtime enforcement at import machinery level |
| **Proxy modules** | User code receives a proxy holding only a module's public, non-module names, never the real module | **Moderate** — hides `random._os`, `statistics.sys`; the exposed functions are still real Python objects |

**AST validation is the primary source-level restriction.** It operates on the parsed syntax tree, not raw text, so string concatenation, comments and variable naming do not hide an attribute access from it. It cannot see attribute access performed by library code on the user's behalf (see the 2026-12-26 audit), which is why the proxy modules remove such helpers. The regex blocklist is retained as defense-in-depth only.

**These are language-level filters, not a security boundary.** Python was not designed to confine code in-process, and an undiscovered escape should be assumed possible. An escape runs with the permissions of the user running the app.

### Tier 2: Process-Level Controls (execution isolation)

These controls isolate the execution environment:

| Control | Mechanism | Strength |
|---------|-----------|----------|
| **Subprocess isolation** | Separate PID, memory space, stdout | **Strong** |
| **Wall-clock timeout** | `subprocess.run(timeout=...)` + OS process kill | **Strong** |
| **Environment allowlist** | Only approved env vars passed to worker | **Strong** |
| **File descriptor closure** | `close_fds=True` in subprocess creation | **Strong** |
| **stdin isolation** | `stdin=subprocess.DEVNULL` | **Strong** |
| **Parent stability** | Crash/hang in child cannot kill parent | **Strong** |
| **Structured errors** | All failures return `SandboxResult`, never raise | **Strong** |

### Tier 3: OS-Level Controls (resource/system isolation)

These controls restrict the worker's use of system resources:

| Control | Mechanism | Availability |
|---------|-----------|--------------|
| **CPU time limit** | `resource.RLIMIT_CPU` (30 seconds) | **Linux only** |
| **Virtual memory limit** | `resource.RLIMIT_AS` (512 MB) | **Linux only** |
| **File size limit** | `resource.RLIMIT_FSIZE` (10 MB) | **Linux only** |
| **Core dump disabled** | `resource.RLIMIT_CORE` (0) | **Linux only** |

> **⚠️ Windows limitation**: OS-level resource limits are not available through Python's standard library on Windows. On Windows, the only resource control is the wall-clock timeout. Memory and CPU are not capped. This is a documented limitation, not a bug.

## Platform Differences

| Feature | Linux | Windows |
|---------|-------|---------|
| Subprocess isolation | ✅ Full | ✅ Full |
| Wall-clock timeout | ✅ SIGKILL | ✅ TerminateProcess |
| Resource limits (CPU/memory/file) | ✅ via `resource` module | ❌ Not available |
| `close_fds=True` | ✅ Closes all non-stdio FDs | ✅ No handle inheritance |
| Environment allowlist | ✅ Full | ✅ Full |
| AST validation | ✅ Full | ✅ Full |

## What Is NOT Guaranteed

> **Honest disclaimer**: A subprocess is NOT equivalent to a hardened container or VM sandbox.

The following are **NOT** provided by this implementation:

1. **Container/VM isolation**: The subprocess runs on the same host OS with the same user permissions. There is no Docker, gVisor, or Firecracker boundary.

2. **OS-level system call filtering**: There is no seccomp, AppArmor, or SELinux profile restricting syscalls.

3. **Network namespace isolation**: There is no network namespace or firewall. Network access is blocked by AST validation, import restrictions and proxy modules, not by the OS.

4. **Filesystem mount isolation**: The subprocess can see the entire filesystem accessible to the running user. Protection relies on AST validation and proxy modules keeping `open()` and filesystem modules out of reach.

5. **Memory/CPU limits on Windows**: On Windows, there are no resource limits beyond the wall-clock timeout. A subprocess could allocate excessive memory before timeout fires.

6. **Multi-tenant isolation**: This is designed for a single-user application. It does not provide isolation between multiple untrusted users.

## Execution Flow

```
┌──────────────────────────┐         ┌──────────────────────────┐
│   Main Process           │         │   Worker Subprocess      │
│   (Streamlit/LangGraph)  │         │   (_sandbox_worker.py)   │
│                          │         │                          │
│  1. Validate code length │         │  1. Read code from file  │
│  2. Check blocklist      │         │  2. Sanitize env vars    │
│  3. Validate AST         │         │  3. Apply resource limits│
│  4. Write temp file      │         │  4. Restrict builtins    │
│  5. Launch subprocess    │──file──►│  5. exec() in namespace  │
│  6. Enforce timeout      │         │  6. Capture stdout/err   │
│       │                  │         │  7. Output JSON result   │
│       ◄──────────────────│ stdout  │                          │
│  7. Parse JSON result    │         └──────────────────────────┘
│  8. Return SandboxResult │               killed on timeout
│  9. Delete temp file     │
└──────────────────────────┘
```

## Files Involved

| File | Purpose |
|------|---------|
| `src/sandbox.py` | `SandboxConfig`, `SandboxResult`, AST validation, `run_code_in_subprocess()` |
| `src/_sandbox_worker.py` | Worker script executed in the subprocess |
| `src/tools.py` | `execute_python` tool — calls `run_code_in_subprocess()` |

## Timeout and Resource Limits

All limits are defined in `src/sandbox.py` → `SandboxConfig`:

| Limit | Default | Enforcement |
|-------|---------|-------------|
| `max_execution_seconds` | 10 seconds | `subprocess.run(timeout=...)` — **OS-level kill** |
| `max_code_length` | 50,000 characters | Checked before subprocess launch |
| `max_output_length` | 10,000 characters | Truncated after execution |

Additional OS-level limits (Linux only, set in worker):

| Limit | Default | Enforcement |
|-------|---------|-------------|
| CPU time | 30 seconds | `resource.RLIMIT_CPU` |
| Virtual memory | 512 MB | `resource.RLIMIT_AS` |
| File creation size | 10 MB | `resource.RLIMIT_FSIZE` |
| Core dumps | Disabled | `resource.RLIMIT_CORE` |

## Security Audit Log

### Audit: 2026-12-26

Every finding below was reproduced with a harmless probe before the fix and is covered by a
regression test in `tests/test_sandbox_regressions.py`. Findings 1–5 reached the real `os` or `sys`
module, or a namespace holding them, which allows file, process and network access.

| # | Finding | Severity | Status |
|---|---------|----------|--------|
| 1 | Allowlisted modules expose the modules they import: `random._os`, `collections._sys`, `statistics.sys`, `json.codecs`, also through `from statistics import sys` | Critical | **Fixed**: imports return proxy modules without module-valued or private names; the AST check rejects `_`-prefixed attributes (except namedtuple's `_asdict`, `_replace`, `_make`, `_fields`, `_field_defaults`) |
| 2 | Generator frames: `gi_frame.f_back...f_globals` reached the worker's own globals | Critical | **Fixed**: frame, traceback and code attributes rejected |
| 3 | `functools.update_wrapper(..., updated=("__globals__",))`, also through `wraps(f).func`, merged a stdlib function's globals into user code; the attribute name is a string, so the AST check did not see it | Critical | **Fixed**: replaced with versions that accept only the wrapper and wrapped function |
| 4 | `functools.singledispatch(...).register` evaluates string annotations, which the AST check does not parse | Critical | **Fixed**: `singledispatch` and `singledispatchmethod` removed |
| 5 | Class patterns (`case Iterator(gi_frame=f)`) read attributes without an `ast.Attribute` node | Critical | **Fixed**: the same attribute rules apply to class patterns and to `from x import name` |
| 6 | `case str(format=f)` captured the format method, bypassing the 2026-11-18 format-string fix | Low-Medium | **Fixed**: format methods may not be captured in a pattern |

Compatibility: `functools.singledispatch`, other submodules (`json.tool`, `json.scanner`) and
undocumented module names outside `__all__` (such as `random.TWOPI`) are no longer available.

### Audit: 2026-11-18

Repository audit of the sandbox and agent tool path. Each finding was reproduced with a probe
before the fix and is covered by a regression test in `tests/test_sandbox_regressions.py`.

| # | Finding | Severity | Status |
|---|---------|----------|--------|
| 1 | Format-string attribute traversal: `str.format` resolves `{0.attr}` fields with `getattr`, so a format string built at runtime (`"{0._" + "_class_" + "_}"`) reached dunder attributes without an `ast.Attribute` node or a blocklisted substring. Reproduced: printed `int`. Impact limited to reading attribute reprs (no calls). | Low-Medium | **Fixed**: `.format`/`.format_map` allowed only on literal strings without `__`; `vformat`/`get_field` blocked |
| 2 | Blocklist false positives: substring matching over the whole source rejected harmless string data (retrieved text containing "requests", "signal", "reopen(") even though the tool tells the model to embed retrieved text as literals. | Medium (reliability) | **Fixed**: blocklist ignores string-literal and comment text; code in f-string replacement fields is still scanned (3.12+), and the AST check remains primary |

### Audit: 2026-09-19

Adversarial security review of the sandbox implementation.

**Vulnerabilities found and remediated:**

| # | Vulnerability | Severity | Status |
|---|--------------|----------|--------|
| 1 | `__subclasses__()` introspection escape via class hierarchy traversal | Critical | **Fixed** — AST validation blocks all dunder attribute access |
| 2 | `getattr` in builtins enables arbitrary attribute traversal | Critical | **Fixed** — removed from `_SAFE_BUILTINS`, blocked by AST |
| 3 | `type()` in builtins enables metaclass/hierarchy access | High | **Fixed** — removed from `_SAFE_BUILTINS`, blocked by AST |
| 4 | String blocklist bypass via concatenation/encoding | High | **Fixed** — AST validation is primary (cannot be string-evaded) |
| 5 | `exec`/`eval`/`compile` reachable via introspection | Medium | **Fixed** — AST blocks all introspection paths |
| 6 | Whitelisted module `__globals__` leaking namespace | Medium | **Fixed** — AST blocks all dunder attribute access |
| 7 | Inherited file descriptors accessible to worker | Low-Medium | **Fixed** — explicit `close_fds=True` |
| 8 | Resource exhaustion (memory/CPU beyond timeout) | Medium | **Mitigated** — Linux: `resource` limits; Windows: timeout only |
| 9 | Environment variable exposure via broad blocklist | Low | **Fixed** — switched from blocklist to allowlist approach |

**Remaining limitations (unresolved by design):**

| Limitation | Reason |
|-----------|--------|
| No container/VM isolation | Out of scope for subprocess architecture |
| No seccomp/AppArmor | Requires OS-level configuration |
| No network namespace | Requires container or OS-level isolation |
| No filesystem mount isolation | Requires container or chroot |
| No resource limits on Windows | Python `resource` module not available |
| No multi-tenant isolation | Single-user application by design |

## MCP server and client

- **Trust domain.** `python -m src.mcp_server` serves the tools over stdio and loads `.env` itself.
  Over stdio the client spawns the server, so both run in the same trust domain. Serving over HTTP
  would need authentication, which is not implemented.
- **Pinning tool definitions.** `src/harness/mcp_client.py` loads a tool only if its definition
  (name, description, input schema) matches the SHA-256 recorded in `mcp.lock.json`. It refuses:
  - unpinned tools;
  - changed definitions;
  - two servers offering the same tool name (shadowing);
  - a definition that changes after loading (rug pull). It re-checks before every call, and stops
    calling that server for the rest of the run.
- **What pinning does not cover.** It does not check tool *output*: a pinned tool can still return
  a prompt injection. The injection defenses in `src/harness/defenses.py` cover that. It also does
  not detect a server that changes its behaviour while keeping its definition.

## Prompt-injection defenses

The app and CLI build their graph through `src/production.py`, which applies defense D3:

- **Spotlighting** fences tool results and attachments as data in every model request.
- **The policy gate** refuses a tool call whose arguments name a host seen only in untrusted text:
  tool output, attachments, or earlier answers. Hosts the user typed are allowed. A new gate is
  created for every run, so nothing is shared between sessions.

Limits: the gate cannot stop a payload that names no host, and it does not cover MCP tool
descriptions. It also refuses some legitimate calls, such as a follow-up search naming a site from
an earlier result. Measured results are in [`FINDINGS.md`](FINDINGS.md). `create_agent_graph` on its
own applies neither defense.

## Recommended Future Improvements

For production deployments handling untrusted input:

1. **Container isolation**: Run the worker in a Docker/Podman container with `--network=none` and read-only filesystem.
2. **Resource limits**: Use cgroups or container resource limits to cap memory and CPU on all platforms.
3. **seccomp profiles**: Restrict available system calls to the minimum needed.
4. **Ephemeral environments**: Create and destroy execution environments per request.
5. **Network firewall**: Use OS-level firewall rules to block outbound connections.

## How to Run the Security Tests

```bash
# Run all security tests
python -m pytest tests/test_sandbox.py tests/test_sandbox_regressions.py -v

# Run a specific test category
python -m pytest tests/test_sandbox.py::TestASTValidator -v
python -m pytest tests/test_sandbox.py::TestIntrospectionEscape -v
python -m pytest tests/test_sandbox.py::TestResourceExhaustion -v

# Run with output visible
python -m pytest tests/test_sandbox.py -v -s
```

The tests do NOT require any API keys or external services.

### Test Categories

| # | Category | What It Verifies |
|---|----------|--------------------|
| 1 | Normal execution | `print()`, math, json, list comprehensions |
| 2 | Syntax errors | Malformed code returns `SyntaxError` |
| 3 | Runtime exceptions | Division by zero, NameError, TypeError, IndexError |
| 4 | Timeout | Infinite loop killed within timeout + buffer |
| 5 | Oversized code | Code exceeding `max_code_length` rejected pre-launch |
| 6 | Oversized output | Output exceeding `max_output_length` truncated |
| 7 | Network access | `socket`, `requests`, `urllib`, `http.client` blocked |
| 8 | Environment variables | Secrets not passed to subprocess |
| 9 | Filesystem access | `open()`, `pathlib`, `shutil` blocked |
| 10 | Subprocess/shell | `subprocess`, `os.system`, `exec()`, `eval()` blocked |
| 11 | **AST validator** | Direct validation of safe/dangerous patterns |
| 12 | **Introspection escape** | `__class__`, `__bases__`, `__subclasses__`, `__globals__` |
| 13 | **Indirect builtins** | `getattr`, `type`, `globals`, `eval`, `compile` |
| 14 | **Dynamic import** | `importlib`, `__loader__`, `builtins` module |
| 15 | **Indirect filesystem** | Introspection chains to `open()` |
| 16 | **Indirect subprocess** | Introspection chains to `Popen` |
| 17 | **Indirect network** | Introspection chains to `socket` |
| 18 | **Secret discovery** | Environment allowlist verification |
| 19 | **File descriptor** | FD inheritance, `close_fds` verification |
| 20 | **Resource exhaustion** | Memory, recursion, parent stability |
