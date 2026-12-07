# luatorch roadmap to 0.500.0

Current release: **0.129.0**.  Long-term target: **0.500.0**, the point where the
Lua API, the C ABI, the fusion compiler, the REPL and the release process are
stable enough to call a long-term candidate.

Torch7 is the **ergonomics and API reference**, not a runtime dependency:
luatorch does not embed the Torch7 engine, does not load Torch7 C extensions and
does not aim for binary compatibility with them.  PyTorch/ATen supplies the
tensor kernels and semantics; Torch7 supplies the pleasant parts of the Lua
experience.

Version numbers are mileposts, not a promise of one release per integer.  A
release lands when its slice is tested and documented; the ranges below describe
the order, not a schedule.  Every release must keep `scripts/test.sh` green,
update `CHANGELOG.md` and ship docs for new public surface.

## Completed foundation

- **0.1** C ABI shim, dtypes, creation/math/shape ops, autograd, `.pt` I/O,
  luafun integration, tests and benchmarks.
- **0.2** `nn.Module`, core layers, losses, optimizers, LR schedulers,
  DataLoader, serialization, RNN/LSTM, parameter groups.
- **0.3** tensor completeness: indexing, sorting, linalg, distributions,
  `einsum`, NaN-aware reductions, dtype/`from_blob` work.
- **0.4** fusion compiler: elementwise C/LuaJIT kernels, `fused:into`, fused
  backward, reductions, softmax/log_softmax/cross-entropy, fused optimizer
  updates, profiler, CI matrix.
- **0.5–0.56.0** Torch7-class `nn`/`optim`/data surface, long linalg tail, aliases,
  advanced indexing (`index_put`, structural scatters), NaN-safe reads, release
  automation and the 1570-test suite.

## Phase 1 — 0.41–0.49: interactive ergonomics

Goal: make the REPL the most pleasant way to explore luatorch, with Torch7's
`th`/trepl as the behavioural reference and syntax highlighting as the feature
trepl never had.  Full design and acceptance criteria: [docs/repl.md](docs/repl.md).

- **0.41 (done)** callable module/global import, `torch.repl` raw-mode line
  editor, history, Ctrl-C/D, Tab completion of globals/`torch.` fields,
  multiline input, colored errors and incremental ANSI syntax highlighting
  (keywords, strings/long strings, comments, numbers, operators, globals,
  `:methods`), plus a plain non-TTY fallback.
- **0.42 (done in 0.41 v1)** self-contained termios/FFI editor backend, history
  file, interrupt handling; bracketed paste remains a follow-up.
- **0.43 (done in 0.41 v1)** incremental lexer/highlighter; configurable themes
  and golden PTY output tests remain.
- **0.44 (done)** globals, `torch.` fields, `Tensor` methods after `:` and path
  completion.
- **0.45 (done)** multiline, colored errors, `_` last result and `?` help;
  traceback polish remains.
- **0.46 (done)** `~/.luatorchrc`, prompt themes, configuration, `--eval`/
  `--no-banner` and a measured 1 s startup budget.
- **0.47 (partial)** bracketed paste, terminal-width soft wrapping and the
  Luvit-derived table formatter are done; expression timing/interrupt polish
  remain.
- **0.48 (done)** PTY/golden REPL test, startup measurement and deterministic
  lexer/completion fuzzing.
- **0.49** docs/examples, `th`-style command packaging, stability review.

Exit criteria: a new user can `make repl`, type
`tensor({1,2,3,4,5,6,7,8,9,10}):cumsum()`, get highlighted input, completion and
help, and the same flow is covered by automated tests.

## Phase 2 — 0.50–0.99: tensor and autograd completeness

- finish indexing: `take_along_dim`, advanced boolean/tensor assignment,
  tensor-of-indices ranges, `index_put_` broadcast variants;
- complex tensors: `eig`/`eigvals`, complex linalg paths and printing, real
  fft/ifft and complex autograd;
- remaining `torch.linalg` bindings, batched solves and structured matrices;
- dtype/promotion parity with PyTorch (including integer division, `bool`
  reductions, half/quantized edges);
- NaN/Inf and empty-tensor semantics audit across every op;
- serialization: safe tensors, `.pt` round-trip coverage, versioned formats;
- autograd: numerical `gradcheck`/`gradgradcheck`, `autograd.grad`/`backward`
  with `create_graph`/higher-order chains and functional `vjp`/`jvp`/
  `jacobian`/`hessian` (done); hooks and true forward-mode AD remain.

Exit criteria: the documented PyTorch tensor surface is complete for the
supported dtypes, with differential tests against ATen and no silent fallbacks.

## Phase 3 — 0.100–0.199: nn, optim and data

- close the layer/module parity table (pooling, padding, normalization,
  attention/transformer building blocks, RNN variants);
- losses/metrics/initializers and functional forms with gradient tests;
- optimizer/scheduler parity, per-parameter options, fused updates for every
  optimizer, AMP-style scaling exploration;
- DataLoader: workers, pinned/prefetch semantics, deterministic shuffling,
  samplers, dataset transforms;
- checkpoint interoperability with PyTorch/safetensors and a documented
  state-dict contract;
- training examples and reference benchmarks for MLP/CNN/RNN/transformer.

Phase 3 is substantially complete (layers, losses, optimizers/schedulers, data,
checkpoints, AMP scaling); CPU autocast is explicitly deferred until a
bfloat16 dtype exists.  Exit criteria: a standard training script needs no
hand-written math and no missing layer from the documented Torch7/PyTorch
subset.

## Phase 4 — 0.200–0.299: fusion compiler breadth

- linear/conv epilogue fusion (`x@W + b`, bias+activation), multi-output and
  in-place fused kernels;
- higher-order gradients through fused expressions;
- lazy/automatic tracing of ordinary operator code;
- vectorized transcendentals, SIMD-friendly layouts, better C codegen;
- persistent/AOT kernel cache, cache keys tied to dtype/shape/ABI, parallel
  compilation;
- robust fallback policy and diagnostics for every unsupported case;
- benchmark suite covering eager vs fused vs `torch.compile` on CPU.

Status: phase 4 is closed with documented limits.  Implemented: linear/conv
epilogues (trailing work fused; BLAS/conv kernels stay on ATen), multi-output
and in-place kernels, callable-module tracing, `fuse.train` higher-order opt-in
(`differentiable=true`), fallback diagnostics, ABI-tagged persistent cache and
scaling/model benchmarks.  Not implemented by design: fusing the BLAS/conv
kernel itself, explicit SIMD intrinsics, parallel compilation and automatic
tracing of arbitrary Lua code.  Exit criteria: fusion is predictable and
profitable on realistic models, with documented fallback reasons and regression
benchmarks in CI.

## Phase 5 — 0.300–0.399: devices and performance

- CUDA build from the CUDA libtorch distribution: `device = "cuda"`, `.cuda()`,
  `.cpu()`, device-aware constructors and transfers;
- CPU/GPU parity and transfer benchmarks; stream/async copies;
- thread control, allocator tuning, memory pools, fragmentation diagnostics;
- optional MKL/OpenBLAS paths and reproducible benchmark profiles;
- GPU support for nn/optim and fused kernels where profitable;
- hardware matrix in CI (CPU baseline, CUDA runner where available).

Status: CPU scope is closed — thread/interop controls, flush-denormal,
capability/config diagnostics, exact live-tensor bytes/peak, model and training
memory audits, CPU transfer/cache methods and reproducible benchmarks are in
place.  CUDA is blocked: this workspace has a CPU-only libtorch and no CUDA
runner, so `device = "cuda"`, `.cuda()` and `torch.cuda.*` return explicit
unavailable errors.  Exit criteria remain open until a CUDA build/hardware is
available; one code path runs on CPU and CUDA with explicit device semantics and
measured parity.

## Phase 6 — 0.400–0.499: stability, ABI and distribution

- freeze the documented Lua API and version the C ABI;
- prebuilt binary releases and reproducible builds for Linux/macOS;
- packaging: LuaRocks source rock, `make install`, pkg-config, headers;
- long-running stress tests, leak checks, sanitizer coverage and fuzzing;
- security review of FFI boundaries, foreign pointers and checkpoint parsing;
- documentation: complete API reference, tutorials, migration guide from
  Torch7/PyTorch, REPL handbook;
- release automation: changelog gate, asset checksums, LuaRocks publishing,
  versioned docs.

Status: phase 6 executable scope is closed — Lua/C ABI versioned and checked,
checkpoint parser hardened (payload/shape/duplicate/truncation/fuzz), allocation
stress tests, header installed by `cmake --install`, release checksums and
LuaRocks automation are in place.  Blocked in this environment: prebuilt
macOS/Linux binaries and signed assets; ASAN/UBSAN coverage is provided locally
and in the gcc CI job (no macOS
runner, CUDA runner or signing key).  Exit criteria: no known P0/P1 correctness
or security bugs, a supported ABI, and a release checklist that a non-author can
execute.

## 0.500.0 — long-term candidate

- documented Lua and C APIs with a compatibility policy;
- REPL parity for the Torch7 workflow plus syntax highlighting, completion and
  history, covered by PTY tests;
- CPU performance within the published envelope and optional CUDA support;
- complete docs, migration guides, tutorials and reproducible benchmarks;
- release assets, signatures/checksums and LuaRocks packages for every release;
- maintainer handoff notes and a deprecation policy for 1.0.

## Cross-cutting rules

- **Tests**: every behavior change gets a test, including the error/fallback
  path; differential tests against ATen where semantics are subtle.
- **Performance**: benchmark before/after on the reference CPU, report losses as
  honestly as wins, never make timing a hard CI gate.
- **Docs**: public API changes update `docs/api.md`; design changes get a short
  note in `docs/design.md`; REPL changes update `docs/repl.md`.
- **Compatibility**: Torch7 ergonomics, PyTorch semantics; no Torch7 runtime or
  C extensions.
- **Releases**: coordinator cuts versions/tags/rockspecs; workers leave
  `## Unreleased` entries and a green suite.

## Explicit non-goals

- running unmodified Torch7 C extensions;
- reimplementing `nn`/`optim` in Lua on top of a slow backend;
- Windows console support before the core and REPL are stable;
- a Jupyter/IDE replacement (the REPL is a first-class Lua prompt, not a
  notebook);
- binary compatibility with Torch7 models or bytecode.

## How to help

Pick a milestone with an unchecked box, open a small PR-sized change, add tests
and docs, and run `scripts/test.sh`.  REPL work especially benefits from PTY
tests and terminal reports (TERM, OS, colors); fusion work benefits from
realistic model benchmarks.  Compatibility notes and reproducible benchmarks are
as valuable as new operators.
