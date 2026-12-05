# Interactive REPL and Torch7-style import

Status: **0.45.0** ships the interactive REPL: raw-mode line editing,
history, completion, multiline input and ANSI syntax highlighting.  The
remaining 0.42–0.49 polish (method completion, wrapping, startup file, themes,
`_`/`?`) is tracked below and in `ROADMAP.md`.

## Quick start

```sh
scripts/repl.sh        # or: make repl
```

```text
luatorch 0.45.0 — LuaJIT 2.1...
torch, tensor, Tensor and luafun globals loaded. Ctrl-D exits.
> tensor({1,2,3,4,5,6,7,8,9,10}):cumsum()
tensor([ 1.,  3.,  6., 10., 15., 21., 28., 36., 45., 55.])
```

The same import works in any LuaJIT session:

```lua
require("torch")()   -- installs torch, tensor and Tensor globally
require("fun")()     -- installs luafun helpers: map, filter, reduce, ...
```

`require("torch")` without the call still returns the module and leaves globals
alone; `torch.install_globals()` is the explicit function behind the call.

## Current limitations

- startup is measured by `scripts/repl-startup.sh` (best of three, 1 s budget;
  the current reference is ~0.7 s dominated by loading libtorch);
- PTY/golden coverage, grapheme-aware width/cursor movement and the 1 s budget
  are in place; path completion and bracketed paste were shipped earlier.

## Target: a th/trepl-like REPL

Torch7's `th` is the behavioural reference, not a runtime dependency.  The
target experience:

- startup imports `torch` and `fun` (already done) and reads an optional
  `~/.luatorchrc`;
- a `luatorch`/`th`-style prompt with history, Ctrl-C/Ctrl-D handling and
  bracketed paste;
- Lua-aware **syntax highlighting** (keywords, strings, long strings/comments,
  numbers, operators, `torch.*` paths and `:method` calls) with an ANSI theme;
- context-aware completion for globals, `torch.` fields, tensor methods after
  `:`, and file paths;
- multiline continuation for `do`/`function`/`if` blocks and tables;
- pretty errors with a colorized traceback, `?` help and a `_` last-result
  binding;
- a plain fallback when `TERM=dumb`, stdout is redirected or a PTY is absent.

Syntax highlighting is the differentiator over trepl and is a hard requirement,
not a nice-to-have.

## Design

### Line editor

The preferred backend is a vendored, BSD-licensed line editor (linenoise or
libreadline via FFI) compiled on demand by `scripts/build.sh`; it provides raw
mode, history, completion and a redraw callback.  A pure-Lua fallback using
`io.read("*l")` keeps the REPL usable when the library cannot be built.  The
editor must never be required by non-interactive `luajit script.lua` execution.

### Highlighter

The highlighter is an incremental Lua lexer, not a regex pass:

1. tokenize only the current buffer up to the cursor, reusing the previous
   token state at the start of the line;
2. classify keywords, identifiers, numbers (including hex/float exponents),
   short/long strings, comments, operators, `torch.*` paths and `:method`
   segments;
3. emit ANSI 256-color (fallback 16-color) spans through the editor's redraw
   callback; the prompt and cursor stay outside the colored span;
4. degrade to no color when `NO_COLOR` is set or the terminal is not a TTY.

A theme table maps token classes to styles so tests can assert stable output.
Long strings/comments spanning lines keep lexer state across continuation.

### Completion

Completion sources, in order: Lua keywords, globals, `torch` fields, `Tensor`
methods after `:`, user globals from `~/.luatorchrc`, then file paths.  The
editor owns tab cycling; the Lua side returns candidates and a common prefix.

### Multiline and errors

Continuation is detected by the lexer (unclosed `do`/`function`/`if`/`repeat`
blocks, open long brackets) and by a syntax-error retry (`<eof>` errors).  Errors
print a colored message and traceback, with the failing line echoed above.

## Milestones

- [x] **0.41** callable `torch` module, global import, REPL globals and banner;
  raw-mode line editor, history, Ctrl-C/D, non-TTY fallback and incremental ANSI
  syntax highlighting (`torch.repl`).
- [x] **0.42** line-editor backend (self-contained termios/FFI), history file,
  Ctrl-C/D, bracketed-paste-ready input, plain fallback.
- [x] **0.43** incremental Lua lexer and ANSI syntax highlighting for keywords,
  strings/long strings, comments, numbers, operators, globals and `:methods`.
- [x] **0.44** completion of globals, `torch.` fields, `Tensor` methods after
  `:` and filesystem paths.
- [x] **0.45** multiline continuation, colored errors, `_` last result and `?`
  help; traceback polish remains.
- [x] **0.46** `~/.luatorchrc`, prompt themes, `_`, `--eval`/`--no-banner` and a
  measured 1 s startup budget (`scripts/repl-startup.sh`).
- [x] **0.47** bracketed paste and soft wrapping across terminal rows; pretty
  display/timing and interrupt polish remain.
- [x] **0.48** PTY/golden REPL test (`tests/repl_pty.py`, run by
  `scripts/test.sh` on Linux) and startup measurement; fuzzed input remains.
- [ ] **0.49** documentation, examples, packaging of the `th`-style command.

## Acceptance criteria

- every highlighting/completion/multiline case has a golden or PTY test;
- startup under 100 ms on the reference CPU; keystroke redraw under 16 ms for a
  4 KB line;
- no behavior change for non-interactive LuaJIT runs;
- `scripts/repl.sh` remains dependency-free when the line editor cannot build;
- docs and `ROADMAP.md` stay in sync with the shipped REPL.

## Non-goals

- replacing Jupyter or a full IDE;
- a Torch7 runtime or Torch7 C-extension compatibility;
- a Windows console editor before the core is stable (patches welcome).
