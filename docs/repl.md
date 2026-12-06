# Interactive REPL and Torch7-style import

Status: **0.55.2** ships the interactive REPL: raw-mode line editing, history,
completion (globals, `torch.*`, `Tensor` methods, paths), multiline input, soft
wrapping, bracketed paste, `~/.luatorchrc`, `_`/`?`, ANSI syntax highlighting
and a colored, cycle-safe table pretty-printer.

## Quick start

```sh
scripts/repl.sh        # or: make repl
```

```text
luatorch 0.55.2 — LuaJIT 2.1...
torch, tensor and Tensor globals loaded; plt/luaplotlib available. Ctrl-D exits.
> tensor({1,2,3,4,5,6,7,8,9,10}):cumsum()
tensor([ 1.,  3.,  6., 10., 15., 21., 28., 36., 45., 55.])
```

The same import works in any LuaJIT session:

```lua
require("torch")()   -- installs torch, tensor and Tensor globally
local fun = require("fun")  -- optional module; its helpers are not installed globally
```

`require("torch")` without the call still returns the module and leaves globals
alone; `torch.install_globals()` is the explicit function behind the call.

## Seeing your variables with `who()`

`who()` mirrors Torch7's trepl helper: it lists the globals defined since the
REPL started, hiding the preloaded system symbols:

```text
> a = {1, 2}
> x = tensor({1, 2, 3})
> who()
== User Variables ==
[a] = table - size: 2
[x] = FloatTensor - size: 3
==
```

`who(true)` also prints the `== System Variables ==` section. This is the only
listing command; there are no `%who`/`%modules` aliases.

## Current limitations

- startup is measured by `scripts/repl-startup.sh` (best of three, 1 s budget;
  the current reference is ~0.7 s dominated by loading libtorch);
- function/userdata values print their native `tostring`; there is no inspector
  or per-metatable viewer beyond `__tostring`;
- a Windows console editor is not implemented.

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

## Table output

Expressions that return a table are pretty-printed automatically, so no
`for k, v in pairs(t)` is needed:

```text
> {name = "luatorch", version = 0.53, tags = {"lua", "tensor"}}
{ name = 'luatorch', tags = { 'lua', 'tensor' }, version = 0.53 }
```

When the compact form does not fit the terminal width, the same value wraps
with indentation:

```text
{
  alpha = 1,
  beta = 2,
  gamma = 3,
}
```

Table formatting is a vendored adaptation of
[`luvit/pretty-print`](https://github.com/luvit/luvit/blob/master/deps/pretty-print.lua)
(Apache 2.0; see `third_party/luvit-pretty-print`).  The libuv/TTY and global
`print` integration were removed; the adapted printer:

- sorts keys numerically/lexically for stable output;
- renders contiguous integer keys as arrays (`{ 1, 2, 3 }`) and other keys as
  `key = value` maps;
- wraps to the terminal width with indentation;
- detects cycles (`<cycle>`) and caps depth/items;
- keeps torch tensors on their native `__tostring` representation;
- colors keys, strings, numbers, booleans, punctuation and tensors with the
  16/256-color Luvit themes;
- degrades to plain text when there is no TTY or when colors are disabled.

## Plotting and luafun

`scripts/repl.sh` loads `luaplotlib` when available (`LUAPLOTLIB_ROOT`, the
sibling checkout in development, or an installed rock) and exposes it as both
`plt` and `luaplotlib`:

```text
> fig = plt.figure({width = 640, height = 400})
> fig:plot({1, 2, 3}, {1, 4, 9})
> fig:title("Squares")
> fig:savefig("squares.svg")
```

`luaplotlib` is optional; if it is not installed the REPL still starts and
prints a warning.  Figure methods return the figure, but the REPL suppresses
that self-return; typing `fig` prints `<luaplotlib Figure 640x400>`.  Omit `local` when assigning a figure you want to use on the
next prompt line: `local` is scoped to the current input chunk.

luafun is a normal module, not a global installation:

```lua
local fun = require("fun")
```

The REPL deliberately does **not** run `luafun()` or create a global `fun`, so
the prompt namespace stays limited to `torch`, `tensor`, `Tensor`, `plt` and
`luaplotlib`.

## Design

### Line editor

The shipped backend is a self-contained LuaJIT FFI editor: termios raw mode,
UTF-8/grapheme-aware cursor movement, terminal-width soft wrapping, history,
completion, bracketed paste, Ctrl-L = previous history entry and ANSI redraw.  A pure-Lua `io.read("*l")` loop
keeps the REPL usable when stdin is not a TTY.  The editor is only loaded by
`torch.repl`, never by non-interactive `luajit script.lua` execution.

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
- [x] **0.47** bracketed paste, soft wrapping across terminal rows and the
  colorized table pretty-printer.
- [x] **0.48** PTY/golden REPL test (`tests/repl_pty.py`, run by
  `scripts/test.sh` on Linux), startup measurement and deterministic
  lexer/completion fuzzing.
- [x] **0.49** documentation/examples refreshed; installing a global `th`
  alias remains packaging work.

## Acceptance criteria

- every highlighting/completion/multiline case has a golden or PTY test;
- startup under the 1 s budget (`scripts/repl-startup.sh`); keystroke redraw under 16 ms for a
  4 KB line;
- no behavior change for non-interactive LuaJIT runs;
- `scripts/repl.sh` remains dependency-free when the line editor cannot build;
- docs and `ROADMAP.md` stay in sync with the shipped REPL.

## Non-goals

- replacing Jupyter or a full IDE;
- a Torch7 runtime or Torch7 C-extension compatibility;
- a Windows console editor before the core is stable (patches welcome).
