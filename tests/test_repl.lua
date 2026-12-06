--
-- REPL lexer, completion, evaluation and multiline detection.
--

test("repl highlight preserves the input", function()
  local repl = require("torch.repl")
  local samples = {
    "local x = 1",
    "print('hello') -- comment",
    "local s = [[long\nstring]]",
    "--[[ long\ncomment ]] return 1",
    "tensor({1,2,3}):cumsum()",
  }
  for _, sample in ipairs(samples) do
    local highlighted = repl.highlight(sample)
    assert_eq(repl.strip_ansi(highlighted), sample)
  end
end)

test("repl token styles", function()
  local repl = require("torch.repl")
  local spans = repl.tokenize("local x = 1 -- c")
  local styles = {}
  for _, span in ipairs(spans) do styles[span[2] or "plain"] = span[1] end
  assert_eq(styles.keyword, "local")
  assert_eq(styles.number, "1")
  assert_eq(styles.comment, "-- c")
end)

test("repl multiline detection", function()
  local repl = require("torch.repl")
  assert_true(repl.incomplete("if true then"))
  assert_true(repl.incomplete("local function f()"))
  assert_true(repl.incomplete("return {"))
  assert_false(repl.incomplete("return 1"))
  assert_false(repl.incomplete("local x = 1"))
end)

test("repl evaluation", function()
  local repl = require("torch.repl")
  local results, err = repl.eval("1 + 2")
  assert_eq(err, nil)
  assert_eq(results[1], 3)
  local multi = repl.eval("return 1, nil, 3")
  assert_eq(#multi, 2)
  assert_eq(multi[1], 1)
  assert_eq(multi[2], 3)
  local env = {}
  local _, env_err = repl.eval("x = 5", env)
  assert_eq(env_err, nil)
  assert_eq(env.x, 5)
  local global_env = setmetatable({}, { __index = _G })
  local _, eval_err = repl.eval("error('boom')", global_env)
  assert_true(tostring(eval_err):find("boom", 1, true) ~= nil)
end)

test("repl completion", function()
  local repl = require("torch.repl")
  local env = { torch = { tensor = true, zeros = true }, other = true }
  local candidates = repl.complete("tor", env)
  assert_true(#candidates >= 1)
  assert_eq(candidates[1], "torch")
  local fields = repl.complete("torch.te", env)
  assert_eq(fields[1], "tensor")
end)

test("repl method completion and last result", function()
  local repl = require("torch.repl")
  local env = { Tensor = { cumsum = function() end, add = function() end } }
  local methods = repl.complete("tensor({}):cu", env)
  assert_eq(methods[1], "cumsum")
  local values, err = repl.eval("1 + 2", env)
  assert_eq(err, nil)
  assert_eq(env._, 3)
  local next_values = repl.eval("_ + 1", env)
  assert_eq(next_values[1], 4)
end)

test("repl rc loader and configuration", function()
  local repl = require("torch.repl")
  local path = os.tmpname()
  local file = assert(io.open(path, "w"))
  file:write("rc_value = 42\n")
  file:close()
  local env = {}
  local ok, err = repl.load_rc(path, env)
  os.remove(path)
  assert_true(ok, err)
  assert_eq(env.rc_value, 42)
  local settings = repl.configure({ prompt = "test> ", theme = { keyword = "" } })
  assert_eq(settings.prompt, "test> ")
  assert_eq(repl.theme.keyword, "")
  local defaults = repl.configure({ prompt = "> ", theme = { keyword = "\27[1;35m" } })
  assert_eq(defaults.prompt, "> ")
end)

test("repl path completion", function()
  local repl = require("torch.repl")
  local candidates = repl.complete("./lua/torch/re", {})
  assert_true(#candidates >= 1)
  assert_true(candidates[1]:find("repl.lua", 1, true) ~= nil)
end)

test("repl grapheme width", function()
  local repl = require("torch.repl")
  assert_eq(repl.visual_width("abc"), 3)
  assert_eq(repl.visual_width("e\204\129"), 1) -- e + combining acute
  assert_eq(repl.visual_width("a\204\129b"), 2)
end)

test("repl table pretty printer", function()
  local repl = require("torch.repl")
  assert_eq(repl.pretty({ 1, 2, 3 }), "{ 1, 2, 3 }")
  assert_eq(repl.pretty({ b = 2, a = 1 }), "{ a = 1, b = 2 }")
  assert_eq(repl.pretty({ a = { 1, 2 }, c = "hi" }),
    "{ a = { 1, 2 }, c = 'hi' }")
  local cycle = {}
  cycle.self = cycle
  assert_true(repl.pretty(cycle):find("<cycle>", 1, true) ~= nil)
  local colored = repl.pretty({ 1, "x", true }, { color = true })
  assert_true(colored:find("\27[", 1, true) ~= nil)
  assert_eq(repl.strip_ansi(colored), "{ 1, 'x', true }")
  assert_eq(repl.format({ 1, 2 }), "{ 1, 2 }")
end)

test("repl bare expressions are complete", function()
  local repl = require("torch.repl")
  assert_false(repl.incomplete("a"))
  assert_false(repl.incomplete("a.b"))
  assert_false(repl.incomplete("a[1]"))
  assert_false(repl.incomplete("a = {a = 1}; a"))
  assert_true(repl.incomplete("a ="))
  assert_true(repl.incomplete("if true then"))
  assert_true(repl.incomplete("return {"))
  local env = {}
  local results, err = repl.eval("a = {a = 1}", env)
  assert_eq(err, nil)
  local value, value_err = repl.eval("a", env)
  assert_eq(value_err, nil)
  assert_eq(value[1], env.a)
end)

test("repl who matches trepl formatting", function()
  local repl = require("torch.repl")
  local env = { alpha = 42, data = { 1, 2 }, text = "hello", fn = function() end }
  local who = repl.who(env, { baseline = {} })
  assert_true(who:find("== User Variables ==", 1, true) ~= nil)
  assert_true(who:find("[alpha]", 1, true) ~= nil)
  assert_true(who:find("= 42", 1, true) ~= nil)
  assert_true(who:find("data", 1, true) ~= nil)
  assert_true(who:find("table - size: 2", 1, true) ~= nil)
  assert_true(who:find("string : \"hello\"", 1, true) ~= nil)
  assert_true(who:find("fn", 1, true) ~= nil)
  assert_true(who:find("==\n", 1, true) ~= nil)
  local system = repl.who({ print = true, alpha = 1 },
    { baseline = { print = true }, system = true })
  assert_true(system:find("== System Variables ==", 1, true) ~= nil)
  assert_true(system:find("== User Variables ==", 1, true) ~= nil)
  local installed = {}
  repl.install_who(installed, {})
  installed.alpha = 1
  assert_true(installed.who():find("== User Variables ==", 1, true) ~= nil)
end)
test("repl hides luaplotlib figure internals", function()
  local repl = require("torch.repl")
  local fig = { width = 640, height = 400, _series = {},
    savefig = function() end, plot = function() end }
  assert_true(repl.is_figure(fig))
  assert_eq(repl.format(fig, false), "<luaplotlib Figure 640x400>")
  assert_true(repl.should_suppress_result("fig:plot({1}, {2})", fig))
  assert_false(repl.should_suppress_result("fig", fig))
  assert_false(repl.should_suppress_result("fig:plot({1}, {2})", { 1, 2 }))
end)
