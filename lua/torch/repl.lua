--
-- Interactive REPL for luatorch.
--
-- The terminal editor is dependency-free: termios through LuaJIT FFI in raw
-- mode, a small key decoder, history, completion and an incremental Lua lexer
-- for ANSI syntax highlighting.  Non-TTY input falls back to a plain line loop,
-- so piping into scripts/repl.sh remains usable.
--
local M = {}

local pretty_print = require("torch.pretty_print")

local ok_ffi, ffi = pcall(require, "ffi")
local bit = ok_ffi and require("bit") or nil

local ESC = "\27"
local RESET = ESC .. "[0m"
local theme = {
  keyword = ESC .. "[1;35m",
  string  = ESC .. "[32m",
  number  = ESC .. "[33m",
  comment = ESC .. "[90m",
  operator = ESC .. "[36m",
  global  = ESC .. "[1;34m",
  key     = ESC .. "[36m",
  punct   = ESC .. "[37m",
  tensor  = ESC .. "[1;36m",
  error   = ESC .. "[1;31m",
  prompt  = ESC .. "[1;32m",
  hint    = ESC .. "[90m",
}

M.theme = theme
local settings = {
  prompt = "> ",
  continuation = "... ",
  history_limit = 1000,
  history_file = nil,
  rc_file = nil,
}

function M.configure(opts)
  for key, value in pairs(opts or {}) do
    if key == "theme" and type(value) == "table" then
      for name, style in pairs(value) do theme[name] = style end
    else
      settings[key] = value
    end
  end
  return settings
end

function M.load_rc(path, env)
  if not path or path == "" then return true end
  local file = io.open(path, "r")
  if not file then return true end
  file:close()
  local chunk, err = loadfile(path)
  if not chunk then return nil, err end
  if setfenv then setfenv(chunk, env) end
  local ok, run_err = pcall(chunk)
  return ok, run_err
end

local keywords = {}
for word in ([[and break do else elseif end false for function goto if in
              local nil not or repeat return then true until while]]):gmatch("%S+") do
  keywords[word] = true
end

local function sorted_keys(t)
  local out = {}
  for k in pairs(t) do
    if type(k) == "string" then out[#out + 1] = k end
  end
  table.sort(out)
  return out
end

local function long_open(s, i)
  if s:sub(i, i) ~= "[" then return nil end
  local j = i + 1
  while s:sub(j, j) == "=" do j = j + 1 end
  if s:sub(j, j) == "[" then return j - i - 1, j - i + 1 end
end

local function scan_short_string(line, i)
  local quote = line:sub(i, i)
  local j = i + 1
  while j <= #line do
    local c = line:sub(j, j)
    if c == "\\" then
      j = j + 2
    elseif c == quote then
      return j
    else
      j = j + 1
    end
  end
  return nil
end

local function scan_number(line, i)
  local rest = line:sub(i)
  local token = rest:match("^0[xX]%x+") or
                rest:match("^%d+%.%d*[eE][%+%-]?%d+") or
                rest:match("^%d+[eE][%+%-]?%d+") or
                rest:match("^%d+%.?%d*") or
                rest:match("^%.%d+")
  return token
end

-- Return a list of {text, style} spans and the long-bracket state at EOL.
function M.tokenize(line, state)
  local spans = {}
  local i = 1
  local n = #line
  state = state or {}
  local function add(text, style)
    if text ~= "" then
      spans[#spans + 1] = { text, style }
    end
  end
  if state.long then
    local close = "]" .. string.rep("=", state.level) .. "]"
    local j = line:find(close, 1, true)
    if not j then
      add(line, state.kind)
      return spans, state
    end
    add(line:sub(1, j + #close - 1), state.kind)
    i = j + #close
    state = {}
  end
  while i <= n do
    local c = line:sub(i, i)
    if c == "-" and line:sub(i + 1, i + 1) == "-" then
      local level, openlen = long_open(line, i + 2)
      if level then
        local close = "]" .. string.rep("=", level) .. "]"
        local j = line:find(close, i + 2 + openlen, true)
        if not j then
          add(line:sub(i), "comment")
          return spans, { long = true, level = level, kind = "comment" }
        end
        add(line:sub(i, j + #close - 1), "comment")
        i = j + #close
      else
        add(line:sub(i), "comment")
        i = n + 1
      end
    elseif c == "'" or c == '"' then
      local j = scan_short_string(line, i)
      if not j then
        add(line:sub(i), "string")
        i = n + 1
      else
        add(line:sub(i, j), "string")
        i = j + 1
      end
    elseif c == "[" then
      local level, openlen = long_open(line, i)
      if level then
        local close = "]" .. string.rep("=", level) .. "]"
        local j = line:find(close, i + openlen, true)
        if not j then
          add(line:sub(i), "string")
          return spans, { long = true, level = level, kind = "string" }
        end
        add(line:sub(i, j + #close - 1), "string")
        i = j + #close
      else
        add(c, "operator")
        i = i + 1
      end
    elseif c:match("%d") or (c == "." and line:sub(i + 1, i + 1):match("%d")) then
      local number = scan_number(line, i)
      if number then
        add(number, "number")
        i = i + #number
      else
        add(c, "operator")
        i = i + 1
      end
    elseif c:match("[%a_]") then
      local word = line:sub(i):match("^[%a_][%w_]*")
      local style
      if keywords[word] then
        style = "keyword"
      elseif word == "torch" or word == "tensor" or word == "Tensor" then
        style = "global"
      elseif i > 1 and line:sub(i - 1, i - 1) == "." then
        style = "field"
      end
      add(word, style)
      i = i + #word
    elseif c:match("[%+%-%*/%^#=<>;:,%.%(%)%{%}%[%]]") then
      add(c, "operator")
      i = i + 1
    else
      add(c)
      i = i + 1
    end
  end
  return spans, state
end

local function strip_ansi(text)
  return (text:gsub(ESC .. "%[[%d;]*m", ""))
end

function M.strip_ansi(text) return strip_ansi(text) end

function M.highlight(line, state)
  local spans, newstate = M.tokenize(line, state)
  local out = {}
  for _, span in ipairs(spans) do
    local style = theme[span[2]]
    if style then
      out[#out + 1] = style .. span[1] .. RESET
    else
      out[#out + 1] = span[1]
    end
  end
  return table.concat(out), newstate
end

local function decode_utf8(text, i)
  local c = text:byte(i)
  if c == nil then return nil, 1 end
  if c < 0x80 then return c, 1 end
  if c < 0xE0 then
    return (c % 0x20) * 0x40 + (text:byte(i + 1) or 0) % 0x40, 2
  end
  if c < 0xF0 then
    return (c % 0x10) * 0x1000 + ((text:byte(i + 1) or 0) % 0x40) * 0x40 +
           (text:byte(i + 2) or 0) % 0x40, 3
  end
  return (c % 0x08) * 0x40000 + ((text:byte(i + 1) or 0) % 0x40) * 0x1000 +
         ((text:byte(i + 2) or 0) % 0x40) * 0x40 +
         (text:byte(i + 3) or 0) % 0x40, 4
end

local function is_zero_width(codepoint)
  return (codepoint >= 0x0300 and codepoint <= 0x036F) or
         (codepoint >= 0x1AB0 and codepoint <= 0x1AFF) or
         (codepoint >= 0x1DC0 and codepoint <= 0x1DFF) or
         (codepoint >= 0x20D0 and codepoint <= 0x20FF) or
         (codepoint >= 0xFE00 and codepoint <= 0xFE0F) or
         codepoint == 0x200D
end

function M.visual_width(text)
  text = strip_ansi(text)
  local width = 0
  local i = 1
  while i <= #text do
    local codepoint, length = decode_utf8(text, i)
    if codepoint and not is_zero_width(codepoint) then width = width + 1 end
    i = i + (length or 1)
  end
  return width
end

local function previous_codepoint_start(s, pos)
  local i, start = 1, 1
  while i < pos do
    start = i
    local _, length = decode_utf8(s, i)
    i = i + (length or 1)
  end
  return start
end

local function prev_char(s, pos)
  local start = previous_codepoint_start(s, pos - 1)
  while start > 1 do
    local before = previous_codepoint_start(s, start - 1)
    local codepoint = decode_utf8(s, before)
    if is_zero_width(codepoint) then start = before else break end
  end
  return start
end

local function next_char(s, pos)
  local _, length = decode_utf8(s, pos)
  pos = pos + (length or 1)
  while pos <= #s do
    local codepoint, extra = decode_utf8(s, pos)
    if not is_zero_width(codepoint) then break end
    pos = pos + (extra or 1)
  end
  return pos
end

local function common_prefix(list)
  if #list == 0 then return "" end
  local prefix = list[1]
  for i = 2, #list do
    local other = list[i]
    local j = 1
    while j <= #prefix and j <= #other and prefix:byte(j) == other:byte(j) do
      j = j + 1
    end
    prefix = prefix:sub(1, j - 1)
    if prefix == "" then break end
  end
  return prefix
end

local function shell_quote(text)
  return "'" .. text:gsub("'", "'\\''") .. "'"
end

function M.path_candidates(prefix)
  local dir, partial = prefix:match("^(.*/)([^/]*)$")
  if not dir then return {} end
  local lookup = dir
  if dir:sub(1, 2) == "~/" then
    lookup = (os.getenv("HOME") or "~") .. dir:sub(2)
  end
  local pipe = io.popen("LC_ALL=C ls -1a -- " .. shell_quote(lookup) .. " 2>/dev/null", "r")
  if not pipe then return {} end
  local candidates = {}
  for name in pipe:lines() do
    if name ~= "." and name ~= ".." and
       name:sub(1, #partial) == partial then
      candidates[#candidates + 1] = dir .. name
    end
  end
  pipe:close()
  table.sort(candidates)
  return candidates
end

function M.complete(prefix, env)
  env = env or _G
  local path_prefix = prefix:match("[%w_%./~%-]*$") or ""
  if path_prefix:find("/", 1, true) then
    local paths = M.path_candidates(path_prefix)
    if #paths > 0 then return paths end
  end
  local token = prefix:match("[%w_%.]*$") or ""
  local method_partial = prefix:match(":([%w_]*)$")
  if method_partial then
    local tensor_type = env.Tensor or
      (type(env.torch) == "table" and env.torch.Tensor) or nil
    local methods = {}
    if type(tensor_type) == "table" then
      for key, value in pairs(tensor_type) do
        if type(key) == "string" and type(value) == "function" and
           key:sub(1, #method_partial) == method_partial then
          methods[#methods + 1] = key
        end
      end
    end
    table.sort(methods)
    return methods
  end
  local candidates = {}
  local base, partial = token:match("^(.*)%.([%w_]*)$")
  if base then
    local object = env
    for part in base:gmatch("[%w_]+") do
      if type(object) ~= "table" then object = nil break end
      object = object[part]
    end
    if type(object) == "table" then
      for key in pairs(object) do
        if type(key) == "string" and key:sub(1, #partial) == partial then
          candidates[#candidates + 1] = key
        end
      end
    end
  else
    for key in pairs(env) do
      if type(key) == "string" and key:sub(1, #token) == token then
        candidates[#candidates + 1] = key
      end
    end
    for _, key in ipairs(sorted_keys(keywords)) do
      if key:sub(1, #token) == token then
        candidates[#candidates + 1] = key
      end
    end
  end
  local seen, unique = {}, {}
  for _, value in ipairs(candidates) do
    if not seen[value] then
      seen[value] = true
      unique[#unique + 1] = value
    end
  end
  table.sort(unique)
  return unique
end

function M.incomplete(code)
  if code:match("^%s*$") then return false end
  -- A bare value ("a", "a.b", "a[1]") is a valid expression even though it is
  -- not a valid statement; the expression retry is what the evaluator uses.
  if load("return " .. code, "=repl", "t", {}) then return false end
  local fn, err = load(code, "=repl", "t", {})
  if fn then return false end
  err = tostring(err)
  if not (err:find("<eof>", 1, true) or err:find("near <eof>", 1, true)) then
    return false
  end
  -- "a = {..}; a" is invalid, not an unfinished block: it ends in a value and
  -- the parser complains about an assignment that is not there.
  if code:find(";", 1, true) and
     (err:find("'=' expected near '<eof>'", 1, true) or
      err:find("'=' expected near <eof>", 1, true)) then
    return false
  end
  return true
end

function M.pretty(value, opts)
  opts = opts or {}
  return pretty_print.dump(value, {
    color = opts.color == true,
    width = opts.width or 80,
    max_depth = opts.max_depth,
    max_items = opts.max_items,
  })
end

function M.format(value, color, width)
  if type(value) == "table" then
    return M.pretty(value, { color = color, width = width })
  end
  return tostring(value)
end

local standard_globals = {
  _G = true, _VERSION = true, assert = true, bit = true, collectgarbage = true,
  coroutine = true, debug = true, dofile = true, error = true, ffi = true,
  getfenv = true, getmetatable = true, io = true, ipairs = true, jit = true,
  load = true, loadfile = true, loadstring = true, math = true, module = true,
  newproxy = true, next = true, os = true, package = true, pairs = true,
  pcall = true, print = true, rawequal = true, rawget = true, rawset = true,
  require = true, select = true, setfenv = true, setmetatable = true,
  string = true, table = true, tonumber = true, tostring = true, type = true,
  unpack = true, xpcall = true,
  -- installed by scripts/repl.sh
  torch = true, tensor = true, Tensor = true, fun = true, luafun = true,
}

local standard_modules = {
  _G = true, package = true, string = true, table = true, math = true,
  io = true, os = true, debug = true, coroutine = true, jit = true,
  bit = true, ffi = true,
}

local function paint(text, style, color)
  if color and theme[style] then return theme[style] .. text .. RESET end
  return text
end

local function describe_value(value)
  local kind = type(value)
  if kind == "table" then
    local metatable = getmetatable(value)
    if metatable and rawget(metatable, "__tostring") then
      local ok, text = pcall(tostring, value)
      if ok then
        text = text:gsub("\n.*", "")
        if #text > 60 then text = text:sub(1, 57) .. "..." end
        return "tensor/object " .. text
      end
    end
    local count = 0
    for _ in pairs(value) do count = count + 1 end
    return "table (" .. count .. " entries)"
  elseif kind == "string" then
    local text = string.format("%q", value)
    if #text > 50 then text = text:sub(1, 47) .. "..." end
    return "string " .. text
  elseif kind == "function" then
    return "function"
  elseif kind == "userdata" or kind == "thread" then
    return kind
  end
  return kind .. " " .. tostring(value)
end

function M.who(env, opts)
  env = env or _G
  opts = opts or {}
  local color = opts.color == true
  local variables = {}
  local exclude = opts.baseline or standard_globals
  for key, value in pairs(env) do
    if type(key) == "string" and not exclude[key] then
      variables[#variables + 1] = { key, value }
    end
  end
  table.sort(variables, function(a, b) return a[1] < b[1] end)
  local out = {}
  out[#out + 1] = paint("Variables (" .. #variables .. "):", "keyword", color)
  if #variables == 0 then
    out[#out + 1] = "  (none)"
  else
    for _, entry in ipairs(variables) do
      out[#out + 1] = "  " .. paint(entry[1], "key", color) .. " = " ..
        paint(describe_value(entry[2]), "hint", color)
    end
  end
  return table.concat(out, "\n")
end

function M.modules(opts)
  opts = opts or {}
  local color = opts.color == true
  local names = {}
  for name in pairs(package.loaded) do
    if type(name) == "string" and not standard_modules[name] then
      names[#names + 1] = name
    end
  end
  table.sort(names)
  local out = { paint("Loaded modules (" .. #names .. "):", "keyword", color) }
  if #names == 0 then
    out[#out + 1] = "  (none)"
  else
    for _, name in ipairs(names) do
      out[#out + 1] = "  " .. paint(name, "key", color)
    end
  end
  return table.concat(out, "\n")
end

local function command_matches(line, aliases)
  local trimmed = line:match("^%s*(.-)%s*$")
  for _, alias in ipairs(aliases) do
    if trimmed == alias then return true end
  end
  return false
end

function M.run_command(line, env, color, baseline)
  if command_matches(line, { "%who", "who", "who()", "%who_ls", "who_ls" }) then
    return M.who(env, { color = color, baseline = baseline })
  elseif command_matches(line, { "%modules", "modules", "modules()", "%mod" }) then
    return M.modules({ color = color })
  end
  return nil
end

function M.eval(code, env)
  env = env or _G
  local expression = code:match("^%s*=(.*)$")
  local fn, err
  if expression then
    fn, err = load("return " .. expression, "=repl", "t", env)
  else
    fn, err = load("return " .. code, "=repl", "t", env)
    if not fn then
      fn, err = load(code, "=repl", "t", env)
    end
  end
  if not fn then
    return nil, tostring(err), M.incomplete(code)
  end
  local ok, a, b, c, d, e = pcall(fn)
  if not ok then
    return nil, debug.traceback(tostring(a), 2), false
  end
  local results = {}
  local values = { a, b, c, d, e }
  for i = 1, 5 do
    if values[i] ~= nil then results[#results + 1] = values[i] end
  end
  if #results > 0 then env._ = results[#results] end
  return results
end

local function history_path()
  local home = os.getenv("HOME") or "."
  return home .. "/.luatorch_history"
end

local function load_history(path, limit)
  local history = {}
  local file = io.open(path, "r")
  if not file then return history end
  for line in file:lines() do
    if line ~= "" then
      history[#history + 1] = line
      if #history > limit then table.remove(history, 1) end
    end
  end
  file:close()
  return history
end

local function save_history(path, history, limit)
  local file = io.open(path, "w")
  if not file then return end
  local first = math.max(1, #history - limit + 1)
  for i = first, #history do
    file:write(history[i], "\n")
  end
  file:close()
end

local function add_history(history, line, limit)
  if line == "" or history[#history] == line then return end
  history[#history + 1] = line
  while #history > limit do table.remove(history, 1) end
end

local ICANON, ECHO, ECHOE, ECHOK, ECHONL, ISIG, IEXTEN =
  0x0002, 0x0008, 0x0010, 0x0020, 0x0040, 0x0001, 0x8000
local IXON, ICRNL, INLCR, IGNCR, OPOST = 0x0400, 0x0100, 0x0040, 0x0080, 0x0001
local VMIN, VTIME, TCSANOW = 6, 5, 0

local function setup_ffi()
  if not ok_ffi then return false end
  local declared = pcall(function() return ffi.C.isatty end)
  if declared then return true end
  ffi.cdef[[
    typedef unsigned int tcflag_t;
    typedef unsigned char cc_t;
    typedef unsigned int speed_t;
    struct termios {
      tcflag_t c_iflag, c_oflag, c_cflag, c_lflag;
      cc_t c_line;
      cc_t c_cc[32];
      speed_t c_ispeed, c_ospeed;
    };
    int tcgetattr(int fd, struct termios *termios_p);
    int tcsetattr(int fd, int optional_actions, const struct termios *termios_p);
    int isatty(int fd);
    struct winsize { unsigned short ws_row, ws_col, ws_xpixel, ws_ypixel; };
    int ioctl(int fd, unsigned long request, ...);
  ]]
  return true
end

local function is_tty()
  if not setup_ffi() then return false end
  if os.getenv("TERM") == "dumb" then return false end
  return ffi.C.isatty(0) ~= 0
end

local function terminal_width()
  if ok_ffi then
    local ws = ffi.new("struct winsize")
    local TIOCGWINSZ = 0x5413
    if ffi.C.ioctl(0, TIOCGWINSZ, ws) == 0 and ws.ws_col > 0 then
      return tonumber(ws.ws_col)
    end
  end
  return 80
end

local function raw_on()
  local saved = ffi.new("struct termios")
  if ffi.C.tcgetattr(0, saved) ~= 0 then return nil end
  local raw = ffi.new("struct termios", saved)
  local mask_lflag = bit.bor(ICANON, ECHO, ECHOE, ECHOK, ECHONL, ISIG, IEXTEN)
  local mask_iflag = bit.bor(IXON, ICRNL, INLCR, IGNCR)
  raw.c_lflag = bit.band(raw.c_lflag, bit.bnot(mask_lflag))
  raw.c_iflag = bit.band(raw.c_iflag, bit.bnot(mask_iflag))
  raw.c_oflag = bit.band(raw.c_oflag, bit.bnot(OPOST))
  raw.c_cc[VMIN] = 1
  raw.c_cc[VTIME] = 0
  if ffi.C.tcsetattr(0, TCSANOW, raw) ~= 0 then return nil end
  return saved
end

local function raw_off(saved)
  if saved then ffi.C.tcsetattr(0, TCSANOW, saved) end
end

local function print_results(results, env)
  if not results then return end
  for _, value in ipairs(results) do
    if value ~= nil then print(M.format(value, false)) end
  end
end

local function run_plain(env, history, limit, baseline)
  local pending = ""
  while true do
    io.write(pending == "" and "> " or "... ")
    io.flush()
    local line = io.read("*l")
    if not line then break end
    if pending == "" and (line == "exit" or line == "quit") then break end
    local command = pending == "" and M.run_command(line, env, false, baseline) or nil
    if command then
      print(command)
    elseif pending == "" and line == "?" then
      print("commands: who/%who, modules/%modules, exit/quit, ?; multiline blocks continue until balanced")
    else
      local code = pending == "" and line or (pending .. "\n" .. line)
      if M.incomplete(code) then
        pending = code
      else
        if code:match("%S") then add_history(history, code, limit) end
        local results, err = M.eval(code, env)
        if err then
          io.stderr:write(err, "\n")
        else
          print_results(results, env)
        end
        pending = ""
      end
    end
  end
end

local HELP = [[
Commands: who/%who, modules/%modules, exit/quit, ? for this help.
Ctrl-C cancels a line, Ctrl-D exits.
Editing: arrows, Home/End, Backspace/Delete, Ctrl-A/E/K/U/W, Ctrl-L.
Completion: Tab for globals, torch.* fields and :methods; _ is the last result.
Startup: ~/.luatorchrc (or LUATORCH_REPL_RC) runs before the banner.
Configuration: require("torch.repl").configure{ prompt=..., theme={...} }.
]]

function M.start(opts)
  opts = opts or {}
  local env = opts.env or _G
  local baseline = {}
  for key in pairs(env) do baseline[key] = true end
  M.configure(opts)
  local limit = settings.history_limit
  local path = settings.history_file or history_path()
  local rc = settings.rc_file
  if not rc then
    rc = os.getenv("LUATORCH_REPL_RC")
    if not rc then
      local home = os.getenv("HOME")
      rc = home and (home .. "/.luatorchrc") or nil
    end
  end
  local rc_ok, rc_err = M.load_rc(rc, env)
  if not rc_ok then io.stderr:write("luatorchrc: ", tostring(rc_err), "\n") end
  local no_banner = opts.no_banner or os.getenv("LUATORCH_REPL_NO_BANNER") == "1"
  local eval_code = opts.eval or os.getenv("LUATORCH_REPL_EVAL")
  if eval_code and eval_code ~= "" then
    local results, eval_err = M.eval(eval_code, env)
    if eval_err then
      io.stderr:write(tostring(eval_err), "\n")
      return false
    end
    for _, value in ipairs(results or {}) do
      if value ~= nil then print(M.format(value, false)) end
    end
    return true
  end
  local history = load_history(path, limit)
  local torch = rawget(env, "torch")
  if not no_banner then
    io.write("luatorch", torch and (" " .. tostring(torch.VERSION)) or "", " — ",
             jit and jit.version or _VERSION, "\n")
  end
  if not is_tty() then
    if not no_banner then io.write("plain input mode (no TTY); Ctrl-D exits.\n") end
    run_plain(env, history, limit, baseline)
    save_history(path, history, limit)
    return true
  end
  local saved = raw_on()
  if not saved then
    io.write("could not enter raw mode; plain input mode.\n")
    run_plain(env, history, limit, baseline)
    save_history(path, history, limit)
    return true
  end
  io.write(ESC .. "[?2004h")
  local ok, err = pcall(function()
    io.write(theme.prompt, "torch, tensor, Tensor and luafun globals loaded. Ctrl-D exits.", RESET, "\r\n")
    local buffer, cursor = "", 1
    local pending, pending_state = "", {}
    local history_index = #history + 1
    local saved_line = ""
    local last_tab = ""
    local last_cursor_row = 0
    local function prompt_text()
      return pending == "" and settings.prompt or settings.continuation
    end
    local function render()
      local prompt = prompt_text()
      local shown, state = M.highlight(buffer, pending_state)
      local width = math.max(20, terminal_width())
      local prompt_width = M.visual_width(prompt)
      local total = prompt_width + M.visual_width(buffer)
      local end_row = math.max(0, math.floor((total - 1) / width))
      local target_cell = prompt_width + M.visual_width(buffer:sub(1, cursor - 1)) - 1
      local target_row = math.max(0, math.floor(target_cell / width))
      local target_col = target_cell % width
      if last_cursor_row > 0 then
        io.write("\r", ESC .. "[" .. last_cursor_row .. "A")
      else
        io.write("\r")
      end
      io.write(ESC .. "[0J", theme.prompt, prompt, RESET, shown, "\r")
      if end_row > target_row then
        io.write(ESC .. "[" .. (end_row - target_row) .. "A")
      end
      if target_col > 0 then io.write(ESC .. "[" .. target_col .. "C") end
      last_cursor_row = target_row
      io.flush()
      return state
    end
    local function reset()
      buffer, cursor, pending, pending_state = "", 1, "", {}
      history_index = #history + 1
      saved_line = ""
      last_cursor_row = 0
    end
    local function insert(text)
      buffer = buffer:sub(1, cursor - 1) .. text .. buffer:sub(cursor)
      cursor = cursor + #text
    end
    local function token_start()
      local start = cursor
      while start > 1 do
        local c = buffer:sub(start - 1, start - 1)
        if not c:match("[%w_%./~%-]") then break end
        start = start - 1
      end
      return start
    end
    local function execute(code)
      execute(code)
    end
    local function submit()
      local line = buffer
      if pending == "" and (line == "exit" or line == "quit") then
        error("__EXIT__", 0)
      end
      local command = pending == "" and M.run_command(line, env, true, baseline) or nil
      if command then
        io.write("\r\n", command, "\r\n")
        reset()
        render()
        return
      end
      if pending == "" and line == "?" then
        io.write("\r\n", HELP)
        reset()
        render()
        return
      end
      local code = pending == "" and line or (pending .. "\n" .. line)
      if M.incomplete(code) then
        pending = code .. "\n"
        pending_state = select(2, M.highlight(code, {}))
        buffer, cursor = "", 1
        render()
        return
      end
      io.write("\r\n")
      if code:match("%S") then add_history(history, code, limit) end
      local results, eval_err = M.eval(code, env)
      if eval_err then
        io.write(theme.error, tostring(eval_err), RESET, "\r\n")
      else
        for _, value in ipairs(results) do
          if value ~= nil then io.write(M.format(value, true, terminal_width()), "\r\n") end
        end
      end
      reset()
      render()
    end
    while true do
      render()
      local c = io.stdin:read(1)
      if c == nil then break end
      local byte = c:byte(1)
      if byte == 13 or byte == 10 then
        local ok_submit, submit_err = pcall(submit)
        if not ok_submit then
          if tostring(submit_err) == "__EXIT__" then break end
          io.write("\r\n", theme.error, tostring(submit_err), RESET, "\r\n")
          reset()
        end
      elseif byte == 3 then -- Ctrl-C
        io.write("\r\n")
        reset()
      elseif byte == 4 then -- Ctrl-D
        if buffer == "" and pending == "" then break end
        io.write("\r\n")
        reset()
      elseif byte == 127 or byte == 8 then
        if cursor > 1 then
          local start = prev_char(buffer, cursor)
          buffer = buffer:sub(1, start - 1) .. buffer:sub(cursor)
          cursor = start
        end
      elseif byte == 9 then -- Tab
        local start = token_start()
        local prefix = buffer:sub(start, cursor - 1)
        local candidates = M.complete(prefix, env)
        if #candidates == 1 then
          buffer = buffer:sub(1, start - 1) .. candidates[1] .. buffer:sub(cursor)
          cursor = start + #candidates[1]
        elseif #candidates > 1 then
          local common = common_prefix(candidates)
          if #common > #prefix then
            buffer = buffer:sub(1, start - 1) .. common .. buffer:sub(cursor)
            cursor = start + #common
          else
            io.write("\r\n", table.concat(candidates, "  "), "\r\n")
          end
        end
      elseif byte == 1 then
        cursor = 1
      elseif byte == 5 then
        cursor = #buffer + 1
      elseif byte == 11 then
        buffer = buffer:sub(1, cursor - 1)
      elseif byte == 21 then
        buffer = buffer:sub(cursor)
        cursor = 1
      elseif byte == 12 then
        io.write(ESC .. "[2J", ESC .. "[H")
        last_cursor_row = 0
      elseif byte == 27 then
        local function read_escape()
          local seq = ""
          for _ = 1, 8 do
            local ch = io.stdin:read(1)
            if not ch then return seq end
            seq = seq .. ch
            local b = ch:byte(1)
            if #seq >= 2 and b >= 0x40 and b <= 0x7e then break end
          end
          return seq
        end
        local seq = read_escape()
        if seq == "[200~" then
          local parts = {}
          while true do
            local ch = io.stdin:read(1)
            if not ch then break end
            if ch == "\27" then
              local rest = read_escape()
              if rest == "[201~" then break end
              parts[#parts + 1] = "\27" .. rest
            else
              parts[#parts + 1] = ch
            end
          end
          local pasted = table.concat(parts):gsub("\r\n", "\n"):gsub("\r", "\n")
          if pasted:find("\n", 1, true) then
            execute(pasted)
          else
            insert(pasted)
          end
        elseif seq == "[A" then
          if history_index > 1 then
            if history_index == #history + 1 then saved_line = buffer end
            history_index = history_index - 1
            buffer, cursor = history[history_index], #history[history_index] + 1
          end
        elseif seq == "[B" then
          if history_index < #history then
            history_index = history_index + 1
            buffer, cursor = history[history_index], #history[history_index] + 1
          elseif history_index == #history then
            history_index = #history + 1
            buffer, cursor = saved_line, #saved_line + 1
          end
        elseif seq == "[C" then
          if cursor <= #buffer then cursor = next_char(buffer, cursor) end
        elseif seq == "[D" then
          if cursor > 1 then cursor = prev_char(buffer, cursor) end
        elseif seq == "[H" or seq == "[1~" or seq == "[7~" then
          cursor = 1
        elseif seq == "[F" or seq == "[4~" or seq == "[8~" then
          cursor = #buffer + 1
        elseif seq == "[3~" then
          if cursor <= #buffer then
            buffer = buffer:sub(1, cursor - 1) .. buffer:sub(next_char(buffer, cursor))
          end
        end
      elseif byte >= 32 then
        insert(c)
      end
    end
  end, debug.traceback)
  io.write(ESC .. "[?2004l")
  raw_off(saved)
  io.write(RESET, "\r\n")
  save_history(path, history, limit)
  if not ok then error(err, 0) end
  return true
end

return M
