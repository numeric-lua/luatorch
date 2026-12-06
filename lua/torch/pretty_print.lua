--[[
  Adapted from luvit/pretty-print (deps/pretty-print.lua).

  Copyright 2014-2015 The Luvit Authors. All Rights Reserved.
  Licensed under the Apache License, Version 2.0.  See
  third_party/luvit-pretty-print/LICENSE and NOTICE.

  This adaptation removes the libuv/TTY and _G.print integration, makes key
  order deterministic, adds cycle/depth/item limits and keeps tables with a
  __tostring metamethod (luatorch tensors) on their native representation.
]]

local M = {}

local themes = {
  [16] = {
    property = "0;37", sep = "1;30", braces = "1;30",
    ["nil"] = "1;30", boolean = "0;33", number = "1;33", string = "0;32",
    quotes = "1;32", escape = "1;32", ["function"] = "0;35",
    thread = "1;35", table = "1;34", userdata = "1;36", cdata = "0;36",
    comment = "1;30",
  },
  [256] = {
    property = "38;5;253", braces = "38;5;247", sep = "38;5;240",
    ["nil"] = "38;5;244", boolean = "38;5;220", number = "38;5;202",
    string = "38;5;34", quotes = "38;5;40", escape = "38;5;46",
    ["function"] = "38;5;129", thread = "38;5;199", table = "38;5;27",
    userdata = "38;5;39", cdata = "38;5;69", comment = "38;5;244",
  },
}

local theme = {}
local use_colors = false
local current_width = 80

local function color(name)
  return "\27[" .. (theme[name] or "0") .. "m"
end

local function colorize(name, value)
  if not use_colors then return tostring(value) end
  return color(name) .. tostring(value) .. "\27[0m"
end

function M.color(name) return color(name) end
function M.colorize(name, value) return colorize(name, value) end
function M.strip(text) return (text:gsub("\27%[[^m]*m", "")) end

function M.loadColors(index)
  for key in pairs(theme) do theme[key] = nil end
  if index ~= nil then
    local source = themes[index]
    if source == nil then error("invalid pretty-print theme: " .. tostring(index)) end
    for key, value in pairs(source) do theme[key] = value end
    use_colors = true
  else
    use_colors = false
  end
  return theme
end

function M.setWidth(width)
  current_width = math.max(20, tonumber(width) or 80)
end

local function is_identifier(key)
  return type(key) == "string" and key:match("^[%a_][%w_]*$") ~= nil
end

local function sorted_keys(value)
  local keys = {}
  for key in pairs(value) do keys[#keys + 1] = key end
  table.sort(keys, function(a, b)
    local ta, tb = type(a), type(b)
    if ta ~= tb then
      local rank = { number = 1, string = 2, boolean = 3 }
      return (rank[ta] or 4) < (rank[tb] or 4)
    end
    if ta == "number" or ta == "string" then return a < b end
    return tostring(a) < tostring(b)
  end)
  return keys
end

local function array_count(value)
  local count, maximum = 0, 0
  for key in pairs(value) do
    if type(key) ~= "number" or key < 1 or key % 1 ~= 0 then return nil end
    count = count + 1
    if key > maximum then maximum = key end
  end
  if count == 0 then return 0 end
  if maximum ~= count then return nil end
  for index = 1, count do
    if value[index] == nil then return nil end
  end
  return count
end

local special = {
  [7] = "a", [8] = "b", [9] = "t", [10] = "n", [11] = "v", [12] = "f",
  [13] = "r", [92] = "\\", [39] = "'", [34] = '"',
}

local function escape_string(value, quote)
  local out = {}
  for index = 1, #value do
    local byte = value:byte(index)
    local escaped = special[byte]
    if escaped then
      out[#out + 1] = "\\" .. escaped
    elseif byte < 32 or byte > 126 then
      out[#out + 1] = string.format("\\%03d", byte)
    else
      out[#out + 1] = string.char(byte)
    end
  end
  return table.concat(out)
end

local function styled(plain, style)
  return { plain = plain, ansi = colorize(style, plain) }
end

local function concat(parts, separator)
  local plain, ansi = {}, {}
  for index, part in ipairs(parts) do
    if index > 1 and separator then
      plain[#plain + 1] = separator
      ansi[#ansi + 1] = colorize("sep", separator)
    end
    plain[#plain + 1] = part.plain
    ansi[#ansi + 1] = part.ansi
  end
  return { plain = table.concat(plain), ansi = table.concat(ansi) }
end

local function render_scalar(value)
  local kind = type(value)
  if kind == "string" then
    local quote = "'"
    if value:find("'", 1, true) and not value:find('"', 1, true) then quote = '"' end
    return {
      plain = quote .. escape_string(value, quote) .. quote,
      ansi = colorize("quotes", quote) .. colorize("string", escape_string(value, quote)) ..
        colorize("quotes", quote),
    }
  elseif kind == "nil" then
    return styled("nil", "nil")
  elseif kind == "boolean" or kind == "number" or kind == "function" or
         kind == "thread" or kind == "userdata" then
    return styled(tostring(value), kind)
  end
  return styled(tostring(value), "comment")
end

local function render_value(value, state, depth, indent)
  if type(value) ~= "table" then return render_scalar(value) end
  local metatable = getmetatable(value)
  if metatable and rawget(metatable, "__tostring") then
    local ok, text = pcall(tostring, value)
    return styled(ok and text or "<unprintable>", "table")
  end
  if state.seen[value] then return styled("<cycle>", "comment") end
  if depth >= state.max_depth then return styled("<max depth>", "comment") end
  state.seen[value] = true
  local count = array_count(value)
  local keys = count == nil and sorted_keys(value) or nil
  local total = count ~= nil and count or #keys
  if total == 0 then
    state.seen[value] = nil
    return { plain = "{}", ansi = colorize("braces", "{}") }
  end
  local limit = math.min(total, state.max_items)
  local entries = {}
  for index = 1, limit do
    local key, rendered
    if count ~= nil then
      rendered = render_value(value[index], state, depth + 1, indent + 2)
      entries[#entries + 1] = rendered
    else
      key = keys[index]
      local key_text
      if is_identifier(key) then
        key_text = styled(key, "property")
      else
        key_text = {
          plain = "[" .. render_scalar(key).plain .. "]",
          ansi = colorize("braces", "[") .. render_scalar(key).ansi ..
            colorize("braces", "]"),
        }
      end
      rendered = render_value(value[key], state, depth + 1, indent + 2)
      local separator = { plain = " = ", ansi = colorize("sep", " = ") }
      entries[#entries + 1] = {
        plain = key_text.plain .. separator.plain .. rendered.plain,
        ansi = key_text.ansi .. separator.ansi .. rendered.ansi,
      }
    end
  end
  if total > limit then
    entries[#entries + 1] = styled("... (" .. total .. " items)", "comment")
  end
  local compact = concat(entries, ", ")
  local fits = not compact.plain:find("\n", 1, true) and
    (indent + #compact.plain + 4 <= current_width)
  if fits then
    state.seen[value] = nil
    return {
      plain = "{ " .. compact.plain .. " }",
      ansi = colorize("braces", "{ ") .. compact.ansi .. colorize("braces", " }"),
    }
  end
  local lines = {}
  for index, entry in ipairs(entries) do
    lines[#lines + 1] = string.rep("  ", indent / 2 + 1) .. entry.plain
  end
  local plain = "{\n" .. table.concat(lines, ",\n") .. ",\n" ..
    string.rep("  ", indent / 2) .. "}"
  local ansi_lines = {}
  for index, entry in ipairs(entries) do
    ansi_lines[#ansi_lines + 1] = string.rep("  ", indent / 2 + 1) .. entry.ansi ..
      colorize("sep", ",")
  end
  local ansi = colorize("braces", "{\n") .. table.concat(ansi_lines, "\n") .. "\n" ..
    string.rep("  ", indent / 2) .. colorize("braces", "}")
  state.seen[value] = nil
  return { plain = plain, ansi = ansi }
end

function M.dump(value, opts, nocolor)
  local color
  if type(opts) == "boolean" or opts == nil then
    color = not nocolor
    opts = {}
  else
    if type(opts) ~= "table" then opts = {} end
    color = opts.color
    if color == nil then color = not opts.nocolor end
  end
  local previous_colors = use_colors
  local previous_width = current_width
  use_colors = color and true or false
  if opts.width then current_width = math.max(20, opts.width) end
  local state = {
    seen = {},
    max_depth = opts.max_depth or 5,
    max_items = opts.max_items or 100,
  }
  local result = render_value(value, state, 0, 0)
  use_colors = previous_colors
  current_width = previous_width
  return result.ansi
end

function M.pretty(value, opts) return M.dump(value, opts) end
function M.prettyPrint(...)
  local count = select("#", ...)
  local values = { ... }
  for index = 1, count do values[index] = M.dump(values[index]) end
  io.write(table.concat(values, "\t"), "\n")
end

M.loadColors(256)

return M
