--
-- torch.utils
--
local utils = {
  data = require("torch.utils.data"),
  checkpoint = {
    checkpoint = function(fn, ...)
      if type(fn) ~= "function" then
        error("checkpoint expects a function", 2)
      end
      return fn(...)
    end,
  },
}

return utils
