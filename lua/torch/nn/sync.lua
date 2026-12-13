--
-- Single-process SyncBatchNorm compatibility.
--
local BatchNorm2d = require("torch.nn.normalization").BatchNorm2d

local SyncBatchNorm = {}

setmetatable(SyncBatchNorm, {
  __call = function(_, ...) return BatchNorm2d.new(...) end,
})

function SyncBatchNorm.convert_sync_batchnorm(module)
  return module
end

return { SyncBatchNorm = SyncBatchNorm }
