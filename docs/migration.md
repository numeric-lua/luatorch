# Migrating to luatorch

luatorch keeps Torch7 ergonomics and PyTorch semantics, with two deliberate
differences: all Lua dimensions/labels are **1-based**, and the build is
CPU-only unless a CUDA libtorch is supplied.

## From Torch7

| Torch7 | luatorch |
| --- | --- |
| `require 'torch'` | `local torch = require("torch")` (or `require("torch")()` for globals) |
| `torch.Tensor(2,3)` | `torch.Tensor(2, 3)` / `torch.zeros(2, 3)` |
| `x:size(1)` | `x:size(1)` (1-based) |
| `nn.Linear(10,5)` | `nn.Linear(10, 5)` |
| `criterion:forward(input,target)` | `criterion(input, target)` |
| `model:parameters()` | `model:parameters()` |
| `optim.sgd` | `optim.SGD(model:parameters(), {lr = ...})` |

Torch7 C extensions and the `torch.C` runtime are not supported.

## From PyTorch

| PyTorch | luatorch |
| --- | --- |
| 0-based dimensions/labels | **1-based** dimensions and class labels |
| `torch.tensor([1,2])` | `torch.tensor({1, 2})` |
| `x[0]` | `x[1]` |
| `nn.CrossEntropyLoss()(logits, y)` | same call, but `y` is 1-based |
| `x.to("cuda")` | errors: this build is CPU-only |
| complex tensors | experimental `torch.complex(real, imag)`; FFT also has a real/imag pair bridge |
| `torch.autograd.functional.jvp` | exact forward-mode AD, with finite-difference fallback |
| `torch.amp.autocast` | not implemented (no bfloat16); `GradScaler` is available |

## Training skeleton

```lua
local torch = require("torch")
local nn = require("torch.nn")
local optim = require("torch.optim")

local model = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
local optimizer = optim.Adam(model:parameters(), { lr = 1e-3 })
local criterion = nn.CrossEntropyLoss()

for epoch = 1, 10 do
  for inputs, targets in loader:iter() do
    optimizer:zero_grad()
    local loss = criterion(model(inputs), targets)
    loss:backward()
    optimizer:step()
  end
end
```

See `docs/nn.md`, `docs/data.md`, `docs/repl.md` and `docs/api.md` for the
complete surface.
