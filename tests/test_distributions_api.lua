local torch = require("torch")

test("Normal log_prob and sampling", function()
  local normal = torch.distributions.Normal(torch.tensor({ 0.0, 1.0 }),
    torch.tensor({ 1.0, 2.0 }))
  local log_prob = normal:log_prob(torch.tensor({ 0.0, 1.0 }))
  assert_near(log_prob:get(1), -0.5 * math.log(2 * math.pi), 1e-5)
  local sample = normal:sample()
  assert_eq(sample:sizes(), { 2 })
  local shaped = normal:sample({ 3 })
  assert_eq(shaped:sizes(), { 3, 2 })
  assert_eq(normal:mean():sizes(), { 2 })
end)

test("Bernoulli/Uniform/Categorical sampling and log_prob", function()
  local bernoulli = torch.distributions.Bernoulli(torch.tensor({ 0.0, 1.0 }))
  assert_eq(bernoulli:sample():totable(), { 0, 1 })
  local uniform = torch.distributions.Uniform(torch.tensor({ 0.0 }),
    torch.tensor({ 2.0 }))
  local sample = uniform:sample()
  assert_true(sample:get(1) >= 0 and sample:get(1) < 2)
  local categorical = torch.distributions.Categorical(
    torch.tensor({ 0.0, 1.0, 0.0 }))
  assert_eq(categorical:sample():item(), 2)
  assert_near(categorical:log_prob(torch.tensor(2, { dtype = torch.int64 })):item(), 0, 1e-6)
  assert_error(function()
    torch.distributions.Normal(0, -1)
  end, "positive")
end)
