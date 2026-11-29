"""
Sanity checks for BitLinear (BitNet, arXiv:2310.11453) in isolation and inside a tiny GPT.
Run: python3 test_bitlinear.py
"""

import torch
from model import GPT, GPTConfig, BitLinear

torch.manual_seed(0)
failures = 0

def check(name, condition, detail=""):
    global failures
    status = "PASS" if condition else "FAIL"
    if not condition:
        failures += 1
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))

# 1. W1A8 weights take exactly two values, +beta and -beta, with beta = mean|W|
layer = BitLinear(64, 32, weight_bits=1)
w = layer.weight.detach()
wq = layer.quantize_weights(w)
values = torch.unique(wq)
beta = w.abs().mean()
check("1-bit weights have exactly two values", len(values) == 2, f"values={values.tolist()}")
check("those values are +beta and -beta, beta = mean|W|",
      torch.allclose(values, torch.stack([-beta, beta])), f"beta={beta.item():.6f}")

# 2. Zero-meaning: shifting all weights by a constant must not change the sign pattern
w64 = w.double()
pattern = layer.quantize_weights(w64) > 0
shifted_pattern = layer.quantize_weights(w64 + 0.5) > 0
check("sign pattern is invariant to a constant shift (weights are zero-meaned)",
      torch.equal(pattern, shifted_pattern))
check("roughly half the weights are +1 after centering",
      0.4 < pattern.float().mean().item() < 0.6, f"fraction +1 = {pattern.float().mean().item():.3f}")

# 3. 8-bit grids: activations and W8A8 weights land on integer levels in [-127, 127]
x = torch.randn(4, 16, 64)
xq = layer.quantize_activations(x)
levels = xq * layer.Qb / x.abs().max()
check("activations land on integer levels", torch.allclose(levels, levels.round(), atol=1e-4))
check("activation levels stay within [-127, 127]",
      levels.round().abs().max().item() <= 127, f"used {torch.unique(levels.round()).numel()} levels")

layer8 = BitLinear(64, 32, weight_bits=8)
w8 = layer8.weight.detach()
w8_levels = layer8.quantize_weights(w8) / (w8.abs().max() / 127)
check("8-bit weights land on integer levels in [-127, 127]",
      torch.allclose(w8_levels, w8_levels.round(), atol=1e-4) and w8_levels.round().abs().max().item() <= 127)

# 4. Forward and backward: correct shape, no NaN/inf
for bits in (1, 8):
    lyr = BitLinear(64, 32, weight_bits=bits)
    inp = torch.randn(4, 16, 64, requires_grad=True)
    out = lyr(inp)
    out.pow(2).mean().backward()
    check(f"W{bits}A8 forward: shape matches nn.Linear and values are finite",
          out.shape == (4, 16, 32) and torch.isfinite(out).all().item())
    # 5. Straight-through estimator: gradients reach the full-precision latent weights and the input
    grad = lyr.weight.grad
    check(f"W{bits}A8 STE: latent weights get finite, non-zero gradients",
          grad is not None and torch.isfinite(grad).all().item() and grad.abs().sum().item() > 0,
          f"grad norm={grad.norm().item():.4f}")
    check(f"W{bits}A8 STE: gradient flows back to the input",
          inp.grad is not None and inp.grad.abs().sum().item() > 0)

# 6. Options used for post-training quantization (ptq_eval.py): 4-bit weights, no activation quantization, no SubLN
layer4 = BitLinear(64, 32, weight_bits=4)
w4 = layer4.weight.detach()
w4_levels = layer4.quantize_weights(w4) / (w4.abs().max() / 7)
check("4-bit weights land on integer levels in [-7, 7]",
      torch.allclose(w4_levels, w4_levels.round(), atol=1e-4) and w4_levels.round().abs().max().item() <= 7,
      f"used {torch.unique(w4_levels.round()).numel()} levels")

x = torch.randn(4, 16, 64)
with torch.no_grad():
    default = BitLinear(64, 32, weight_bits=1)
    ln_x = torch.nn.functional.layer_norm(x, (64,))
    expected = torch.nn.functional.linear(default.quantize_activations(ln_x), default.quantize_weights(default.weight))
    check("default BitLinear = SubLN, then 8-bit activations, then 1-bit weights (unchanged)",
          torch.allclose(default(x), expected, atol=1e-5))

    no_ln = BitLinear(64, 32, weight_bits=1, sub_ln=False)
    no_ln.load_state_dict(default.state_dict())
    expected = torch.nn.functional.linear(no_ln.quantize_activations(x), no_ln.quantize_weights(no_ln.weight))
    check("sub_ln=False skips SubLN, keeps the quantizers", torch.allclose(no_ln(x), expected, atol=1e-5))

    weights_only = BitLinear(64, 32, weight_bits=1, act_bits=None, sub_ln=False)
    weights_only.load_state_dict(default.state_dict())
    expected = torch.nn.functional.linear(x, weights_only.quantize_weights(weights_only.weight))
    check("act_bits=None leaves activations unquantized", torch.allclose(weights_only(x), expected, atol=1e-5))

    fp = torch.nn.Linear(64, 32, bias=False)
    w8_only = BitLinear(64, 32, bias=False, weight_bits=8, act_bits=None, sub_ln=False)
    w8_only.load_state_dict(fp.state_dict())
    rel_err = ((w8_only(x) - fp(x)).norm() / fp(x).norm()).item()
    check("nn.Linear weights load into BitLinear; 8-bit weights stay within 1% of it", rel_err < 0.01,
          f"relative error {rel_err:.5f}")

# 7. Full tiny GPT: loss goes down on a fixed batch for every variant
batch = torch.randint(0, 65, (8, 33))
inputs, targets = batch[:, :-1].contiguous(), batch[:, 1:].contiguous()
for quant in ("fp", "w8a8", "w1a8"):
    torch.manual_seed(0)
    model = GPT(GPTConfig(block_size=32, vocab_size=65, n_layer=2, n_head=2, n_embd=64,
                          bias=False, dropout=0.0, quant=quant))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    _, first_loss = model(inputs, targets)
    for _ in range(30):
        _, loss = model(inputs, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    check(f"tiny GPT ({quant}) learns: loss decreases over 30 steps",
          loss.item() < first_loss.item(), f"{first_loss.item():.3f} -> {loss.item():.3f}")

print(f"\n{'All checks passed.' if failures == 0 else f'{failures} check(s) FAILED.'}")
raise SystemExit(1 if failures else 0)
