"""Independent normalization check using the real tail indices and reset weights."""

from train import new, setup, order, batch, params, B, t, flat
from train import train, ce

idx = order[-(len(order) % B) :]
assert len(idx) == 192
net = new(True)
P = params(net)
ref = 0
for i in idx:
    x, m, y = [v[i : i + 1].cuda() for v in train]
    z = net(input_ids=x, attention_mask=m).logits
    u = flat(t.autograd.grad(ce(z, y), P))
    ref = ref + u / (u.norm() + 1e-6).clamp_min(1) / B
for size in [512, 70]:
    obj = setup(new(True))
    batch(obj, idx, size)
    grad = flat([p.grad for p in params(obj[0])])
    print(size, len(idx), float((grad - ref).norm()), float(ref.norm()))
    t.testing.assert_close(grad, ref, atol=1e-10, rtol=1e-6)
