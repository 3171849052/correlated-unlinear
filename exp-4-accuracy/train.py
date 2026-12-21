import os, time, json, math, gc, hashlib
from pathlib import Path
import numpy as np
import torch as t
from torch import nn
from transformers import BertForSequenceClassification
from opacus.grad_sample import GradSampleModuleFastGradientClipping as Ghost

out = Path("out")


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def data(name):
    return t.load("../../data/ag_news/" + name + ".pt", map_location="cpu")


def new(seed):
    t.manual_seed(seed)
    net = (
        BertForSequenceClassification.from_pretrained(
            "../../models/bert-tiny", num_labels=4, attn_implementation="eager"
        )
        .cuda()
        .train()
    )
    net.bert.embeddings.requires_grad_(False)
    return net, [p for p in net.parameters() if p.requires_grad]


# Coordinate weights generally do not factor into activation/backprop Grams.
# Reduce each layer immediately inside Opacus' first backward pass.
def weighted(layer, acts, bp):
    grads = Ghost.GRAD_SAMPLERS[type(layer)](layer, acts, bp)
    return {p: g.div_(p.scale).flatten(1).norm(dim=1) for p, g in grads.items()}


def setup(seed, method, lr):
    net, ps = new(seed)
    opt = t.optim.Adam(ps, lr=lr, fused=True)
    if method != "A":
        net = Ghost(net, loss_reduction="sum", max_grad_norm=1.0)
        if method == "D":
            net.NORM_SAMPLERS = {
                **net.NORM_SAMPLERS,
                nn.Linear: weighted,
                nn.LayerNorm: weighted,
            }
    t.cuda.manual_seed(seed + 1000)
    return net, ps, opt


def step(obj, idx, ds, size, c, d, z):
    net, ps, opt = obj
    if d:
        for p in ps:
            state = opt.state[p]
            p.scale = (
                (state["exp_avg_sq"] / (1 - 0.999**step.number)).sqrt().add_(d)
                if state
                else t.full_like(p, d)
            )
    opt.zero_grad(set_to_none=True)
    for i in idx.split(size):
        x, m, y = (v[i] for v in ds)
        losses = nn.functional.cross_entropy(
            net(input_ids=x, attention_mask=m).logits, y, reduction="none"
        )
        if c:
            saved = [p.grad for p in ps]
            opt.zero_grad(set_to_none=True)
            losses.sum().backward(retain_graph=True)
            norms = net.get_norm_sample().detach()
            weights = c / norms.clamp_min(c)
            for p, g in zip(ps, saved):
                p.grad = g
            net.disable_hooks()
            (losses * weights).sum().backward()
            net.enable_hooks()
        else:
            losses.sum().backward()
    if c:
        for p, v in zip(ps, z.split([p.numel() for p in ps])):
            v = v.view_as(p)
            if d:
                p.grad.addcmul_(v, p.scale, value=c)
            else:
                p.grad.add_(v, alpha=c)
    t._foreach_div_([p.grad for p in ps], len(idx))
    opt.step()
    step.number += 1


def noise(seed, method, width):
    n = 669 if seed == 42 else 705
    info = json.loads((out / "privacy.json").read_text())[int(n == 705)]
    path = out / f"{n}.npz"
    assert info["steps"] == n and sha(path) == info["hash"]
    iid = method == "B"
    s = info["multiplier"] * info["s_I" if iid else "s_M"]
    H = t.tensor(np.load(path)["H"], device="cuda", dtype=t.float32)
    rng = t.Generator(device="cuda").manual_seed(seed + 2000)
    z = t.empty((n, width), device="cuda")
    for block in z.split(16384, dim=1):
        u = t.randn(block.shape, generator=rng, device="cuda")
        block.copy_((u if iid else H @ u) * s)
    return z


def bench(gpu, barrier, sizes):
    t.cuda.set_device(gpu)
    ds = [v[:512].cuda() for v in data("train")]
    idx = t.arange(512, device="cuda")
    for method in "CDA":
        obj = setup(42, method, 0.0001)
        z = (
            noise(42, method, sum(p.numel() for p in obj[1]))
            if method != "A"
            else [None]
        )
        for size in sizes:
            t.cuda.empty_cache()
            t.cuda.reset_peak_memory_stats()
            step.number = 0
            # benchmark uses independent Adam state per size
            obj[2].state.clear()
            for count in (3, 15):
                barrier.wait(timeout=120)
                start = time.monotonic()
                for _ in range(count):
                    step(
                        obj,
                        idx,
                        ds,
                        size,
                        0.1 if method != "A" else None,
                        0.01 if method == "D" else None,
                        z[0],
                    )
                t.cuda.synchronize()
                elapsed = time.monotonic() - start
            print(
                gpu,
                method,
                size,
                round(count / elapsed, 3),
                t.cuda.max_memory_reserved() // 2**20,
                flush=True,
            )
        del obj, z
        gc.collect()


cache = {}


def run(job):
    method, lr, c, d, seed = job
    search = seed == 42
    if not search:
        assert (out / "selected.json").exists()
    if "train" not in cache:
        cache["train"] = [v.cuda() for v in data("train")]
    ds = cache["train"]
    if search:
        split = np.load(out / "split.npz")
        ids = t.from_numpy(split["train"])
        val = [v[split["val"]] for v in ds]
    else:
        ids = t.arange(120000)
        if "test" not in cache:
            assert (
                sha(Path("../../data/ag_news/test.pt"))
                == "7b5445b77b464fd790b356bf6aeda03b9db2ca4925122e79dce93b0b9850a620"
            )
            cache["test"] = [v.cuda() for v in data("test")]
        val = cache["test"]
    order = (
        ids[t.randperm(len(ids), generator=t.Generator().manual_seed(seed))]
        .cuda()
        .split(512)
    )
    assert (len(order), len(order[-1]), len(val[0])) == (
        (223, 336, 6000) if search else (235, 192, 7600)
    )
    obj = setup(seed, method, lr)
    net, ps, opt = obj
    key = (seed, method == "B")
    if c and cache.get("key") != key:
        cache.pop("z", None)
        cache["z"] = noise(seed, method, sum(p.numel() for p in ps))
        cache["key"] = key
    step.number = 0
    hits = []
    for epoch in range(3):
        for idx in order:
            step(obj, idx, ds, 512, c, d, cache["z"][step.number] if c else None)
        net.eval()
        with t.no_grad():
            logits = t.cat(
                [
                    net(input_ids=x, attention_mask=m).logits
                    for x, m in zip(val[0].split(512), val[1].split(512))
                ]
            )
            if (
                not t.isfinite(logits).all()
                or not t.stack([t.isfinite(p).all() for p in ps]).all()
            ):
                return hits, "diverged"
            hits.append(int((logits.argmax(1) == val[2]).sum()))
        print(t.cuda.current_device(), job, step.number, hits, flush=True)
        net.train()
    assert step.number == (669 if search else 705)
    return hits, "ok"
