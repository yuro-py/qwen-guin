import argparse
import math
import os
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import triton
    import triton.language as tl
    HAS_TRITON = torch.cuda.is_available()
except ImportError:
    HAS_TRITON = False

MODEL = "Qwen/Qwen3-0.6B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32

SEED = 0
WARMUP_TOKENS = 8
BLOCK_SIZE = 16
SAFETY_MARGIN_MB = 256
MB = 1024 ** 2


# ---------------------------------------------------------------------------
# Triton kernels (paged attention + int8 KV quantization)
# ---------------------------------------------------------------------------
if HAS_TRITON:

    @triton.jit(do_not_specialize=["seq_len"])
    def paged_decode_kernel(
        Q, K, V, KS, VS, O, TABLE, seq_len, scale,
        stride_qh, stride_kb, stride_kh, stride_kt,
        stride_vb, stride_vh, stride_vt,
        stride_sb, stride_sh, stride_st, stride_oh,
        GROUP: tl.constexpr, BLOCK: tl.constexpr, HEAD_DIM: tl.constexpr, QUANT: tl.constexpr,
    ):
        h = tl.program_id(0)
        kvh = h // GROUP
        offs_d = tl.arange(0, HEAD_DIM)
        offs_t = tl.arange(0, BLOCK)
        q = tl.load(Q + h * stride_qh + offs_d).to(tl.float32)
        m = tl.zeros([1], dtype=tl.float32) - float("inf")
        l = tl.zeros([1], dtype=tl.float32)
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
        num_blocks = tl.cdiv(seq_len, BLOCK)
        for b in range(0, num_blocks):
            blk = tl.load(TABLE + b).to(tl.int64)
            tok = b * BLOCK + offs_t
            valid = tok < seq_len
            k_ptrs = K + blk * stride_kb + kvh * stride_kh + offs_t[:, None] * stride_kt + offs_d[None, :]
            k = tl.load(k_ptrs, mask=valid[:, None], other=0).to(tl.float32)
            s = tl.sum(k * q[None, :], axis=1) * scale
            if QUANT:
                ks = tl.load(KS + blk * stride_sb + kvh * stride_sh + offs_t * stride_st, mask=valid, other=0.0)
                s = s * ks
            s = tl.where(valid, s, float("-inf"))
            m_new = tl.maximum(m, tl.max(s, axis=0))
            p = tl.exp(s - m_new)
            alpha = tl.exp(m - m_new)
            l = l * alpha + tl.sum(p, axis=0)
            pv = p
            if QUANT:
                vs = tl.load(VS + blk * stride_sb + kvh * stride_sh + offs_t * stride_st, mask=valid, other=0.0)
                pv = p * vs
            v_ptrs = V + blk * stride_vb + kvh * stride_vh + offs_t[:, None] * stride_vt + offs_d[None, :]
            v = tl.load(v_ptrs, mask=valid[:, None], other=0).to(tl.float32)
            acc = acc * alpha + tl.sum(pv[:, None] * v, axis=0)
            m = m_new
        out = acc / l
        tl.store(O + h * stride_oh + offs_d, out)

    @triton.jit
    def kv_quant_write_kernel(
        K, V, KP, VP, KS, VS, BLK, OFF,
        stride_ih, stride_it,
        stride_pb, stride_ph, stride_pt,
        stride_sb, stride_sh, stride_st,
        HEAD_DIM: tl.constexpr,
    ):
        t = tl.program_id(0)
        h = tl.program_id(1)
        offs = tl.arange(0, HEAD_DIM)
        blk = tl.load(BLK + t).to(tl.int64)
        off = tl.load(OFF + t).to(tl.int64)
        src = h * stride_ih + t * stride_it + offs
        dst = blk * stride_pb + h * stride_ph + off * stride_pt + offs
        sdst = blk * stride_sb + h * stride_sh + off * stride_st

        k = tl.load(K + src)
        k_scale = tl.maximum(tl.max(tl.abs(k), axis=0), 1e-8) / 127.0
        kq = k / k_scale
        kq = tl.where(kq >= 0, kq + 0.5, kq - 0.5)
        tl.store(KP + dst, kq.to(tl.int8))
        tl.store(KS + sdst, k_scale)

        v = tl.load(V + src)
        v_scale = tl.maximum(tl.max(tl.abs(v), axis=0), 1e-8) / 127.0
        vq = v / v_scale
        vq = tl.where(vq >= 0, vq + 0.5, vq - 0.5)
        tl.store(VP + dst, vq.to(tl.int8))
        tl.store(VS + sdst, v_scale)


def triton_paged_decode(q, cache, i, seq_len):
    heads, head_dim = q.shape[1], q.shape[-1]
    kp, vp = cache.kp[i], cache.vp[i]
    kv_heads, block = kp.shape[1], kp.shape[2]
    q2 = q[0, :, 0, :].contiguous()
    out = torch.empty_like(q2)
    if cache.quant:
        ks, vs = cache.ks[i], cache.vs[i]
        s_strides = (ks.stride(0), ks.stride(1), ks.stride(2))
    else:
        ks, vs = kp, vp
        s_strides = (0, 0, 0)
    paged_decode_kernel[(heads,)](
        q2, kp, vp, ks, vs, out, cache.table_t, seq_len, head_dim ** -0.5,
        q2.stride(0), kp.stride(0), kp.stride(1), kp.stride(2),
        vp.stride(0), vp.stride(1), vp.stride(2),
        s_strides[0], s_strides[1], s_strides[2], out.stride(0),
        GROUP=heads // kv_heads, BLOCK=block, HEAD_DIM=head_dim, QUANT=cache.quant,
    )
    return out.view(1, heads, 1, head_dim)


def triton_kv_quant_write(cache, i, k, v):
    kv_heads, n, head_dim = k.shape[1], k.shape[2], k.shape[3]
    kc = k[0].contiguous()
    vc = v[0].contiguous()
    kp, ks = cache.kp[i], cache.ks[i]
    kv_quant_write_kernel[(n, kv_heads)](
        kc, vc, kp, cache.vp[i], ks, cache.vs[i], cache.blk, cache.off,
        kc.stride(0), kc.stride(1),
        kp.stride(0), kp.stride(1), kp.stride(2),
        ks.stride(0), ks.stride(1), ks.stride(2),
        HEAD_DIM=head_dim,
    )


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def available_memory():
    if DEVICE == "cuda":
        return torch.cuda.mem_get_info()[0]
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return None


# ---------------------------------------------------------------------------
# KV caches
# ---------------------------------------------------------------------------
class ContiguousCache:
    def __init__(self, layers):
        self.k = [None] * layers
        self.v = [None] * layers
        self.length = 0

    def begin(self, n):
        pass

    def update(self, i, k, v):
        if self.k[i] is None:
            self.k[i], self.v[i] = k, v
        else:
            self.k[i] = torch.cat([self.k[i], k], dim=-2)
            self.v[i] = torch.cat([self.v[i], v], dim=-2)
        return self.k[i], self.v[i]

    def advance(self, n):
        self.length += n

    def blocks_used(self):
        return None

    def kv_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.k + self.v)


class BlockAllocator:
    def __init__(self, num_blocks):
        self.free = list(range(num_blocks - 1, -1, -1))

    def alloc(self):
        if not self.free:
            raise RuntimeError("KV block pool exhausted")
        return self.free.pop()


class PagedCache:
    quant = False

    def __init__(self, layers, kv_heads, head_dim, num_blocks, block_size, dtype, device):
        shape = (num_blocks, kv_heads, block_size, head_dim)
        self.kp = [torch.empty(shape, dtype=dtype, device=device) for _ in range(layers)]
        self.vp = [torch.empty(shape, dtype=dtype, device=device) for _ in range(layers)]
        self.allocator = BlockAllocator(num_blocks)
        self.block_size = block_size
        self.device = device
        self.table = []
        self.table_t = None
        self.length = 0
        self.blk = None
        self.off = None

    def begin(self, n):
        need = math.ceil((self.length + n) / self.block_size) - len(self.table)
        for _ in range(need):
            self.table.append(self.allocator.alloc())
        if need > 0 or self.table_t is None:
            self.table_t = torch.tensor(self.table, dtype=torch.long, device=self.device)
        pos = torch.arange(self.length, self.length + n, device=self.device)
        self.blk = self.table_t[pos // self.block_size]
        self.off = pos % self.block_size

    def write(self, i, k, v):
        self.kp[i][self.blk, :, self.off] = k[0].transpose(0, 1)
        self.vp[i][self.blk, :, self.off] = v[0].transpose(0, 1)

    def update(self, i, k, v):
        self.write(i, k, v)
        total = self.length + k.shape[-2]
        heads, hd = k.shape[1], k.shape[-1]
        kk = self.kp[i][self.table_t].permute(1, 0, 2, 3).reshape(heads, -1, hd)[:, :total]
        vv = self.vp[i][self.table_t].permute(1, 0, 2, 3).reshape(heads, -1, hd)[:, :total]
        return kk.unsqueeze(0), vv.unsqueeze(0)

    def advance(self, n):
        self.length += n

    def blocks_used(self):
        return len(self.table)

    def kv_bytes(self):
        pools = self.kp + self.vp
        if self.quant:
            pools = pools + self.ks + self.vs
        return sum(t.numel() * t.element_size() for t in pools)


class TritonPagedCache(PagedCache):
    def __init__(self, layers, kv_heads, head_dim, num_blocks, block_size, dtype, device, quant=False):
        super().__init__(
            layers, kv_heads, head_dim, num_blocks, block_size,
            torch.int8 if quant else dtype, device,
        )
        self.quant = quant
        if quant:
            sshape = (num_blocks, kv_heads, block_size)
            self.ks = [torch.empty(sshape, dtype=torch.float32, device=device) for _ in range(layers)]
            self.vs = [torch.empty(sshape, dtype=torch.float32, device=device) for _ in range(layers)]

    def update(self, i, k, v):
        if self.quant:
            triton_kv_quant_write(self, i, k, v)
        else:
            self.write(i, k, v)
        if k.shape[-2] > 1:
            return k, v
        return None, None

    def attend(self, i, q):
        return triton_paged_decode(q, self, i, self.length + 1)


# ---------------------------------------------------------------------------
# Qwen3 forward
# ---------------------------------------------------------------------------
class Qwen3:
    def __init__(self, state_dict, config):
        self.w = state_dict
        self.hidden = config.hidden_size
        self.layers = config.num_hidden_layers
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.intermediate = state_dict["model.layers.0.mlp.gate_proj.weight"].shape[0]
        self.vocab = state_dict["model.embed_tokens.weight"].shape[0]
        self.eps = config.rms_norm_eps
        self.max_positions = config.max_position_embeddings
        theta = config.rope_parameters["rope_theta"]
        self.inv_freq = 1.0 / theta ** (
            torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim
        )

    def norm(self, x, weight):
        return F.rms_norm(x, (x.shape[-1],), weight=weight, eps=self.eps)

    def rope(self, x, offset):
        pos = torch.arange(offset, offset + x.shape[-2], device=x.device, dtype=torch.float32)
        angles = pos[:, None] * self.inv_freq.to(x.device)[None, :]
        emb = torch.cat([angles, angles], dim=-1)
        cos, sin = emb.cos()[None, None], emb.sin()[None, None]
        x1, x2 = x.chunk(2, dim=-1)
        return x * cos.to(x.dtype) + torch.cat([-x2, x1], dim=-1) * sin.to(x.dtype)

    def forward(self, input_ids, cache):
        w = self.w
        x = F.embedding(input_ids, w["model.embed_tokens.weight"])
        batch, seq_len, _ = x.shape
        past_len = cache.length
        total = past_len + seq_len
        cache.begin(seq_len)
        mask = None
        if seq_len > 1:
            mask = torch.tril(torch.ones(total, total, device=x.device, dtype=torch.bool))[past_len:][None, None]
        for i in range(self.layers):
            layer = f"model.layers.{i}"
            residual = x
            x = self.norm(x, w[f"{layer}.input_layernorm.weight"])
            q = self.rope(
                self.norm(
                    F.linear(x, w[f"{layer}.self_attn.q_proj.weight"]).view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2),
                    w[f"{layer}.self_attn.q_norm.weight"],
                ), past_len,
            )
            k = self.rope(
                self.norm(
                    F.linear(x, w[f"{layer}.self_attn.k_proj.weight"]).view(batch, seq_len, self.kv_heads, self.head_dim).transpose(1, 2),
                    w[f"{layer}.self_attn.k_norm.weight"],
                ), past_len,
            )
            v = F.linear(x, w[f"{layer}.self_attn.v_proj.weight"]).view(batch, seq_len, self.kv_heads, self.head_dim).transpose(1, 2)
            k_all, v_all = cache.update(i, k, v)
            if k_all is None:
                attn = cache.attend(i, q)
            else:
                attn = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask, enable_gqa=True)
            attn = attn.transpose(1, 2).reshape(batch, seq_len, -1)
            x = residual + F.linear(attn, w[f"{layer}.self_attn.o_proj.weight"])
            residual = x
            x = self.norm(x, w[f"{layer}.post_attention_layernorm.weight"])
            gate = F.linear(x, w[f"{layer}.mlp.gate_proj.weight"])
            up = F.linear(x, w[f"{layer}.mlp.up_proj.weight"])
            x = residual + F.linear(F.silu(gate) * up, w[f"{layer}.mlp.down_proj.weight"])
        cache.advance(seq_len)
        x = self.norm(x[:, -1:], w["model.norm.weight"])
        return F.linear(x, w["model.embed_tokens.weight"])


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
def sample(logits, temperature, top_k_frac, top_p):
    if temperature is None or temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)

    logits = logits / temperature

    if top_k_frac is not None and 0.0 < top_k_frac < 1.0:
        k = max(1, int(top_k_frac * logits.size(-1)))
        vals, _ = torch.topk(logits, k, dim=-1)
        logits = logits.masked_fill(logits < vals[..., -1:], float("-inf"))

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cumprobs = probs.cumsum(dim=-1)
        remove = cumprobs - probs > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


# ---------------------------------------------------------------------------
# FLOPs estimation (achieved)
# ---------------------------------------------------------------------------
def estimate_flops(model, prompt_len, n_new):
    L = model.layers
    h = model.hidden
    hd = model.head_dim
    nh = model.heads
    nkv = model.kv_heads
    inter = model.intermediate
    V = model.vocab

    p = prompt_len
    causal_pairs = p * (p + 1) // 2
    prefill = L * (
        2 * p * h * hd * (nh + 2 * nkv)   # QKV projections
        + 4 * nh * hd * causal_pairs       # QK^T + AV (causal)
        + 2 * p * nh * hd * h              # O projection
        + 6 * p * h * inter                # MLP
    ) + 2 * h * V                          # output head (last token)

    decode = 0
    for i in range(n_new):
        lq = p + i
        decode += L * (
            2 * h * hd * (nh + 2 * nkv)
            + 4 * nh * hd * lq
            + 2 * nh * hd * h
            + 6 * h * inter
        ) + 2 * h * V

    return prefill + decode


# ---------------------------------------------------------------------------
# Memory sizing / mode selection
# ---------------------------------------------------------------------------
def kv_need(model, kind, total_tokens):
    elem = torch.empty(0, dtype=DTYPE).element_size()
    padded = math.ceil(total_tokens / BLOCK_SIZE) * BLOCK_SIZE
    if kind == "int8":
        return padded * 2 * model.layers * model.kv_heads * (model.head_dim + 4)
    per_token = 2 * model.layers * model.kv_heads * model.head_dim * elem
    if kind == "contiguous":
        return total_tokens * per_token + 2 * model.kv_heads * model.head_dim * total_tokens * elem
    return padded * per_token


def fit_modes(model, prompt_len, max_new, modes):
    total = prompt_len + max_new
    if total > model.max_positions:
        raise RuntimeError(
            f"Requested length {total} tokens exceeds the model context limit of {model.max_positions}"
        )
    free = available_memory()
    margin = SAFETY_MARGIN_MB * MB
    runnable, needs = [], {}
    for name, kind in modes:
        need = kv_need(model, kind, total) + margin
        needs[name] = need
        if free is None or need <= free:
            runnable.append((name, kind))
        else:
            print(f"Skipping {name}: needs about {need / MB:.0f} MB, only {free / MB:.0f} MB free")
    if not runnable:
        raise RuntimeError(
            f"Requested length needs at least {min(needs.values()) / MB:.0f} MB for KV cache and buffers, "
            f"but only {free / MB:.0f} MB is free on {DEVICE.upper()}"
        )
    return runnable, needs, free


def make_cache(kind, model, total_tokens):
    if kind == "contiguous":
        return ContiguousCache(model.layers)
    num_blocks = math.ceil(total_tokens / BLOCK_SIZE)
    args = (model.layers, model.kv_heads, model.head_dim, num_blocks, BLOCK_SIZE, DTYPE, DEVICE)
    if kind == "paged":
        return PagedCache(*args)
    return TritonPagedCache(*args, quant=(kind == "int8"))


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
def generate(model, input_ids, cache, max_new, eos_id, base_mem, args):
    tokens = []
    sync()
    start = time.perf_counter()
    with torch.no_grad():
        logits = model.forward(input_ids, cache)
        nxt = sample(logits[:, -1], args.temperature, args.top_k, args.top_p)
        sync()
        ttft = time.perf_counter() - start
        tokens.append(nxt)
        while len(tokens) < max_new and nxt.item() != eos_id:
            logits = model.forward(nxt, cache)
            nxt = sample(logits[:, -1], args.temperature, args.top_k, args.top_p)
            tokens.append(nxt)
        sync()
    latency = time.perf_counter() - start
    n = len(tokens)
    decode_time = latency - ttft
    peak = (torch.cuda.max_memory_allocated() - base_mem) / MB if DEVICE == "cuda" else None
    metrics = {
        "tokens": n,
        "ttft_ms": ttft * 1000,
        "latency_s": latency,
        "throughput_tps": n / latency,
        "itl_ms": decode_time / (n - 1) * 1000 if n > 1 else float("nan"),
        "peak_mb": peak,
        "kv_mb": cache.kv_bytes() / MB,
        "blocks": cache.blocks_used(),
        "tflops": float("nan"),
    }
    return torch.cat(tokens, dim=1), metrics


def run(kind, model, input_ids, max_new, eos_id, seed, args):
    total = input_ids.shape[1] + max_new
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
    else:
        base_mem = 0
    cache = make_cache(kind, model, total)
    torch.manual_seed(seed)
    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(seed)
    out, metrics = generate(model, input_ids, cache, max_new, eos_id, base_mem, args)
    flops = estimate_flops(model, input_ids.shape[1], metrics["tokens"])
    metrics["tflops"] = flops / metrics["latency_s"] / 1e12
    del cache
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return out, metrics


def compare_outputs(ref, other):
    n = min(ref.shape[1], other.shape[1])
    diff = (ref[0, :n] != other[0, :n]).nonzero()
    if len(diff) == 0:
        if ref.shape[1] == other.shape[1]:
            return "identical"
        return f"equal prefix, lengths {ref.shape[1]} vs {other.shape[1]}"
    return f"diverges at token {diff[0].item()} of {n}"


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
EMPTY_METRICS = {
    "tokens": None, "ttft_ms": None, "latency_s": None, "throughput_tps": None,
    "itl_ms": None, "peak_mb": None, "kv_mb": None, "blocks": None, "tflops": None,
}


def cell(value, spec):
    if value is None:
        return "-"
    if isinstance(value, float) and value != value:
        return "-"
    return format(value, spec)


def delta_cell(x, y, lower_better):
    if x is None or y is None or x != x or y != y or x == 0:
        return "-"
    change = (y - x) / x * 100
    if abs(change) < 0.05:
        return "0.0% (equal)"
    better = (change < 0) == lower_better
    return f"{change:+.1f}% ({'better' if better else 'worse'})"


def print_benchmarks(names, results):
    metrics = [
        ("Tokens generated", "tokens", "d", None),
        ("TTFT (ms)", "ttft_ms", ".2f", True),
        ("Total latency (s)", "latency_s", ".3f", True),
        ("Throughput (tok/s)", "throughput_tps", ".2f", False),
        ("ITL (ms)", "itl_ms", ".3f", True),
        ("KV cache memory (MB)", "kv_mb", ".1f", True),
        ("Peak FLOPS (TFLOPS)", "tflops", ".4f", False),
        ("Peak extra memory (MB)", "peak_mb", ".1f", True),
    ]
    width = 28 + 16 * len(names)
    print("\n" + "=" * width)
    print("Benchmarks")
    print("=" * width)
    print(f"{'Metric':<28}" + "".join(f"{n:>16}" for n in names))
    print("-" * width)
    for label, key, spec, _ in metrics:
        print(f"{label:<28}" + "".join(f"{cell(r[key], spec):>16}" for r in results))
    print(f"{'KV blocks used':<28}" + "".join(
        f"{(str(r['blocks']) + ' x ' + str(BLOCK_SIZE) + ' tok') if r['blocks'] is not None else '-':>16}"
        for r in results
    ))
    print("=" * width)

    if len(names) > 1:
        rwidth = 28 + 22 * (len(names) - 1)
        print("\n" + "=" * rwidth)
        print(f"Relative to {names[0]}")
        print("=" * rwidth)
        print(f"{'Metric':<28}" + "".join(f"{n:>22}" for n in names[1:]))
        print("-" * rwidth)
        for label, key, _, lower in metrics:
            if lower is None:
                continue
            print(f"{label:<28}" + "".join(
                f"{delta_cell(results[0][key], r[key], lower):>22}" for r in results[1:]
            ))
        print("=" * rwidth)


# ---------------------------------------------------------------------------
# CLI + main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Qwen3 inference with paged attention (Triton) and optional int8 KV quantization."
    )
    p.add_argument("--temperature", type=float, default=0.0,
                   help="Sampling temperature in [0, 1]. 0 = greedy.")
    p.add_argument("--top-k", type=float, default=0.0, dest="top_k",
                   help="Top-k sampling in [0, 1]. 0 = disabled; (0,1) = fraction of vocab kept.")
    p.add_argument("--top-p", type=float, default=1.0, dest="top_p",
                   help="Nucleus sampling threshold in [0, 1]. 1.0 = disabled.")
    p.add_argument("--int8", action="store_true",
                   help="Enable int8 KV cache quantization for paged attention.")
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    if not (0.0 <= args.temperature <= 1.0):
        p.error("--temperature must be in [0, 1]")
    if not (0.0 <= args.top_k <= 1.0):
        p.error("--top-k must be in [0, 1]")
    if not (0.0 <= args.top_p <= 1.0):
        p.error("--top-p must be in [0, 1]")
    return args


def main():
    args = parse_args()

    if args.int8 and not HAS_TRITON:
        raise RuntimeError("--int8 requires Triton on a CUDA device.")

    tok = AutoTokenizer.from_pretrained(MODEL)
    hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=DTYPE).to(DEVICE)
    model = Qwen3(hf.state_dict(), hf.config)

    if HAS_TRITON and (model.head_dim & (model.head_dim - 1) or BLOCK_SIZE & (BLOCK_SIZE - 1)):
        raise RuntimeError("Triton kernels need power-of-two head_dim and BLOCK_SIZE")

    print(f"Device     : {DEVICE}")
    print(f"Model      : {MODEL}")
    print(f"Sampling   : T={args.temperature}  top_k={args.top_k}  top_p={args.top_p}  seed={args.seed}")
    print(f"INT8 KV    : {'on' if args.int8 else 'off'}")

    input("\nPress Enter to start...")

    prompt = input("Enter your prompt: ").strip()
    while not prompt:
        prompt = input("Enter your prompt (cannot be empty): ").strip()

    while True:
        raw = input("Max output tokens: ").strip()
        try:
            max_new = int(raw)
            if max_new > 0:
                break
        except ValueError:
            pass
        print("Please enter a positive integer.")

    input_ids = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True, return_tensors="pt", return_dict=False, enable_thinking=False,
    ).to(DEVICE)

    modes = [("Non-paged", "contiguous"), ("Paged", "paged")]
    if args.int8:
        modes.append(("Paged+INT8", "int8"))

    modes_fit, needs, free = fit_modes(model, input_ids.shape[1], max_new, modes)

    warmup_new = min(WARMUP_TOKENS, max_new)
    for _, kind in modes_fit:
        run(kind, model, input_ids, warmup_new, tok.eos_token_id, args.seed, args)

    outputs, results = [], []
    for _, kind in modes_fit:
        out, m = run(kind, model, input_ids, max_new, tok.eos_token_id, args.seed, args)
        outputs.append(out)
        results.append(m)

    names = [n for n, _ in modes_fit]
    if not any(kind == "int8" for _, kind in modes_fit):
        names.append("Paged+INT8")
        results.append(dict(EMPTY_METRICS))

    print("\nPrompt :", prompt)
    print("Response:")
    print(tok.decode(outputs[0][0], skip_special_tokens=True))

    print("\nEst. KV need: " + " | ".join(f"{n} {needs[n] / MB:.0f} MB" for n in needs)
          + (f" (free {free / MB:.0f} MB)" if free is not None else ""))

    print_benchmarks(names, results)

    ref_name = names[0]
    for n, o in zip(names[1:], outputs[1:]):
        print(f"Output of {n} vs {ref_name}: {compare_outputs(outputs[0], o)}")


if __name__ == "__main__":
    main()
