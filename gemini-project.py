import argparse
import math
import os
import sys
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

MODEL_NAME = "Qwen/Qwen3-0.6B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32

BLOCK_SIZE = 16
WARMUP_TOKENS = 8
SAFETY_MARGIN_MB = 256
MB = 1024 ** 2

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
        return sum(t.numel() * t.element_size() for t in self.k + self.v if t is not None)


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


class Qwen3:
    def __init__(self, state_dict, config):
        self.w = state_dict
        self.hidden = config.hidden_size
        self.layers = config.num_hidden_layers
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.eps = config.rms_norm_eps
        self.max_positions = getattr(config, "max_position_embeddings", 32768)
        theta = getattr(config, "rope_theta", 10000.0)
        if hasattr(config, "rope_parameters") and config.rope_parameters and "rope_theta" in config.rope_parameters:
            theta = config.rope_parameters["rope_theta"]
        self.inv_freq = 1.0 / theta ** (
            torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim
        )
        # Approximate parameter count for FLOPS estimation
        self.total_params = sum(p.numel() for p in state_dict.values())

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


def sample(logits, temperature, top_k, top_p):
    if temperature is None or temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)

    logits = logits / temperature

    if top_k is not None and top_k > 0:
        k = min(top_k, logits.size(-1))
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


def generate(model, input_ids, cache, max_new, eos_id, temp, top_k, top_p, base_mem):
    tokens = []
    sync()
    start = time.perf_counter()
    prompt_len = input_ids.shape[1]
    
    with torch.no_grad():
        logits = model.forward(input_ids, cache)
        nxt = sample(logits[:, -1], temp, top_k, top_p)
        sync()
        ttft = time.perf_counter() - start
        tokens.append(nxt)
        
        while len(tokens) < max_new and nxt.item() != eos_id:
            logits = model.forward(nxt, cache)
            nxt = sample(logits[:, -1], temp, top_k, top_p)
            tokens.append(nxt)
        sync()

    latency = time.perf_counter() - start
    n = len(tokens)
    decode_time = latency - ttft
    itl = (decode_time / (n - 1) * 1000) if n > 1 else (ttft * 1000)
    
    # Calculate total FLOPs
    # Prefill: 2 * params * prompt_len
    # Decode: sum over step s from 1 to n of (2 * params + 4 * layers * heads * (prompt_len + s) * head_dim)
    total_flops = 2 * model.total_params * prompt_len
    for s in range(1, n + 1):
        attn_flops = 4 * model.layers * model.heads * (prompt_len + s) * model.head_dim
        total_flops += 2 * model.total_params + attn_flops

    peak_flops = (total_flops / latency) / 1e12 if latency > 0 else 0.0

    metrics = {
        "tokens": n,
        "ttft_ms": ttft * 1000,
        "latency_s": latency,
        "throughput_tps": n / latency if latency > 0 else 0.0,
        "itl_ms": itl,
        "kv_mb": cache.kv_bytes() / MB,
        "peak_flops_tflops": peak_flops,
        "blocks": cache.blocks_used(),
    }
    return torch.cat(tokens, dim=1), metrics


def run(kind, model, input_ids, max_new, eos_id, temp, top_k, top_p, seed=0):
    total = input_ids.shape[1] + max_new
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
    else:
        base_mem = 0

    if kind == "contiguous":
        cache = ContiguousCache(model.layers)
    else:
        num_blocks = math.ceil(total / BLOCK_SIZE)
        args = (model.layers, model.kv_heads, model.head_dim, num_blocks, BLOCK_SIZE, DTYPE, DEVICE)
        if kind == "paged":
            cache = TritonPagedCache(*args, quant=False)
        elif kind == "paged_int8":
            cache = TritonPagedCache(*args, quant=True)

    torch.manual_seed(seed)
    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(seed)

    out, metrics = generate(model, input_ids, cache, max_new, eos_id, temp, top_k, top_p, base_mem)
    del cache
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return out, metrics


def print_table(modes_data):
    """
    modes_data: dict mapping mode_name -> metrics dict or None (if disabled/not run)
    """
    metrics_info = [
        ("TTFT (ms)", "ttft_ms", ".2f"),
        ("Throughput (tok/s)", "throughput_tps", ".2f"),
        ("ITL (ms/tok)", "itl_ms", ".2f"),
        ("KV Cache Memory (MB)", "kv_mb", ".2f"),
        ("Peak Compute (TFLOPS)", "peak_flops_tflops", ".3f"),
        ("Blocks Used", "blocks", "d"),
    ]

    col_names = list(modes_data.keys())
    col_width = max(22, max(len(c) for c in col_names) + 2)
    header_str = f"{'Metric':<26}" + "".join(f"{c:>{col_width}}" for c in col_names)
    divider = "=" * len(header_str)

    print(" " + divider)
    print("BENCHMARK RESULTS")
    print(divider)
    print(header_str)
    print("-" * len(header_str))

    for label, key, fmt in metrics_info:
        row_str = f"{label:<26}"
        for c in col_names:
            m = modes_data[c]
            if m is None or key not in m or m[key] is None:
                val_str = "-"
            else:
                val = m[key]
                val_str = format(val, fmt)
            row_str += f"{val_str:>{col_width}}"
        print(row_str)
    print(divider + " ")


def parse_args():
    parser = argparse.ArgumentParser(description="Paged-Attention LLM Inference Benchmark with Triton & INT8 Quantization")
    parser.add_argument("--temp", "--temperature", type=float, default=0.7, help="Sampling temperature (0.0 to 1.0)")
    parser.add_argument("--top-k", type=int, default=50, help="Top-K sampling parameter")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-P nucleus sampling parameter (0.0 to 1.0)")
    parser.add_argument("--int8", "--quant", action="store_true", help="Enable INT8 quantization on Paged-Attention KV cache")
    return parser.parse_args()


def main():
    args = parse_args()

    # Validate flags
    if not (0.0 <= args.temp <= 1.0):
        print(f"Warning: Temperature {args.temp} outside recommended [0, 1] range.")
    if not (0.0 <= args.top_p <= 1.0):
        print(f"Warning: Top-P {args.top_p} outside recommended [0, 1] range.")

    print(f"Loaded Flags: Temperature={args.temp}, Top-K={args.top_k}, Top-P={args.top_p}, INT8 Quantization={'ON' if args.int8 else 'OFF'}")

    input("Press Enter to start prompt input...")

    user_prompt = input("Enter prompt: ").strip()
    if not user_prompt:
        user_prompt = "Explain quantum computing in simple terms."
        print(f"Using default prompt: {user_prompt}")

    try:
        max_tokens_str = input("Enter max output tokens: ").strip()
        max_output_tokens = int(max_tokens_str)
    except ValueError:
        max_output_tokens = 128
        print(f"Invalid number entered. Defaulting max output tokens to {max_output_tokens}")

    print("Loading tokenizer and model...")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    hf = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=DTYPE).to(DEVICE)
    model = Qwen3(hf.state_dict(), hf.config)

    input_ids = tok.apply_chat_template(
        [{"role": "user", "content": user_prompt}],
        add_generation_prompt=True, return_tensors="pt", return_dict=False
    ).to(DEVICE)

    # Warmup run
    print("Running warmup...")
    run("contiguous", model, input_ids, WARMUP_TOKENS, tok.eos_token_id, args.temp, args.top_k, args.top_p)

    modes_to_run = [("Non-Paged Attention", "contiguous"), ("Paged Attention", "paged")]
    if args.int8:
        if HAS_TRITON:
            modes_to_run.append(("Paged Attention (INT8)", "paged_int8"))
        else:
            print("Warning: Triton is not available. INT8 Paged Attention cannot be run.")

    results = {}
    last_output_text = ""

    for mode_name, mode_kind in modes_to_run:
        print(f"Running benchmark: {mode_name}...")
        out, metrics = run(mode_kind, model, input_ids, max_output_tokens, tok.eos_token_id, args.temp, args.top_k, args.top_p)
        results[mode_name] = metrics
        last_output_text = tok.decode(out[0], skip_special_tokens=True)

    if not args.int8:
        results["Paged Attention (INT8)"] = None

    print("" + "=" * 60)
    print("GENERATED RESPONSE")
    print("=" * 60)
    print(last_output_text)

    print_table(results)


if __name__ == "__main__":
    main()
