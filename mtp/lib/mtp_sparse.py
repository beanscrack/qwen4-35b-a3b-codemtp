"""mtp_sparse.py -- trainer-side sparse QSA (indexer + compressed blocks + gather), mirrors vLLM 0.31.

Ported from vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py + qsa_pre_indexer.py (read Nov 2026):
  score(q, k_c)  = sum_h relu(q_h . k_c)                      (fp32; q,k e4m3 at serving, RMSNormed+rope'd)
  compressed key = MEAN of norm+rope'd k over compress_ratio=4 consecutive tokens (full groups only)
  selection      = top-2048/4 = 512 compressed blocks per query, over VISIBLE blocks,
                   + the open-group causal tail compacted (output_width = 2048 + 3)
  visible blocks for query at position p: groups fully at/before p. vLLM tracks per-request
  visible_blocks; in the trainer a query at p sees groups b with 4*b+3 < p fully (b < p//4 boundary
  per kernel) plus keys of its own open group at positions <= p.  (Parity test is the arbiter.)
Config (view-mtp-v1 text_config): indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128,
indexer_budget=2048, indexer_compress_ratio=4, partial_rotary_factor=0.25 (rope 32 of 128), theta=1e7.

Autograd: gather is differentiable w.r.t. gathered K/V; topk indices are detached (piecewise
constant). Indexer params train through aux_indexer_loss (DeepSeek-style distillation of full
attention weights into the index scores). Serving quantizes index q/k to e4m3 (no scales) ->
fake-quant here when fake_q=True.
"""
import math

import torch
import torch.nn.functional as F

RATIO = 4
TOPK_BLOCKS = 512          # 2048 / RATIO
HEADS, HDIM = 4, 128
ROPE_DIM = 32              # partial_rotary_factor 0.25 x 128
THETA = 10_000_000.0


def fake_e4m3(t):
    """Serving-fidelity quantization: plain e4m3, no scales, of RMSNormed+rope'd q/k."""
    return t.to(torch.float8_e4m3fn).to(t.dtype) if t.is_cuda and t.dtype in (torch.bfloat16, torch.float16) else t


def index_qk(idx_proj, q_ln, k_ln, x, positions, fake_q=True):
    """x [B,T,H] -> q_idx [B,T,4,128], k_idx [B,T,128] (norm + partial rope applied, causal-neutral)."""
    B, T, _ = x.shape
    qk = idx_proj(x)                                    # [B,T,(4+1)*128]
    q = qk[..., : HEADS * HDIM].view(B, T, HEADS, HDIM)
    k = qk[..., HEADS * HDIM:].view(B, T, HDIM)
    q, k = q_ln(q), k_ln(k)                             # GemmaRMSNorm over last dim
    q, k = rope_partial(q, positions), rope_partial(k, positions)
    if fake_q:
        q, k = fake_e4m3(q), fake_e4m3(k)
    return q, k


def rope_partial(t, positions, rope_dim=ROPE_DIM, theta=THETA):
    """Partial NeoX rope on the LAST rope_dim dims (mtp_torch.apply_partial_neox_rope convention)."""
    *lead, D = t.shape
    keep = t[..., : D - rope_dim]
    rot = t[..., D - rope_dim:]
    half = rope_dim // 2
    inv = torch.exp(torch.arange(0, half, device=t.device, dtype=torch.float32) * (-math.log(theta) / half))
    ang = positions.to(torch.float32)[:, None] * inv[None, :]           # [T, half]
    cos, sin = torch.cos(ang).to(t.dtype), torch.sin(ang).to(t.dtype)
    x1, x2 = rot[..., :half], rot[..., half:]
    rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return torch.cat([keep, rot], dim=-1)


def compress_keys(k_idx):
    """k_idx [B,T,128] -> kc [B,G,128] means over full groups of RATIO (tail <RATIO dropped)."""
    B, T, D = k_idx.shape
    G = T // RATIO
    return k_idx[:, : G * RATIO].reshape(B, G, RATIO, D).mean(dim=2), G


def index_scores(q_idx, kc):
    """[B,Tq,4,128] x [B,G,128] -> logits [B,Tq,G] = sum_h relu(q.k). Chunked over queries."""
    Tq = q_idx.shape[1]
    out = []
    chunk = max(1, (1 << 26) // max(1, kc.shape[1] * HEADS))
    for s in range(0, Tq, chunk):
        qc = q_idx[:, s:s + chunk]
        s_ = torch.einsum("bthd,bgd->bhtg", qc.float(), kc.float())     # [B,chunk? no: t]  -> use b c t g
        s_ = torch.einsum("btcd,bgd->btcg", qc.float(), kc.float())
        out.append(s_.clamp_min(0).sum(dim=2))                           # [B,chunk,G]
    return torch.cat(out, dim=1)


def block_topk(scores, qpos):
    """scores [B,Tq,G], qpos [Tq] query positions -> sel_blocks [B,Tq,512] (detached, -1 padded).

    Visibility: group b fully visible iff 4*b+3 < p is vLLM's prefill convention (visible_blocks);
    queries with <512 visible groups take all of them. Returns indices, and the per-query count.
    """
    B, Tq, G = scores.shape
    nvis = (qpos.to(torch.long) // RATIO).view(-1)                        # [Tq] groups fully before open group
    col = torch.arange(G, device=scores.device)[None, None, :]
    vis = col < nvis[None, :, None]
    s = scores.masked_fill(~vis, float("-inf"))
    k = min(TOPK_BLOCKS, G)
    sel = s.topk(k, dim=-1).indices                                      # [B,Tq,k]
    return sel, nvis


def gathered_key_mask(sel, nvis, qpos, G):
    """Expand selected blocks to token positions + open-group causal tail.

    Returns key positions [B,Tq,selk*4+3] and a valid mask. Blocks give 4*b..4*b+3 (all < p by
    visibility); tail adds p-3..p-1 clipped to the open group (>= nvis*4). Tail INCLUDES p-1..; self
    key p handled by caller (query attends to p: mtp_torch mask is pos<=p, self key always visible).
    """
    B, Tq, sk = sel.shape
    dev = sel.device
    bpos = (sel[..., None] * RATIO + torch.arange(RATIO, device=dev)).reshape(B, Tq, sk * RATIO)
    bvalid = sel[..., None].expand(-1, -1, -1, RATIO).reshape(B, Tq, -1) < nvis[None, :, None]
    p = qpos.to(dev, torch.long)[None, :, None]                            # [1,Tq,1]
    tp = p - torch.arange(RATIO - 1, -1, -1, device=dev)[None, None, :]     # p-3..p  [1,Tq,4]
    # parity-proven kernel rule (p18_parity, all residues): open-group tail keys in [nvis*4, p],
    # capacity RATIO-1=3; an overflowing tail (p%4==3 -> 4 keys) is DROPPED ENTIRELY, self-key included.
    tvalid = (tp >= (nvis.to(dev)[None, :, None] * RATIO)) & (((p % RATIO) < RATIO - 1).expand(-1, -1, RATIO))
    pos = torch.cat([bpos, tp.expand(B, -1, -1)], dim=-1)
    valid = torch.cat([bvalid, tvalid.expand(B, -1, -1)], dim=-1)
    return pos, valid


def qsa_attention_sparse(attn, x, positions, kv, fake_q=True):
    """Drop-in replacement for mtp_torch.QSAAttention.forward when S > budget.

    attn: QSAAttention module (uses q/k/v/o projections, q/k norms, rope, gate, indexer.*).
    Returns (out, None) -- kv threading is the trainer's job (full-KV kept by caller)."""
    raise RuntimeError("integrated in p18_trainer; see p18_trainer.py:forward_long")


def aux_indexer_loss(scores_idx, attn_weights, n_groups, tau=1.0):
    """DeepSeek-style distillation: KL( p_full_blocks || softmax(scores/tau) ) per query, causal-masked.

    scores_idx [B,Tq,G] index logits; attn_weights [B,Tq,S] FULL causal attention probabilities
    (24 heads averaged) over token keys; block teacher = sum of attn_weights over the 4 keys of
    group b, renormalized over visible groups + (1 - mass_in_blocks) on the tail bucket.
    """
    B, Tq, G = scores_idx.shape
    S = attn_weights.shape[-1]
    Gc = min(G, S // RATIO)
    teach = attn_weights[:, :, : Gc * RATIO].view(B, Tq, Gc, RATIO).sum(-1)   # [B,Tq,Gc]
    pad = G - Gc
    if pad:
        teach = F.pad(teach, (0, pad))
    tail = attn_weights[:, :, Gc * RATIO:]
    t = F.pad(teach, (0, 1)) + tail.sum(-1, keepdim=True)                      # tail bucket last
    s = F.pad(scores_idx, (0, 1), value=0.0)
    logp = torch.log_softmax(t.clamp_min(1e-9).float(), dim=-1)
    logq = torch.log_softmax(s.float() / tau, dim=-1)
    return F.kl_div(logq, logp.exp(), reduction="batchmean")
