"""ATen reference compositions at author rounding points."""

from ..oracle import author_round
from functools import partial


def ordered_retention(q, k, v, gamma, scale):
    """Keep every FP32 time-step state and the author's BF16 output rounding."""
    import torch

    batch, steps, heads, width = k.shape
    state = torch.zeros((batch, heads, width, v.size(-1)), dtype=torch.float32, device=q.device)
    query, key, value = q.float() * scale, k.float(), v.float()
    out = torch.empty_like(v)
    decay = gamma.reshape(1, heads, 1, 1)
    for t in range(steps):
        state = state * decay + key[:, t].unsqueeze(-1) * value[:, t].unsqueeze(-2)
        out[:, t] = (query[:, t].unsqueeze(-1) * state).sum(-2)
    return out, state


def histogram(indices, bins):
    import torch
    keys = indices.to(torch.int64)
    valid = (keys >= 0) & (keys < bins)
    output = torch.zeros(bins + 1, dtype=torch.int32, device=keys.device)
    output.scatter_add_(0, torch.where(valid, keys, bins), torch.ones_like(keys, dtype=torch.int32))
    return output[:bins]


def q4_projection(records, x):
    import torch
    rows = x.reshape(-1, 256)
    extreme = rows.gather(1, rows.abs().argmax(1, keepdim=True))
    inverse = torch.where(extreme != 0, -127. / extreme, 0.)
    scale = torch.where(inverse != 0, 1. / inverse, 0.)
    codes = (rows * inverse).round().clamp(-128, 127).int().view(-1, 8, 32)
    fields = records[..., :4].contiguous().view(torch.float16).float()
    packed = records[..., 4:16].int()
    lo, hi, extra = packed.split(4, dim=-1)
    gains = torch.cat((lo & 63, (extra & 15) | ((lo >> 6) << 4)), -1)
    mins = torch.cat((hi & 63, (extra >> 4) | ((hi >> 6) << 4)), -1)
    qs = records[..., 16:].int().unflatten(-1, (4, 32))
    quant = torch.stack((qs & 15, qs >> 4), dim=-2).flatten(-3, -2)
    dot = (quant * codes).sum(-1, dtype=torch.int32)
    sum_a = codes.sum(-1, dtype=torch.int32)
    dot = (gains * dot).sum(-1, dtype=torch.int32).float()
    correction = (mins * sum_a).sum(-1, dtype=torch.int32).float()
    return ((fields[..., 0] * dot - fields[..., 1] * correction) * scale.T).sum(-1)


def raw_moment_norm(x, gain, offset, inverse_width, epsilon):
    center = x.sum(dim=-1, keepdim=True) * inverse_width
    second = x.square().sum(dim=-1, keepdim=True) * inverse_width
    return (x - center) * (second - center.square() + epsilon).rsqrt() * gain + offset


def softmax(x):
    v = x.float()
    w = (v - v.amax(-1, keepdim=True)).exp()
    return (w / w.sum(-1, keepdim=True)).to(x.dtype)


def weighted_rms(x, gain, inverse, epsilon):
    return (x * (x.square().sum(-1, keepdim=True) * inverse + epsilon).rsqrt()) * gain


def bucketed_norm_backward(x, dy, gain, mean, inv, inverse_width):
    import torch
    dx = torch.empty_like(x)
    buckets = 128
    dw = x.new_zeros((buckets, x.shape[1]))
    db = torch.zeros_like(dw)
    narrow = x.dtype not in (torch.float32, torch.float64)
    for offset in range(0, x.shape[0], buckets):
        rows = slice(offset, offset + buckets)
        norm = (x[rows].float() - mean[rows, None]) * inv[rows, None]
        grad = dy[rows].float()
        weighted = gain.float() * grad
        center = weighted.sum(-1, keepdim=True) * inverse_width
        projection = (norm * weighted).sum(-1, keepdim=True) * inverse_width
        dx[rows] = ((weighted - center - norm * projection) * inv[rows, None]).to(x.dtype)
        active = grad.shape[0]
        term = grad * norm
        if narrow:
            term = author_round(term, x.dtype).float()
        weight_sum = dw[:active].float() + term
        bias_sum = db[:active].float() + grad
        dw[:active] = author_round(weight_sum, x.dtype) if narrow else weight_sum
        db[:active] = author_round(bias_sum, x.dtype) if narrow else bias_sum
    return dx, dw.float().sum(0), db.float().sum(0)


def vectorized_norm_backward(x, dy, gain, mean, inv, inverse_width):
    norm = (x.float() - mean[:, None].float()) * inv[:, None].float()
    grad = dy.float()
    weighted = gain.float() * grad
    center = weighted.sum(-1, keepdim=True) * inverse_width
    projection = (norm * weighted).sum(-1, keepdim=True) * inverse_width
    dx = ((weighted - center - norm * projection) * inv[:, None].float()).to(x.dtype)
    return dx, (grad * norm).sum(0), grad.sum(0)


def welford_norm(x, gain, bias, epsilon):
    import torch
    var, mean = torch.var_mean(x, dim=-1, keepdim=True, unbiased=False)
    return ((x - mean) * (var + epsilon).rsqrt()) * gain + bias


def log_softmax_kl(x, target):
    import torch
    peak = x.amax(-1, keepdim=True)
    lp = x - (peak + (x - peak).exp().sum(-1, keepdim=True).log())
    kl = torch.where(target > 0, target * (target.log() - lp), 0).sum(-1)
    return lp, kl


def cross_entropy(logits, targets, grad):
    import torch
    x = logits.float()
    peak = x.amax(-1, keepdim=True)
    weights = (x - peak).exp()
    mass = weights.sum(-1, keepdim=True)
    index = targets.long().unsqueeze(-1)
    loss = peak + mass.log() - x.gather(-1, index)
    probabilities = weights * mass.reciprocal()
    probabilities.scatter_add_(-1, index, -torch.ones_like(loss))
    return loss.squeeze(-1), (probabilities * grad.unsqueeze(-1)).to(logits.dtype)


def grouped_split_decode(q, keys, values, scale):
    import torch
    b, h, _, d = q.shape
    groups = keys.shape[1]
    query = q.float().reshape(b, groups, h // groups, d)
    narrow = q.dtype not in (torch.float32, torch.float64)
    partials, logs = [], []
    for k, v in zip(keys.split(256, dim=2), values.split(256, dim=2)):
        score = (query @ k.float().transpose(-2, -1)) * scale
        peak = score.amax(dim=-1, keepdim=True)
        w = (score - peak).exp()
        mass = w.sum(dim=-1, keepdim=True)
        rounded_weights = author_round(w, q.dtype).float() if narrow else w
        partial = (rounded_weights @ v.float()) * mass.reciprocal()
        partials.append(author_round(partial, q.dtype) if narrow else partial)
        logs.append((peak + mass.log()).squeeze(-1))
    split_weights = torch.stack(logs, dim=-1).softmax(dim=-1)
    out = (torch.stack(partials, dim=-2).float() * split_weights.unsqueeze(-1)).sum(dim=-2)
    return out.reshape(b, h, 1, values.shape[-1]).to(q.dtype)


def ordered_linear_attention(q, k, v):
    state = v.new_zeros((v.shape[0], k.shape[-1], v.shape[-1]))
    out = v.new_empty((*q.shape[:-1], v.shape[-1]))
    for t in range(q.shape[1]):
        state = state + k[:, t, :, None] * v[:, t, None, :]
        out[:, t] = (q[:, t, :, None] * state).sum(1)
    return out, state


def paged_gqa(q, keys, values, pages, table, lengths, cuts, scale):
    import math
    import torch
    out = q.new_empty((*q.shape[:2], values.shape[-1]))
    for b in range(q.shape[0]):
        query = q[b].float().reshape(keys.shape[2], -1, q.shape[-1])
        origin, length = int(pages[b]), int(lengths[b])
        pieces, logs = [], []
        bounds = cuts[b*8:b*8+9].tolist()
        for start, stop in zip(bounds, bounds[1:]):
            count = min(length - (start - origin) * keys.shape[1], (stop - start) * keys.shape[1])
            if count <= 0:
                continue
            ids = table[start:stop].long()
            k, v = (c[ids].flatten(0, 1)[:count].transpose(0, 1).float() for c in (keys, values))
            score = (query @ k.transpose(1, 2)) * (scale * math.log2(math.e))
            peak = score.amax(-1, keepdim=True)
            w = (score - peak).exp2()
            mass = w.sum(-1, keepdim=True)
            rounded_weights = w if values.dtype in (torch.float32, torch.float64) else author_round(w, values.dtype).float()
            pieces.append((rounded_weights @ v) * mass.reciprocal())
            logs.append(peak + mass.log() * math.log2(math.e))
        if pieces:
            lse = torch.stack(logs)
            weights = (lse - lse.amax(0)).exp2()
            result = (torch.stack(pieces) * weights).sum(0) * weights.sum(0).reciprocal()
            out[b] = result.reshape_as(out[b]).half()
        else:
            out[b].fill_(float("nan"))
    return out


def vectorized_paged_gqa(q, keys, values, pages, table, lengths, cuts, scale):
    import torch

    b, h_q, d = q.shape
    page_size, h_kv = keys.shape[1], keys.shape[2]
    max_tokens = table.numel() * page_size
    tok = torch.arange(max_tokens, device=q.device, dtype=torch.int64)
    tbl_idx = (pages[:-1, None].to(torch.int64) + (tok // page_size)[None, :]).clamp(0, table.numel() - 1)
    phys_pages = table.to(torch.int64)[tbl_idx]
    in_page = (tok % page_size)[None, :].expand(b, max_tokens)
    k_g = keys[phys_pages, in_page].permute(0, 2, 1, 3)
    v_g = values[phys_pages, in_page].permute(0, 2, 1, 3)
    valid = tok[None, :] < lengths[:, None].to(torch.int64)
    q_g = q.float().reshape(b, h_kv, h_q // h_kv, d)
    scores = torch.matmul(q_g, k_g.float().transpose(-1, -2)) * scale
    scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
    has_valid = (lengths > 0)[:, None, None, None]
    safe_scores = torch.where(has_valid, scores, 0.0)
    probs = torch.softmax(safe_scores, dim=-1).masked_fill(~valid[:, None, None, :], 0.0)
    out = torch.matmul(probs, v_g.float()).reshape(b, h_q, v_g.shape[-1]).to(q.dtype)
    return torch.where((lengths > 0)[:, None, None], out, torch.full_like(out, float("nan")))


def paged_split_decode(q, qr, latent_cache, rope_cache, offsets, table, lengths, scale):
    import torch
    out = torch.empty_like(q)
    for batch in range(q.shape[0]):
        length = int(lengths[batch])
        if not length:
            out[batch].fill_(float("nan"))
            continue
        pages = table[offsets[batch]:offsets[batch + 1]].long()
        latent = latent_cache[pages].flatten(0, 1)[:length].transpose(0, 1).float()
        rope = rope_cache[pages].flatten(0, 1)[:length].transpose(0, 1).float()
        groups = latent.shape[0]
        query = q[batch].reshape(groups, -1, q.shape[-1]).float()
        pos = qr[batch].reshape(groups, -1, qr.shape[-1]).float()
        partial, log_mass = [], []
        pitch = (length + 7) // 8
        for key, rkey in zip(latent.split(pitch, dim=1), rope.split(pitch, dim=1)):
            scores = (query @ key.transpose(1, 2) + pos @ rkey.transpose(1, 2)) * scale
            peak = scores.amax(-1, keepdim=True)
            w = (scores - peak).exp()
            mass = w.sum(-1, keepdim=True)
            rounded_weights = w if q.dtype in (torch.float32, torch.float64) else author_round(w, q.dtype).float()
            partial.append((rounded_weights @ key) * mass.reciprocal())
            log_mass.append(peak + mass.log())
        logs = torch.stack(log_mass, dim=0)
        weights = (logs - logs.amax(0)).exp()
        combined = (torch.stack(partial) * weights).sum(0) / weights.sum(0)
        out[batch] = combined.reshape_as(q[batch]).to(q.dtype)
    return out


def row_attention(kind, q, k, v, *parameters):
    import math
    import torch

    output_shape = (*q.shape[:-1], v.shape[-1])
    rows, tokens = q.shape[-2], k.shape[-2]
    if not tokens:
        return q.new_zeros(output_shape)
    q, k, v = (x.reshape(-1, *x.shape[-3:]) for x in (q, k, v))
    axis = torch.arange(tokens, device=q.device)[None, :] - torch.arange(rows, device=q.device)[:, None]
    mask = axis > 0
    scale = parameters[-1] if kind != "window" else parameters[0]
    if kind == "window":
        mask = mask | (axis <= -parameters[1])
    out = q.new_empty((*q.shape[:-1], v.shape[-1]))
    group = q.shape[1] // k.shape[1]
    narrow = q.dtype not in (torch.float32, torch.float64)
    base_two = kind != "unscaled" and narrow
    for batch in range(q.shape[0]):
        for head in range(q.shape[1]):
            raw = q[batch, head].float() @ k[batch, head // group].float().T
            values = v[batch, head // group].float()
            if kind == "unscaled":
                scores = raw
            else:
                scores = raw * scale
                if kind == "alibi":
                    scores = scores + axis * parameters[0][head]
            if base_two:
                scores = scores * math.log2(math.e)
            # max_num ignores NaNs in the maximum, but the weights still
            # propagate NaNs on unmasked positions.
            peak = scores.masked_fill(mask | scores.isnan(), -math.inf).amax(-1, keepdim=True)
            centered = scores - peak
            if kind == "unscaled":
                centered = centered * scale
            weights = (centered.exp2() if base_two else centered.exp()).masked_fill(mask, 0.)
            mass = weights.sum(-1, keepdim=True)
            if not narrow and kind != "unscaled":
                result = (weights / mass) @ values
            else:
                rounded = author_round(weights, v.dtype).float() if narrow else weights
                inverse = torch.where(mass == 0, 0., mass.reciprocal())
                result = (rounded @ values) * inverse
            out[batch, head] = result
    return out.reshape(output_shape)


def mlu_bf16_expert_projection(x, offsets, routes, weights):
    """Cast-free BF16 routed expert projection using raw-bit integer gather/scatter and native BF16 matmul.

    On MLU370 (`mtp_372`), CNNL supports BF16 in `cnnlMatMul_v2` (with FP32 accumulation)
    and integer `gather`/`scatter_`, whereas BF16 `cast`, `fill`, `where`, and `scatter`
    are MLU500+ only. Reinterpreting contiguous BF16 rows as 32-bit/16-bit integers preserves
    every payload bit across gather and scatter without invoking any BF16 cast/elementwise op.
    """
    import torch

    tokens, hidden = x.shape
    experts, out_dim, _ = weights.shape
    m = routes.numel()
    top_k = m // tokens
    x_c = x if x.is_contiguous() else x.contiguous()
    routes_i64 = routes.to(torch.int64)
    token_ids = torch.div(routes_i64, top_k, rounding_mode="floor")

    in_word = torch.int32 if (hidden % 2 == 0) else torch.int16
    in_cols = hidden // 2 if in_word is torch.int32 else hidden
    x_bits = x_c.view(in_word)
    routed_bits = torch.gather(x_bits, 0, token_ids.unsqueeze(1).expand(m, in_cols))
    x_routed = routed_bits.view(torch.bfloat16)

    out_word = torch.int32 if (out_dim % 2 == 0) else torch.int16
    out_cols = out_dim // 2 if out_word is torch.int32 else out_dim
    proj_bits = torch.empty((m, out_cols), dtype=out_word, device=x.device)
    proj_sorted = proj_bits.view(torch.bfloat16)

    bounds = offsets.detach().cpu().tolist()
    for e in range(experts):
        begin, end = int(bounds[e]), int(bounds[e + 1])
        if end > begin:
            torch.mm(x_routed[begin:end], weights[e].transpose(0, 1), out=proj_sorted[begin:end])

    out_bits = torch.empty((m, out_cols), dtype=out_word, device=x.device)
    if m > 0 and out_cols > 0:
        out_bits.scatter_(0, routes_i64.unsqueeze(1).expand(m, out_cols), proj_bits)
    return out_bits.view(torch.bfloat16).view(tokens, top_k, out_dim)


def expert_projection(x, offsets, routes, weights):
    import torch

    if x.device.type == "mlu" and x.dtype == torch.bfloat16:
        return mlu_bf16_expert_projection(x, offsets, routes, weights)

    m = routes.numel()
    top_k = m // x.shape[0]
    routes_i64 = routes.long()
    x_routed = x[routes_i64 // top_k].float()
    pos = torch.arange(m, device=x.device)
    expert_of_pos = torch.searchsorted(offsets[1:], pos, right=True)
    proj_sorted = x.new_zeros((m, weights.shape[1]))
    for e in range(weights.shape[0]):
        mask = (expert_of_pos == e).unsqueeze(1)
        ye = ((x_routed * mask.float()) @ weights[e].float().T).to(x.dtype)
        proj_sorted = torch.where(mask, ye, proj_sorted)
    out = x.new_empty((m, weights.shape[1]))
    out.scatter_(0, routes_i64.unsqueeze(1).expand_as(proj_sorted), proj_sorted)
    return out.view(x.shape[0], top_k, weights.shape[1])


def flash_backward(q, k, v, out, dy, log2_lse, scale):
    import math
    import torch

    # Batched 4D backward with base-two LSE and P/dS narrowing before contractions.
    causal = torch.ones((q.shape[-2], k.shape[-2]), device=q.device, dtype=torch.bool).tril()
    query, key, value, saved, grad = (t.float() for t in (q, k, v, out, dy))
    scores = torch.matmul(query, key.transpose(-1, -2)) * (scale * math.log2(math.e))
    p = torch.exp2(scores - log2_lse.float().unsqueeze(-1)).masked_fill(~causal, 0.0)
    delta = (saved * grad).sum(dim=-1, keepdim=True)
    ds = p * (torch.matmul(grad, value.transpose(-1, -2)) - delta)
    if q.dtype not in (torch.float32, torch.float64):
        ds = author_round(ds, q.dtype).float()
        p = author_round(p, v.dtype).float()
    dq = (torch.matmul(ds, key) * scale).to(q.dtype)
    dk = (torch.matmul(ds.transpose(-1, -2), query) * scale).to(k.dtype)
    dv = torch.matmul(p.transpose(-1, -2), grad).to(v.dtype)
    return dq, dk, dv


INDUCTOR_ROW_FUNCTIONS = {
    "corpus/mojo/layer_norm_backward": vectorized_norm_backward,
    "corpus/mojo/selective_state_scan": "selective_state_scan_parallel",
}


ROW_FUNCTIONS = {
    "corpus/weft/q4_k_projection": q4_projection,
    "corpus/mojo/layer_norm_backward": bucketed_norm_backward,
    "softmax": softmax,
    "weighted_rms_norm": weighted_rms,
    "group7/layer_norm_welford": welford_norm,
    "group7/log_softmax_kl": log_softmax_kl,
    "group7/cross_entropy": cross_entropy,
    "group7/retention_recurrence": ordered_retention,
    "group7/alibi_attention": partial(row_attention, "alibi"),
    "group7/attention_unscaled_max": partial(row_attention, "unscaled"),
    "group7/sliding_window_attention": partial(row_attention, "window"),
    "corpus/triton/flaggems_histogram": lambda x: histogram(x, 256),
    "corpus/triton/fused_add_rms_norm": "fused_add_rms_norm",
    "corpus/mojo/dropout_residual_rms_norm": "dropout_residual_rms_norm",
    "corpus/mojo/qkv_projection": "qkv_projection",
    "corpus/mojo/selective_state_scan": "selective_state_scan",
    "corpus/mojo/rotary_embedding_equivalent_index": "rotary_embedding_flat",
    "corpus/cutile/grouped_flash_decode": grouped_split_decode,
    "corpus/triton/moe_expert_projection": expert_projection,
    "corpus/triton/flash_attention_backward": flash_backward,
    "corpus/mojo/paged_mla_decode_partials": paged_split_decode,
}
