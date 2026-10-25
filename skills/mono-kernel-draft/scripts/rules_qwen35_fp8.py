"""step_table.py rules for Qwen3.5-397B-A17B-FP8 at TP4: the kernel table of
sgl-project/sgl-amd-mono#58. Copy this file for a new model and rename the rows.

classify() handles kernels whose row depends on their neighbours: the same CK
block-scale GEMM serves in_proj_qkvz (followed by the split kernel) and the
dense projections, and the same per-group quant follows the GDN gated norm,
the attention gate or an input norm.
"""

import re

GDN = "GDN projections, conv, gated delta, gated norm, quant"
GEMV = "out_proj, qkv_proj, o_proj"
NORM = "all-reduce, residual add, Gemma norm, input quant"
GATE = "attention output gate and quant"
BARRIER = "step barriers"
MOE = "MoE router and experts (same kernels)"
ATTN = "attention q/k norm, rope, KV write, paged attention (same kernels)"
EDGE = "embedding and its all-reduce, final norm, LM head"

RULES = [
    (GDN, r"wv_splitk|fused_qkvzba_split|causal_conv1d|gated_delta_rule|_layer_norm_fwd"
          r"|_proj_conv_kernel|^_conv_kernel|_delta_kernel"),
    (GEMV, r"_wg_kernel"),
    (NORM, r"_add_norm_quant_kernel|_gemma_rmsnorm_kernel|_gemma_fused_add_rmsnorm"),
    (GATE, r"_fused_sigmoid_mul|_gate_quant_kernel"),
    (BARRIER, r"qwen35_fp8_phase"),
    (MOE, r"smallm_router|smallm_f8_p"),
    (ATTN, r"_fused_qk_gemma_rmsnorm_gate|mrope|store_kvcache|paged_attention"),
    (EDGE, r"vocab_parallel_embedding|^Cijk_"),
]


def classify(names, i):
    name = names[i]
    prev = names[i - 1] if i else ""
    nxt = names[i + 1] if i + 1 < len(names) else ""
    if "blockscale_b_preshuffle" in name:
        return GDN if "wv_splitk" in nxt else GEMV
    if "dynamic_per_group_scaled_quant" in name:
        if "_layer_norm_fwd" in prev:
            return GDN
        if "_fused_sigmoid_mul" in prev:
            return GATE
        return NORM
    if re.search(r"ar_ll128|allreduce_fusion", name):
        return EDGE if "vocab_parallel_embedding" in prev else NORM
    return None
