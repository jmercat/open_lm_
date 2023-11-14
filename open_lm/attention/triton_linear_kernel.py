"""
Fused Attention
===============

This is modified from the flash attention example from the Triton repo that is itself inspired by the implementation of the Flash Attention v2 algorithm from Tri Dao (https://tridao.me/publications/flash2/flash2.pdf)
Credits: OpenAI kernel team
Modification credits: Toyota Research Institute (Jean Mercat)

Extra Credits:
- Original flash attention paper (https://arxiv.org/abs/2205.14135)
- Rabe and Staats (https://arxiv.org/pdf/2112.05682v2.pdf)

"""

import torch
import triton
import triton.language as tl

DTYPE = torch.bfloat16
TL_DTYPE = tl.bfloat16


@triton.jit
def _attn_fwd_inner_on_band(
    acc,
    q,
    K_block_ptr,
    V_block_ptr,
    start_m,
    qk_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGE: tl.constexpr,
    offs_m: tl.constexpr,
    offs_n: tl.constexpr,
    N_CTX: tl.constexpr,
):
    # range of values handled by this stage

    lo, hi = start_m * BLOCK_M, (start_m + 1) * BLOCK_M
    lo = tl.multiple_of(lo, BLOCK_M)

    K_block_ptr = tl.advance(K_block_ptr, (0, lo))
    V_block_ptr = tl.advance(V_block_ptr, (lo, 0))
    # loop over k, v and update accumulator
    for start_n in range(lo, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        # -- compute qk ----
        k = tl.load(K_block_ptr)
        v = tl.load(V_block_ptr)

        qk = tl.dot(q, k * qk_scale).to(TL_DTYPE)
        mask = offs_m[:, None] >= (start_n + offs_n[None, :])
        qk = tl.where(mask, qk, tl.zeros([1], dtype=TL_DTYPE))
        # -- update accumulator ----
        acc += tl.dot(qk, v)
        # advance pointers
        V_block_ptr = tl.advance(V_block_ptr, (BLOCK_N, 0))
        K_block_ptr = tl.advance(K_block_ptr, (0, BLOCK_N))
    return acc


@triton.jit
def _attn_fwd_inner_out_band(
    acc,
    q,
    K_block_ptr,
    V_block_ptr,
    start_m,
    qk_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGE: tl.constexpr,
    offs_m: tl.constexpr,
    offs_n: tl.constexpr,
    N_CTX: tl.constexpr,
):
    # loop over k, v and update accumulator
    for start_n in range(0, start_m * BLOCK_M, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        # -- compute qk ----
        k = tl.load(K_block_ptr)
        v = tl.load(V_block_ptr)

        qk = tl.dot(q, k * qk_scale).to(TL_DTYPE)
        # -- update accumulator ----
        acc += tl.dot(qk, v)
        # kv = tl.dot(k * qk_scale, v).to(TL_DTYPES)
        # acc += tl.dot(q, kv)

        # advance pointers
        V_block_ptr = tl.advance(V_block_ptr, (BLOCK_N, 0))
        K_block_ptr = tl.advance(K_block_ptr, (0, BLOCK_N))
    return acc


# configs = []
# for b_m in [64, 128, 256]:
#     for b_n in [1, 2, 4]:
#         for num_stages in [1, 2, 3, 4, 5, 6, 7, 8]:
#             for num_warps in [2, 4, 8]:
#                 configs.append(
#                     triton.Config({
#                         'BLOCK_M': b_m,
#                         'BLOCK_N': int(b_n*b_m),
#                     }, num_stages=num_stages, num_warps=num_warps)
#                 )

configs = [
    # triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64}, num_stages=4, num_warps=8),
    # triton.Config({'BLOCK_M': 256, 'BLOCK_N': 64}, num_stages=3, num_warps=8),
    # triton.Config({'BLOCK_M': 256, 'BLOCK_N': 128}, num_stages=3, num_warps=8),
    # triton.Config({'BLOCK_M': 256, 'BLOCK_N': 32}, num_stages=3, num_warps=8),
    # triton.Config({'BLOCK_M': 256, 'BLOCK_N': 32}, num_stages=3, num_warps=4),
    triton.Config({'BLOCK_M': 128, 'BLOCK_N': 32}, num_stages=3, num_warps=4),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 32}, num_stages=4, num_warps=4),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 32}, num_stages=4, num_warps=8),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 32}, num_stages=7, num_warps=8),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_stages=4, num_warps=4),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_stages=4, num_warps=8),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_stages=6, num_warps=4),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_stages=6, num_warps=8),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_stages=1, num_warps=8),
]


@triton.autotune(
    configs=configs,
    key=[
        "N_CTX",
    ],
)
@triton.jit
def _attn_fwd(
    Q,
    K,
    V,
    qk_scale,
    Out,
    stride_qz,
    stride_qh,
    stride_qt,
    stride_qd,
    stride_kz,
    stride_kh,
    stride_kt,
    stride_kd,
    stride_vz,
    stride_vh,
    stride_vt,
    stride_vd,
    stride_oz,
    stride_oh,
    stride_ot,
    stride_od,
    Z,
    H,
    N_CTX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # tl.static_print("BLOCK_M1", BLOCK_M)
    # tl.static_print("BLOCK_N1", BLOCK_N)
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    qk_scale = qk_scale.to(TL_DTYPE)
    off_z = off_hz // H
    off_h = off_hz % H
    qvk_offset = off_z.to(tl.int64) * stride_qz + off_h.to(tl.int64) * stride_qh

    # block pointers
    Q_block_ptr = tl.make_block_ptr(
        base=Q + qvk_offset,
        shape=(N_CTX, BLOCK_DMODEL),
        strides=(stride_qt, stride_qd),
        offsets=(start_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, BLOCK_DMODEL),
        order=(1, 0),
    )
    V_block_ptr = tl.make_block_ptr(
        base=V + qvk_offset,
        shape=(N_CTX, BLOCK_DMODEL),
        strides=(stride_vt, stride_vd),
        offsets=(0, 0),
        block_shape=(BLOCK_N, BLOCK_DMODEL),
        order=(1, 0),
    )
    K_block_ptr = tl.make_block_ptr(
        base=K + qvk_offset,
        shape=(BLOCK_DMODEL, N_CTX),
        strides=(stride_kd, stride_kt),
        offsets=(0, 0),
        block_shape=(BLOCK_DMODEL, BLOCK_N),
        order=(0, 1),
    )
    O_block_ptr = tl.make_block_ptr(
        base=Out + qvk_offset,
        shape=(N_CTX, BLOCK_DMODEL),
        strides=(stride_ot, stride_od),
        offsets=(start_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, BLOCK_DMODEL),
        order=(1, 0),
    )
    # initialize offsets
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    # initialize pointer to output

    # load q: it will stay in SRAM throughout
    q = tl.load(Q_block_ptr)

    acc_temp = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)
    # Part 1: off-band
    acc = _attn_fwd_inner_out_band(
        acc_temp,
        q,
        K_block_ptr,
        V_block_ptr,
        start_m,
        qk_scale,
        BLOCK_M,
        BLOCK_DMODEL,
        BLOCK_N,
        1,
        offs_m,
        offs_n,
        N_CTX,
    )
    # Part 2: on-band
    tl.debug_barrier()
    acc += _attn_fwd_inner_on_band(
        acc_temp,
        q,
        K_block_ptr,
        V_block_ptr,
        start_m,
        qk_scale,
        BLOCK_M,
        BLOCK_DMODEL,
        BLOCK_N,
        2,
        offs_m,
        offs_n,
        N_CTX,
    )
    # epilogue
    tl.store(O_block_ptr, acc.to(Out.type.element_ty))


# The main inner-loop logic for computing dK and dV.
@triton.jit
def _attn_bwd_dkdv(
    dk,
    dv,
    Q,
    k,
    v,
    qk_scale,
    DO,
    # shared by Q/K/V/DO.
    stride_t,
    stride_d,
    H,
    N_CTX,
    BLOCK_M1: tl.constexpr,
    BLOCK_N1: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    # Filled in by the wrapper.
    start_n,
    start_m,
    num_steps,
    MASK: tl.constexpr,
):
    offs_m = start_m + tl.arange(0, BLOCK_M1)
    offs_n = start_n + tl.arange(0, BLOCK_N1)
    offs_d = tl.arange(0, BLOCK_DMODEL)
    qT_ptrs = Q + offs_m[None, :] * stride_t + offs_d[:, None] * stride_d
    do_ptrs = DO + offs_m[:, None] * stride_t + offs_d[None, :] * stride_d
    # BLOCK_N1 must be a multiple of BLOCK_M1, otherwise the code wouldn't work.
    tl.static_assert(BLOCK_N1 % BLOCK_M1 == 0)
    curr_m = start_m
    step_m = BLOCK_M1
    for blk_idx in range(num_steps):
        qT = tl.load(qT_ptrs)
        do = tl.load(do_ptrs)
        # Load m before computing qk to reduce pipeline stall.
        offs_m = curr_m + tl.arange(0, BLOCK_M1)

        qkT = tl.dot(k, qT).to(TL_DTYPE)
        dpT = tl.dot(v, tl.trans(do)).to(TL_DTYPE)
        # Autoregressive masking.
        if MASK:
            offs_m = curr_m + tl.arange(0, BLOCK_M1)
            maskT = offs_m[None, :] >= offs_n[:, None]
            qkT = tl.where(maskT, qkT, tl.zeros([1], dtype=TL_DTYPE))
            dpT = tl.where(maskT, dpT, tl.zeros([1], dtype=TL_DTYPE))
        # Compute dV dK
        dv += tl.dot(qkT, do)
        dk += tl.dot(dpT, tl.trans(qT))

        # Increment pointers.
        curr_m += step_m
        qT_ptrs += step_m * stride_t
        do_ptrs += step_m * stride_t
    # return dk*v_norm, dv
    return dk, dv


# the main inner-loop logic for computing dQ
@triton.jit
def _attn_bwd_dq(
    dq,
    K,
    V,
    do,
    # shared by Q/K/V/DO.
    stride_tok,
    stride_d,
    H,
    N_CTX,
    BLOCK_M2: tl.constexpr,
    BLOCK_N2: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    # Filled in by the wrapper.
    start_m,
    start_n,
    num_steps,
    MASK: tl.constexpr,
):
    offs_m = start_m + tl.arange(0, BLOCK_M2)
    offs_n = start_n + tl.arange(0, BLOCK_N2)
    offs_k = tl.arange(0, BLOCK_DMODEL)
    kT_ptrs = K + offs_n[None, :] * stride_tok + offs_k[:, None] * stride_d
    vT_ptrs = V + offs_n[None, :] * stride_tok + offs_k[:, None] * stride_d
    # BLOCK_M2 must be a multiple of BLOCK_N2, otherwise the code wouldn't work.
    tl.static_assert(BLOCK_M2 % BLOCK_N2 == 0)
    curr_n = start_n
    step_n = BLOCK_N2
    # min_p = tl.zeros([BLOCK_M2], dtype=TL_DTYPES)
    # max_p = tl.zeros([BLOCK_M2], dtype=TL_DTYPES) + 1.0
    # norm = (max_p - min_p)[:, None]
    for blk_idx in range(num_steps):
        kT = tl.load(kT_ptrs)
        vT = tl.load(vT_ptrs)
        dp = tl.dot(do, vT).to(TL_DTYPE)
        # min_p = tl.minimum(min_p, tl.min(dp, axis=1))
        # max_p = tl.maximum(max_p, tl.max(dp, axis=1))
        # new_norm = (max_p - min_p)[:, None]
        # Autoregressive masking.
        if MASK:
            offs_n = curr_n + tl.arange(0, BLOCK_N2)
            mask = offs_m[:, None] >= offs_n[None, :]
            dp = tl.where(mask, dp, tl.zeros([1], dtype=TL_DTYPE))
        # Compute dQ.
        # dq *= (norm/new_norm)
        # dq += tl.dot((dp*(1.0/new_norm)).to(kT.dtype), tl.trans(kT))
        # norm = new_norm
        dq += tl.dot(dp, tl.trans(kT))
        # Increment pointers.
        curr_n += step_n
        kT_ptrs += step_n * stride_tok
        vT_ptrs += step_n * stride_tok
    # return dq*norm
    return dq


# configs = []
# for b_m1 in [64, 128, 256]:
#     for b_n1 in [1, 2, 4]:
#         for b_m2 in [1, 2, 4]:
#             for b_n2 in [64, 128, 256]:
#                 for slice_factor in [1, 2, 4]:
#                     for num_stages in [1, 2, 3, 4, 5, 6, 7, 8]:
#                         for num_warps in [1, 2, 4, 8]:
#                             if b_m1 // slice_factor < 16:
#                                 continue
#                             configs.append(
#                                 triton.Config({
#                                     'BLOCK_M1': b_m1,
#                                     'BLOCK_N1': int(b_n1*b_m1),
#                                     'BLOCK_M2': int(b_n2*b_m2),
#                                     'BLOCK_N2': b_n2,
#                                     'BLK_SLICE_FACTOR': slice_factor,
#                                 }, num_stages=num_stages, num_warps=num_warps)
#                             )


configs = [
    triton.Config(
        {
            "BLOCK_M1": 32,
            "BLOCK_N1": 128,
            "BLOCK_M2": 128,
            "BLOCK_N2": 32,
            "BLK_SLICE_FACTOR": 2,
        },
        num_stages=4,
        num_warps=8,
    ),
    # triton.Config({'BLOCK_M1': 32,  'BLOCK_N1': 64, 'BLOCK_M2': 64, 'BLOCK_N2': 32, 'BLK_SLICE_FACTOR': 2}, num_stages=8, num_warps=8),
    triton.Config(
        {
            "BLOCK_M1": 32,
            "BLOCK_N1": 128,
            "BLOCK_M2": 128,
            "BLOCK_N2": 32,
            "BLK_SLICE_FACTOR": 2,
        },
        num_stages=7,
        num_warps=8,
    ),
    triton.Config(
        {
            "BLOCK_M1": 32,
            "BLOCK_N1": 128,
            "BLOCK_M2": 128,
            "BLOCK_N2": 32,
            "BLK_SLICE_FACTOR": 1,
        },
        num_stages=7,
        num_warps=8,
    ),
    triton.Config(
        {
            "BLOCK_M1": 64,
            "BLOCK_N1": 128,
            "BLOCK_M2": 128,
            "BLOCK_N2": 64,
            "BLK_SLICE_FACTOR": 2,
        },
        num_stages=3,
        num_warps=4,
    ),
    triton.Config(
        {
            "BLOCK_M1": 64,
            "BLOCK_N1": 128,
            "BLOCK_M2": 128,
            "BLOCK_N2": 64,
            "BLK_SLICE_FACTOR": 2,
        },
        num_stages=2,
        num_warps=4,
    ),
    triton.Config(
        {
            "BLOCK_M1": 64,
            "BLOCK_N1": 128,
            "BLOCK_M2": 128,
            "BLOCK_N2": 64,
            "BLK_SLICE_FACTOR": 2,
        },
        num_stages=4,
        num_warps=8,
    ),
    triton.Config(
        {
            "BLOCK_M1": 32,
            "BLOCK_N1": 128,
            "BLOCK_M2": 128,
            "BLOCK_N2": 32,
            "BLK_SLICE_FACTOR": 2,
        },
        num_stages=7,
        num_warps=8,
    ),
    triton.Config(
        {
            "BLOCK_M1": 64,
            "BLOCK_N1": 128,
            "BLOCK_M2": 128,
            "BLOCK_N2": 64,
            "BLK_SLICE_FACTOR": 4,
        },
        num_stages=3,
        num_warps=4,
    ),
    triton.Config(
        {
            "BLOCK_M1": 64,
            "BLOCK_N1": 128,
            "BLOCK_M2": 128,
            "BLOCK_N2": 64,
            "BLK_SLICE_FACTOR": 4,
        },
        num_stages=2,
        num_warps=4,
    ),
    triton.Config(
        {
            "BLOCK_M1": 64,
            "BLOCK_N1": 128,
            "BLOCK_M2": 128,
            "BLOCK_N2": 64,
            "BLK_SLICE_FACTOR": 4,
        },
        num_stages=4,
        num_warps=8,
    ),
    triton.Config(
        {
            "BLOCK_M1": 64,
            "BLOCK_N1": 128,
            "BLOCK_M2": 128,
            "BLOCK_N2": 64,
            "BLK_SLICE_FACTOR": 4,
        },
        num_stages=7,
        num_warps=8,
    ),
    triton.Config(
        {
            "BLOCK_M1": 128,
            "BLOCK_N1": 128,
            "BLOCK_M2": 128,
            "BLOCK_N2": 128,
            "BLK_SLICE_FACTOR": 1,
        },
        num_stages=1,
        num_warps=8,
    ),
    # triton.Config({'BLOCK_M1': 64,  'BLOCK_N1': 256, 'BLOCK_M2': 256, 'BLOCK_N2': 64, 'BLK_SLICE_FACTOR': 4}, num_stages=3, num_warps=4),
    # triton.Config({'BLOCK_M1': 64,  'BLOCK_N1': 256, 'BLOCK_M2': 256, 'BLOCK_N2': 64, 'BLK_SLICE_FACTOR': 4}, num_stages=2, num_warps=4),
    # triton.Config({'BLOCK_M1': 64,  'BLOCK_N1': 256, 'BLOCK_M2': 256, 'BLOCK_N2': 64, 'BLK_SLICE_FACTOR': 4}, num_stages=4, num_warps=8),
    # triton.Config({'BLOCK_M1': 128, 'BLOCK_N1': 128, 'BLOCK_M2': 128, 'BLOCK_N2': 128, 'BLK_SLICE_FACTOR': 2}, num_stages=4, num_warps=8),
    # triton.Config({'BLOCK_M1': 128, 'BLOCK_N1': 128, 'BLOCK_M2': 128, 'BLOCK_N2': 128, 'BLK_SLICE_FACTOR': 2}, num_stages=2, num_warps=4),
    # triton.Config({'BLOCK_M1': 128, 'BLOCK_N1': 256, 'BLOCK_M2': 256, 'BLOCK_N2': 128, 'BLK_SLICE_FACTOR': 2}, num_stages=4, num_warps=8),
    # triton.Config({'BLOCK_M1': 256, 'BLOCK_N1': 256, 'BLOCK_M2': 256, 'BLOCK_N2': 256, 'BLK_SLICE_FACTOR': 2}, num_stages=4, num_warps=8),
]


@triton.autotune(
    configs=configs,
    key=[
        "N_CTX",
    ],
)
@triton.jit
def _attn_bwd(
    Q,
    K,
    V,
    qk_scale,
    DO,
    DQ,
    DK,
    DV,
    # shared by Q/K/V/DO.
    stride_z,
    stride_h,
    stride_t,
    stride_d,
    H,
    N_CTX,
    BLOCK_M1: tl.constexpr,
    BLOCK_N1: tl.constexpr,
    BLOCK_M2: tl.constexpr,
    BLOCK_N2: tl.constexpr,
    BLK_SLICE_FACTOR: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
):
    # tl.static_print("BLOCK_M1 ", BLOCK_M1)
    # tl.static_print("BLOCK_N1 ", BLOCK_N1)
    # tl.static_print("BLOCK_M2 ", BLOCK_M2)
    # tl.static_print("BLOCK_N2 ", BLOCK_N2)
    # tl.static_print("BLK_SLICE_FACTOR ", BLK_SLICE_FACTOR)
    bhid = tl.program_id(2)
    off_zh = (stride_h * (bhid % H) + stride_z * (bhid // H)).to(tl.int64)
    pid = tl.program_id(0)

    # offset pointers for batch/head
    Q += off_zh
    K += off_zh
    V += off_zh
    DO += off_zh
    DQ += off_zh
    DK += off_zh
    DV += off_zh

    # load scales
    offs_k = tl.arange(0, BLOCK_DMODEL)

    # THIS BLOCK DOES DK/DV/DR:
    start_n = pid * BLOCK_N1
    start_m = start_n

    SUB_BLOCK_M1: tl.constexpr = BLOCK_M1 // BLK_SLICE_FACTOR
    offs_n = start_n + tl.arange(0, BLOCK_N1)

    dv = tl.zeros([BLOCK_N1, BLOCK_DMODEL], dtype=tl.float32)
    dk = tl.zeros([BLOCK_N1, BLOCK_DMODEL], dtype=tl.float32)

    # load K and V: they stay in SRAM throughout the inner loop.
    k = tl.load(K + offs_n[:, None] * stride_t + offs_k[None, :] * stride_d)
    v = tl.load(V + offs_n[:, None] * stride_t + offs_k[None, :] * stride_d)

    num_steps = BLOCK_N1 // SUB_BLOCK_M1

    # diagonal blocks
    dk, dv = _attn_bwd_dkdv(
        dk,
        dv,
        Q,
        k,
        v,
        qk_scale,
        DO,
        stride_t,
        stride_d,
        H,
        N_CTX,
        SUB_BLOCK_M1,
        BLOCK_N1,
        BLOCK_DMODEL,
        start_n,
        start_m,
        num_steps,
        MASK=True,
    )

    start_m += num_steps * SUB_BLOCK_M1
    num_steps = (N_CTX - start_m) // BLOCK_M1

    # Compute dK and dV for non-masked blocks.
    tl.debug_barrier()
    dk, dv = _attn_bwd_dkdv(
        dk,
        dv,
        Q,
        k,
        v,
        qk_scale,
        DO,
        stride_t,
        stride_d,
        H,
        N_CTX,
        BLOCK_M1,
        BLOCK_N1,
        BLOCK_DMODEL,
        start_n,
        start_m,
        num_steps,
        MASK=False,
    )

    dv_ptrs = DV + offs_n[:, None] * stride_t + offs_k[None, :] * stride_d
    tl.store(dv_ptrs, dv)

    # Write back dK.
    dk *= qk_scale
    dk_ptrs = DK + offs_n[:, None] * stride_t + offs_k[None, :] * stride_d
    tl.store(dk_ptrs, dk)

    # THIS BLOCK DOES DQ:
    start_m = pid * BLOCK_M2
    end_n = start_m + BLOCK_M2

    MASK_BLOCK_N2: tl.constexpr = BLOCK_N2 // BLK_SLICE_FACTOR
    offs_m = start_m + tl.arange(0, BLOCK_M2)

    dq = tl.zeros([BLOCK_M2, BLOCK_DMODEL], dtype=tl.float32)
    do = tl.load(DO + offs_m[:, None] * stride_t + offs_k[None, :] * stride_d)

    # Compute dQ for masked (diagonal) blocks.
    # NOTE: This code scans each row of QK^T backward (from right to left,
    # but inside each call to _attn_bwd_dq, from left to right), but that's
    # not due to anything important.  I just wanted to reuse the loop
    # structure for dK & dV above as much as possible.
    num_steps = BLOCK_M2 // MASK_BLOCK_N2
    dq = _attn_bwd_dq(
        dq,
        K,
        V,
        do,
        stride_t,
        stride_d,
        H,
        N_CTX,
        BLOCK_M2,
        MASK_BLOCK_N2,
        BLOCK_DMODEL,
        start_m,
        end_n - num_steps * MASK_BLOCK_N2,
        num_steps,
        MASK=True,
    )
    end_n -= num_steps * MASK_BLOCK_N2
    # stage 2
    tl.debug_barrier()
    num_steps = end_n // BLOCK_N2
    dq = _attn_bwd_dq(
        dq,
        K,
        V,
        do,
        stride_t,
        stride_d,
        H,
        N_CTX,
        BLOCK_M2,
        BLOCK_N2,
        BLOCK_DMODEL,
        start_m,
        end_n - num_steps * BLOCK_N2,
        num_steps,
        MASK=False,
    )
    # Write back dQ.
    dq_ptrs = DQ + offs_m[:, None] * stride_t + offs_k[None, :] * stride_d
    tl.store(dq_ptrs, dq)


empty = torch.empty(128, device="cuda")


class _attention(torch.autograd.Function):
    PRE_BLOCK = 128
    residual = 0

    @staticmethod
    def forward(ctx, q, k, v, causal, qk_scale):
        """
        q: (batch, num_heads, q_sequence, dim_head)
        k: (batch, num_heads, kv_sequence, dim_head)
        v: (batch, num_heads, kv_sequence, dim_head)
        causal: bool has to be True
        qk_scale: float scale for q*k (usually qk_scale==1/sqrt(dim_head))
        """
        assert causal, "Only causal linear attention is supported"
        input_dtype = q.dtype
        dtype = DTYPE
        # norm_dim = (k.shape[-1])**0.5
        # Normalize q, k, v in 32 bits
        # v = v.to(torch.float32)
        # q = q.to(torch.float32)
        # k = k.to(torch.float32)
        # # v_norm = torch.sqrt(torch.square(v).sum(-1).sum(-1)).unsqueeze(-1).unsqueeze(-1)
        # # q_norm = torch.sqrt(torch.square(q).sum(-1).sum(-1)).unsqueeze(-1).unsqueeze(-1)
        # # k_norm = torch.sqrt(torch.square(k).sum(-1).sum(-1)).unsqueeze(-1).unsqueeze(-1)
        # v_norm = torch.amax(torch.abs(v), dim=(-1, -2), keepdim=True)
        # q_norm = norm_dim * torch.amax(torch.abs(q), dim=(-1, -2), keepdim=True)
        # k_norm = norm_dim * torch.amax(torch.abs(k), dim=(-1, -2), keepdim=True)
        # v = v / v_norm
        # q = q / q_norm
        # k = k / k_norm
        # Cast back to dtype
        v = v.to(dtype)
        q = q.to(dtype)
        k = k.to(dtype)

        # qk_scale = torch.ones([1], dtype=dtype, device=q.device) * qk_scale

        # Extend input to be divisible by PRE_BLOCK
        q, k, v, _attention.residual = extend_input(q, k, v, None, _attention.PRE_BLOCK)

        # _attention.residual = 0
        # shape constraints
        seqlen = q.shape[2]
        Lq, Lk, Lv = q.shape[-1], k.shape[-1], v.shape[-1]
        assert Lq == Lk and Lk == Lv
        assert Lk in {
            16,
            32,
            64,
            128,
        }, "With Triton implementation of linear attention, the head dimension must be in {16, 32, 64, 128}"
        o = torch.empty_like(q)
        # BLOCK_M = 128
        # BLOCK_N = 64 if Lk <= 64 else 32
        # num_stages = 4 if Lk <= 64 else 3
        # num_warps = 4
        # Tuning for H100
        # if torch.cuda.get_device_capability()[0] == 9:
        #     num_warps = 8
        #     num_stages = 7 if Lk >= 64 else 3
        grid = lambda META: (
            triton.cdiv(q.shape[2], META["BLOCK_M"]),
            q.shape[0] * q.shape[1],
            1,
        )
        _attn_fwd[grid](
            q,
            k,
            v,
            qk_scale,
            o,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            o.stride(0),
            o.stride(1),
            o.stride(2),
            o.stride(3),
            q.shape[0],
            q.shape[1],
            N_CTX=q.shape[2],
            # BLOCK_M=BLOCK_M,
            # BLOCK_N=BLOCK_N,
            BLOCK_DMODEL=Lk,
            # num_warps=num_warps,
            # num_stages=num_stages,
        )

        # ctx.save_for_backward(q, k, v, q_norm, k_norm, v_norm)
        ctx.save_for_backward(q, k, v)
        ctx.grid = grid
        ctx.qk_scale = qk_scale
        ctx.BLOCK_DMODEL = Lk
        # return (o[:, :, : seqlen - _attention.residual] * (v_norm * q_norm * k_norm)).to(dtype)
        return o[:, :, : seqlen - _attention.residual].to(input_dtype)

    @staticmethod
    def backward(ctx, do):
        # q, k, v, q_norm, k_norm, v_norm = ctx.saved_tensors
        q, k, v = ctx.saved_tensors
        PRE_BLOCK = _attention.PRE_BLOCK
        # This ensures that q, k, and v can be decomposed into the set PRE_BLOCK
        # do = do.to(torch.float32)
        # do_norm = torch.amax(torch.abs(do), dim=(-1, -2), keepdim=True) + 1e-5
        # do = do / do_norm
        do = torch.cat(
            [
                do,
                torch.zeros(
                    do.shape[0],
                    do.shape[1],
                    q.shape[2] - do.shape[2],
                    do.shape[3],
                    device=do.device,
                    dtype=do.dtype,
                ),
            ],
            dim=2,
        )
        do = do.to(DTYPE).contiguous()
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        # print(do.shape)
        # print(v.shape)
        # assert do.is_contiguous()
        # print(q.stride(), k.stride(), v.stride(), do.stride())
        assert q.stride() == k.stride() == v.stride() == do.stride()
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        BATCH, N_HEAD, N_CTX = q.shape[:3]
        # NUM_WARPS, NUM_STAGES = 4, 1
        # BLOCK_M1, BLOCK_N1, BLOCK_M2, BLOCK_N2 = 32, 128, 128, 32
        # BLK_SLICE_FACTOR = 2
        arg_k = k
        arg_k = arg_k * ctx.qk_scale
        assert (
            N_CTX % PRE_BLOCK == 0
        ), f"N_CTX ({N_CTX}) must be divisible by {PRE_BLOCK}"

        grid = lambda meta: (N_CTX // meta["BLOCK_N1"], 1, BATCH * N_HEAD)
        _attn_bwd[grid](
            q,
            arg_k,
            v,
            ctx.qk_scale,
            do,
            dq,
            dk,
            dv,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),
            N_HEAD,
            N_CTX,
            # BLOCK_M1=BLOCK_M1, BLOCK_N1=BLOCK_N1,
            # BLOCK_M2=BLOCK_M2, BLOCK_N2=BLOCK_N2,
            # BLK_SLICE_FACTOR=BLK_SLICE_FACTOR,
            BLOCK_DMODEL=ctx.BLOCK_DMODEL,
            # num_warps=NUM_WARPS,
            # num_stages=NUM_STAGES,
        )
        dq = dq[:, :, : N_CTX - _attention.residual, :]
        dk = dk[:, :, : N_CTX - _attention.residual, :]
        dv = dv[:, :, : N_CTX - _attention.residual, :]

        # return (dq*(v_norm*k_norm*do_norm)).to(DTYPE), (dk*(v_norm*q_norm*do_norm)).to(DTYPE), (dv*(q_norm*k_norm*do_norm)).to(DTYPE), None, None
        return dq, dk, dv, None, None


triton_linear_attn_func = _attention.apply


def extend_input(q, k, v, do, block_size):
    seq_len = q.shape[2]
    assert q.shape[2] == k.shape[2] == v.shape[2]
    if do is not None:
        assert seq_len == do.shape[2]
    if seq_len % block_size == 0:
        if do is not None:
            return q, k, v, do, 0
        else:
            return q, k, v, 0

    residual = block_size - (seq_len % block_size)
    q = torch.cat(
        [
            q,
            torch.zeros(
                q.shape[0],
                q.shape[1],
                residual,
                q.shape[3],
                device=q.device,
                dtype=q.dtype,
            ),
        ],
        dim=2,
    ).contiguous()
    k = torch.cat(
        [
            k,
            torch.zeros(
                k.shape[0],
                k.shape[1],
                residual,
                k.shape[3],
                device=k.device,
                dtype=k.dtype,
            ),
        ],
        dim=2,
    ).contiguous()
    v = torch.cat(
        [
            v,
            torch.zeros(
                v.shape[0],
                v.shape[1],
                residual,
                v.shape[3],
                device=v.device,
                dtype=v.dtype,
            ),
        ],
        dim=2,
    ).contiguous()
    if do is not None:
        do = torch.cat(
            [
                do,
                torch.zeros(
                    do.shape[0],
                    do.shape[1],
                    residual,
                    do.shape[3],
                    device=do.device,
                    dtype=do.dtype,
                ),
            ],
            dim=2,
        ).contiguous()
        return q, k, v, do, residual
    else:
        return q, k, v, residual
