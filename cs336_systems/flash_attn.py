import torch
import math
from einops import einsum, rearrange
import einx
import triton
import triton.language as tl


# Step 1: 定义自定义的 autograd Function
class TorchFlashAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, is_causal=False):
        batch_size = Q.size(0)
        context_length = Q.size(-2)
        scale = 1 / (Q.size(-1) ** 0.5)
        query_block_size = 16 if context_length >= 16 else context_length
        key_block_size = 16 if context_length >= 16 else context_length
        query_num_block = math.ceil(context_length / query_block_size)
        key_num_block = math.ceil(context_length / key_block_size)

        O = torch.zeros_like(Q)  # (context_length, d)
        L = torch.zeros((batch_size, context_length))  # (context_length)
        for b in range(batch_size):
            Qb = Q[b]
            Kb = K[b]
            Vb = V[b]
            Ob = O[b]
            Lb = L[b]
            for i in range(query_num_block):
                Qi = Qb[query_block_size * i : query_block_size * (i + 1)]
                Oi = torch.zeros_like(Qi)  # query_block_size * d
                li = torch.zeros((query_block_size, 1)).cuda()  # (query_block_size, 1)
                last_max = li - torch.inf  # (query_block_size, 1)
                for j in range(key_num_block):
                    Kj = Kb[key_block_size * j : key_block_size * (j + 1)]
                    Vj = Vb[key_block_size * j : key_block_size * (j + 1)]
                    S_ij = (
                        einsum(Qi, Kj, "... q d, ... k d -> ... q k") * scale
                    )  # 注意力分数, query_block_size x key_block_size
                    now_max = torch.maximum(last_max, S_ij.max(dim=-1, keepdim=True).values)  # query_block_size
                    P_ij = torch.exp(S_ij - now_max)
                    li = torch.exp(last_max - now_max) * li + P_ij.sum(dim=-1, keepdim=True)
                    # print("S_ij", S_ij)
                    # print("P_ij", P_ij)
                    # print("last_max", last_max)
                    # print("now_max", now_max)
                    # print("li", li)
                    Oi = torch.exp(last_max - now_max) * Oi + P_ij @ Vj
                    last_max = now_max
                Oi = Oi / li  # (query_block_size, d)
                Li = last_max + torch.log(li)  # (query_block_size, 1)
                Ob[query_block_size * i : query_block_size * (i + 1)] = Oi
                Lb[query_block_size * i : query_block_size * (i + 1)] = Li.flatten()
        ctx.save_for_backward(L, Q, K, V, O)
        return O

    @staticmethod
    def backward(ctx, grad_output):
        L, Q, K, V, O = ctx.saved_tensors
        backward_func = torch.compile(attn_backward)
        return backward_func(L, Q, K, V, O, grad_output)


class TritonFlashAttn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, is_causal=False):
        Q_input_shape = Q.shape
        K_input_shape = K.shape
        V_input_shape = V.shape
        batch_size = Q.size(0)
        D = Q.size(-1)
        N_QUERIES = Q_input_shape[1]
        N_KEYS = K_input_shape[1]

        assert Q.is_contiguous() and K.is_contiguous and V.is_contiguous
        assert Q.is_cuda and K.is_cuda and V.is_cuda
        Q = Q.reshape((batch_size, N_QUERIES, D))
        K = K.reshape((batch_size, N_KEYS, D))
        V = V.reshape((batch_size, N_KEYS, D))
        O = torch.zeros_like(Q).cuda()
        L = torch.zeros(Q_input_shape[0:-1]).to(dtype=Q.dtype).cuda()
        TILE_SIZE = 16
        flash_fwd_kernel[(N_QUERIES // TILE_SIZE, batch_size)](
            Q,
            K,
            V,
            O,
            L,
            Q.stride(0),
            Q.stride(1),
            Q.stride(2),
            K.stride(0),
            K.stride(1),
            K.stride(2),
            V.stride(0),
            V.stride(1),
            V.stride(2),
            O.stride(0),
            O.stride(1),
            O.stride(2),
            L.stride(0),
            L.stride(1),
            N_QUERIES,
            N_KEYS,
            1 / (D**0.5),
            D,
            TILE_SIZE,
            TILE_SIZE,
            is_causal,
        )
        ctx.is_causal = is_causal
        ctx.save_for_backward(L, Q, K, V, O)
        return O

    @staticmethod
    def backward(ctx, grad_output):
        L, Q, K, V, O = ctx.saved_tensors
        backward_func = torch.compile(attn_backward)
        return backward_func(L, Q, K, V, O, grad_output, ctx.is_causal)


def attn_backward(L, Q, K, V, O, dO, is_causal=False):
    scale = 1 / (Q.size(-1) ** 0.5)

    N_QUERIES = Q.shape[1]
    N_KEYS = K.shape[1]
    D = einx.multiply("... , ... -> ...", O, dO)
    D = einx.sum("b querys d->b querys", D)

    S = einx.dot("b querys d, b keys d -> b querys keys", Q, K) * scale
    if is_causal:
        S = torch.where(
            torch.arange(N_QUERIES, device=S.device)[None, :, None]
            >= torch.arange(N_KEYS, device=S.device)[None, None, :],
            S,
            -1e6,
        )

    P_ij = torch.exp(einx.subtract("b querys keys, b querys -> b querys keys", S, L))
    dV = einx.dot("b querys keys, b querys d -> b keys d", P_ij, dO)
    dP = einx.dot("b querys [d], b keys [d]-> b querys keys", dO, V)

    dP_sub_D = einx.subtract("b querys keys, b querys -> b querys keys", dP, D)

    dS_ij = einx.multiply("..., ...->...", P_ij, dP_sub_D)
    dQ = einx.dot("b querys keys, b keys d-> b querys d", dS_ij, K) * scale
    dK = einx.dot("b querys keys, b querys d-> b keys d", dS_ij, Q) * scale
    return dQ, dK, dV, None


@triton.autotune(
    configs=[
        triton.Config(kwargs={}, num_stages=3),
        # triton.Config(kwargs={}, num_stages=3),
    ],
    key=["x_size"],  # the two above configs will be evaluated anytime
    # the value of x_size changes
)
@triton.jit
def flash_fwd_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    L_ptr,
    stride_qb,
    stride_qq,
    stride_qd,
    stride_kb,
    stride_kk,
    stride_kd,
    stride_vb,
    stride_vk,
    stride_vd,
    stride_ob,
    stride_oq,
    stride_od,
    stride_lb,
    stride_lq,
    N_QUERIES,
    N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causal: tl.constexpr,
):
    # 程序索引
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)

    # 使用每个张量的批次步长，将每个指针偏移相应的批次索引
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )

    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    Qi = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="nan")
    Oi = tl.zeros((Q_TILE_SIZE, D), dtype=Qi.dtype)
    li: tl.tensor = tl.zeros((Q_TILE_SIZE, 1), dtype=tl.float32)  # (Q_TILE_SIZE, 1)
    last_max = li - float("inf")  # (Q_TILE_SIZE, 1)
    num_block = tl.cdiv(N_KEYS, K_TILE_SIZE)
    rows = tl.arange(0, Q_TILE_SIZE).reshape((Q_TILE_SIZE, 1)) + query_tile_index * Q_TILE_SIZE
    raw_cols = tl.arange(0, K_TILE_SIZE)
    for j in range(num_block):
        Kj = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="nan")
        Vj = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="nan")

        S_ij = scale * tl.dot(Qi, Kj.trans())  # 注意力分数, (Q_TILE_SIZE, K_TILE_SIZE)

        if is_causal:
            cols = raw_cols + j * K_TILE_SIZE
            mask = rows >= cols
            S_ij = tl.where(mask, S_ij, -1.0e6)

        now_max = tl.maximum(last_max, tl.max(S_ij, axis=-1, keep_dims=True))  # Q_TILE_SIZE
        P_ij = tl.exp(S_ij - now_max)
        li = tl.exp(last_max - now_max) * li + tl.sum(P_ij, axis=-1, keep_dims=True, dtype=Qi.dtype)
        Oi = tl.exp(last_max - now_max).to(Qi.dtype) * Oi + tl.dot(P_ij.to(Qi.dtype), Vj, out_dtype=Qi.dtype)
        last_max = now_max
        K_block_ptr = tl.advance(K_block_ptr, (K_TILE_SIZE, 0))
        V_block_ptr = tl.advance(V_block_ptr, (K_TILE_SIZE, 0))
    Oi = (Oi / li).to(Qi.dtype)  # (Q_TILE_SIZE, d)
    Li = last_max + tl.log(li)  # (Q_TILE_SIZE, 1)
    Li = tl.reshape(Li, [Q_TILE_SIZE]).to(Qi.dtype)  # 将形状从[16,1]转为[16]
    tl.store(O_block_ptr, Oi, boundary_check=(0, 1))
    tl.store(L_block_ptr, Li, boundary_check=(0,))
