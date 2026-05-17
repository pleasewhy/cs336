import torch
import triton
import triton.testing
import cs336_systems.flash_attn as flash_attn
from cs336_systems.attn import TritonAttention
from cs336_systems.benchmark_attention import Attention as TorchAttention
import pandas as pd
import einops

# 测试 GPU 函数
batch_size = 1
context_length_list = [2**p for p in range(13, 17)]
d_model_list = [2**p for p in range(6, 8)]

data_list = []


def _attention_and_lse(q, k, v, is_causal=False):
    n_queries = q.shape[-2]
    n_keys = k.shape[-2]
    d = q.shape[-1]
    scale = 1 / (d**0.5)
    S = einops.einsum(q, k, "... q d, ... k d -> ... q k") * scale
    if is_causal:
        S = torch.where(
            torch.arange(n_queries, device=S.device)[None, :, None]
            >= torch.arange(n_keys, device=S.device)[None, None, :],
            S,
            -1e6,
        )
    P = torch.softmax(S, dim=-1)
    o = einops.einsum(P, v, "... q k, ... k d -> ... q d")
    # L = torch.logsumexp(S, dim=-1)
    return (o,)


for context_length in context_length_list:
    now = []
    for dim in d_model_list:
        Q = torch.rand((batch_size, context_length, dim)).to(torch.float16).cuda()
        K = torch.rand((batch_size, context_length, dim)).to(torch.float16).cuda()
        V = torch.rand((batch_size, context_length, dim)).to(torch.float16).cuda()
        now.append((Q, K, V))
    data_list.append(now)

# torch_attn = torch.compile(TorchAttention())
torch_attn = torch.nn.functional.scaled_dot_product_attention
triton_attn = torch.compile(flash_attn.TritonFlashAttn.apply)
offical_attn = TritonAttention.apply

triton_df = pd.DataFrame(index=context_length_list, columns=d_model_list)
pytorch_df = pd.DataFrame(index=context_length_list, columns=d_model_list)
for row_param in data_list:
    for param in row_param:
        Q, K, V = param
        context_length = Q.size(1)
        d_model = Q.size(2)
        trition_func = lambda: offical_attn(Q.unsqueeze(1), K.unsqueeze(1), V.unsqueeze(1), True, 1.0)
        # pytorch_func = lambda: _attention_and_lse(Q, K, V, is_causal=True)
        pytorch_func = lambda: torch.nn.functional.scaled_dot_product_attention(Q, K, V, is_causal=True)

        trition_cost_ms = triton.testing.do_bench(trition_func)
        pytorch_cost_ms = triton.testing.do_bench(pytorch_func)
        # pytorch_cost_ms = 0

        print(
            "context_length={} d_model={} trition_cost_ms={} pytorch_cost_ms={}".format(
                context_length, d_model, trition_cost_ms, pytorch_cost_ms
            )
        )
        triton_df.loc[context_length, d_model] = trition_cost_ms
        pytorch_df.loc[context_length, d_model] = pytorch_cost_ms

print(triton_df.to_markdown())
print(pytorch_df.to_markdown())
