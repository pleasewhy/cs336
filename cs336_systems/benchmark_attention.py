from __future__ import annotations

import math
import numpy as np
import pandas as pd
from einops import rearrange, einsum
import timeit
import gc


import torch
import torch.nn as nn
from torch import Tensor
from jaxtyping import Float, Bool, Int

import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(
        self,
    ):
        super().__init__()

    def forward(
        self,
        Q: Float[Tensor, " ... queries d_k"],
        K: Float[Tensor, " ... keys    d_k"],
        V: Float[Tensor, " ... keys    d_v"],
        is_causal,
    ) -> Float[Tensor, " ... queries d_v"]:

        d_k = K.shape[-1]
        attention_scores = einsum(Q, K, "... query d_k, ... key d_k -> ... query key") / math.sqrt(d_k)

        if is_causal:
            n_queries = Q.size(1)
            n_keys = K.size(1)
            attention_scores = torch.where(
                torch.arange(n_queries, device=attention_scores.device)[None, :, None]
                >= torch.arange(n_keys, device=attention_scores.device)[None, None, :],
                attention_scores,
                -4e4,
            )
        attention_weights = F.softmax(attention_scores, dim=-1)  # Softmax over the key dimension
        return einsum(attention_weights, V, "... query key, ... key d_v ->  ... query d_v")


def forward(model, Q, K, V, mask):
    model.forward(Q, K, V, mask)
    torch.cuda.synchronize()


def backward(model, Q, K, V, mask):
    loss = model.forward(Q, K, V, mask).sum()
    loss.backward()
    torch.cuda.synchronize()


def benchmark(
    func,
    compile=False,
    batch_size=8,
    context_length=256,
    d_model=512,
):
    Q = torch.rand((batch_size, context_length, d_model)).cuda().requires_grad_()
    K = torch.rand((batch_size, context_length, d_model)).cuda().requires_grad_()
    V = torch.rand((batch_size, context_length, d_model)).cuda().requires_grad_()
    causal_mask = torch.tril(torch.ones((context_length, context_length))).bool().cuda()
    model = Attention().cuda()
    if compile:
        model = torch.compile(model)
    for i in range(10):
        func(model, Q, K, V, causal_mask)

    cost_list = []
    for i in range(10):
        start = timeit.default_timer()
        func(model, Q, K, V, causal_mask)
        cost_list.append(timeit.default_timer() - start)
    return np.array(cost_list)


if __name__ == "__main__":
    batch_size = 8
    d_model_list = [16, 32, 64, 128]
    context_length_list = [256, 1024, 4096, 8192, 16384]
    # Create a DataFrame with context_length_list as index and d_model_list as columns
    df = pd.DataFrame(index=context_length_list, columns=d_model_list)
    compile_df = pd.DataFrame(index=context_length_list, columns=d_model_list)
    torch.cuda.memory._record_memory_history(max_entries=1000000)
    for context_length in context_length_list:
        for d_model in d_model_list:
            compile_cost = benchmark(forward, True, batch_size, context_length, d_model).mean() * 1000
            cost = benchmark(forward, False, batch_size, context_length, d_model).mean() * 1000
            # print("context_length={} d_model={} cost={}", context_length, d_model, cost)
            df.loc[context_length, d_model] = cost  # Convert to milliseconds
            compile_df.loc[context_length, d_model] = compile_cost  # Convert to milliseconds
    torch.cuda.memory._dump_snapshot("forward_memory_snapshot.pickle")
    print("bench forward")
    print(df.to_markdown())
    print(compile_df.to_markdown())

    gc.collect()
    torch.cuda.empty_cache()
    print("memory_allocated={}".format(torch.cuda.memory_allocated()))
    for context_length in context_length_list:
        for d_model in d_model_list:
            cost = benchmark(backward, batch_size, context_length, d_model).mean() * 1000
            print("context_length={} d_model={} cost={}", context_length, d_model, cost)
            df.loc[context_length, d_model] = cost  # Convert to milliseconds
    torch.cuda.memory._dump_snapshot("backward_memory_snapshot.pickle")
    torch.cuda.memory._record_memory_history(enabled=None)
    print("bench backward")
    print(df.to_markdown())
