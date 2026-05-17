from cs336_basics.model import BasicsTransformerLM
import torch
import torch.nn.functional as F
import timeit
import numpy as np
from contextlib import nullcontext


class TransformerConfig:
    def __init__(self, d_model: int, d_ff: int, num_layers: int, num_heads: int):
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_layers = num_layers
        self.num_heads = num_heads


def step(model, vocab_size: int, context_length: int, batch_size):
    train_data = torch.randint(0, vocab_size, (batch_size, context_length), device="cuda:0")
    train_target = torch.randint(0, vocab_size, (batch_size, context_length), device="cuda:0")

    start = timeit.default_timer()
    train_logits = model.forward(train_data)
    train_loss = F.cross_entropy(train_logits.view(-1, train_logits.size(-1)), train_target.view(-1))
    torch.cuda.synchronize()
    forward_cost = timeit.default_timer() - start

    start = timeit.default_timer()
    train_loss.backward()
    torch.cuda.synchronize()
    backward_cost = timeit.default_timer() - start
    return (forward_cost, backward_cost)


def benchmark(
    transformer_config: TransformerConfig,
    use_auto_cast: False,
    vocab_size: int = 10000,
    context_length: int = 128,
    batch_size=8,
    rope_theta=10000,
    warmup_iter=10,
    benchmark_iter=10,
):
    model = BasicsTransformerLM(
        vocab_size,
        context_length,
        transformer_config.d_model,
        transformer_config.num_layers,
        transformer_config.num_heads,
        transformer_config.d_ff,
        rope_theta,
    ).cuda()
    for _ in range(warmup_iter):
        (forward_cost, backward_cost) = step(model, vocab_size, context_length, batch_size)

    all_forward_cost = []
    all_backward_cost = []

    if use_auto_cast:
        autocast_ctx = torch.autocast(device_type="cuda:0", dtype=torch.bfloat16)  # 需要管理文件的上下文
    else:
        autocast_ctx = nullcontext()  # 不需要管理资源，用 nullcontext

    with autocast_ctx:
        torch.cuda.memory._record_memory_history(max_entries=1000000)
        for _ in range(benchmark_iter):
            (forward_cost, backward_cost) = step(model, vocab_size, context_length, batch_size)
            all_forward_cost.append(forward_cost)
            all_backward_cost.append(backward_cost)
        torch.cuda.memory._dump_snapshot("memory_snapshot.pickle")
        # Stop recording history.
        torch.cuda.memory._record_memory_history(enabled=None)

    all_forward_cost = np.array(all_forward_cost) * 1000
    all_backward_cost = np.array(all_backward_cost) * 1000

    print("num_params=", model.get_num_params() / (1024 * 1024))
    print("use_auto_cast=", use_auto_cast)
    print("forward_cost mean={}ms std={}".format(all_forward_cost.mean(), all_forward_cost.std()))
    print("backward_cost mean={}ms std={}".format(all_backward_cost.mean(), all_backward_cost.std()))


if __name__ == "__main__":

    config_dict = dict()
    config_dict["small"] = TransformerConfig(d_model=768, d_ff=3072, num_layers=12, num_heads=12)
    config_dict["medium"] = TransformerConfig(d_model=1024, d_ff=4096, num_layers=24, num_heads=16)
    config_dict["large"] = TransformerConfig(d_model=1280, d_ff=5120, num_layers=36, num_heads=20)
    # config_dict["xl"] = TransformerConfig(d_model=1600, d_ff=6400, num_layers=48, num_heads=25)
    # config_dict["2.7b"] = TransformerConfig(d_model=2560, d_ff=10240, num_layers=32, num_heads=32)
    for name, config in config_dict.items():
        print("name=", name)
        benchmark(config, use_auto_cast=True)
