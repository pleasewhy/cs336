import torch.nn as nn
import torch
import torch.nn.functional as F


class ToyModel(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 10, bias=False)
        self.ln = nn.LayerNorm(10)
        self.fc2 = nn.Linear(10, out_features, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.fc1(x)
        print("fc1.output.dtype=", x.dtype)
        x = self.relu(x)
        print("relu.output.dtype=", x.dtype)
        x = self.ln(x)
        print("ln.output.dtype=", x.dtype)
        x = self.fc2(x)
        print("fc2.output.dtype=", x.dtype)
        return x


batch_size = 30
in_features = 30
out_features = 30
model = ToyModel(in_features, out_features).cuda()
data = torch.rand((batch_size, in_features)).cuda()
target = torch.rand((batch_size, out_features)).cuda()

with torch.autocast(device_type="cuda:0", dtype=torch.bfloat16):
    logits: torch.Tensor = model.forward(data)
    loss = F.mse_loss(logits, target)
    print("loss.dtype", loss.dtype)
    print("logits.dtype", logits.dtype)
    loss.backward()
    print("grad.dtype", model.fc1.weight.grad.dtype)
