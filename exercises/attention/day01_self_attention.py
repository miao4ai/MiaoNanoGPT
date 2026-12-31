"""Day 1: single-head self-attention from scratch.

Implement the six TODOs independently. Input and output: (B, T, d_model).
Do not use nn.MultiheadAttention or scaled_dot_product_attention.
For now, omit causal masking, dropout and the output projection.
After review, the reusable attention block will become part of the GPT model.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        # TODO 1: Initialize Q, K and V projections using nn.Linear.
        self.Wq = nn.Linear(in_features, out_features)
        self.Wk = nn.Linear(in_features, out_features)
        slef.Wv = nn.Linear(in_features, out_features)
        
    def forward(self, x):
        # TODO 2: Calculate Q, K, V.
        q = self.Wq(x)
        k = self.Wk(x)
        v = self.Wv(x)
        # TODO 3: Calculate attention scores.
        scores = q@k.transpose(-2,-1)
        
        # TODO 4: Scale the scores.
        dimension= k.shape[1]
        scores/=dimension
        
        # TODO 5: Apply softmax.
        weight = F.softmax(scores,dim = -1)
        # TODO 6: Aggregate values and return the output.
        output = weight @ v
        raise NotImplementedError("Complete the Day 1 exercise.")


if __name__ == "__main__":
    torch.manual_seed(42)
    model = SelfAttention(64)
    for b, t in [(2, 8), (3, 5)]:
        x = torch.randn(b, t, 64)
        output = model(x)
        assert output.shape == x.shape, f"Unexpected shape: {output.shape}"
        assert torch.isfinite(output).all(), "NaN or Inf in output"
        print(output.shape)
    print("Basic checks passed.")
