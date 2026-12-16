"""Class-conditional MFDiT with the state-dict layout of haidog-yaqub/MeanFlow@787c240.

Adapted from models/dit.py under the MIT license (Copyright 2025 Jiarui Hai).
The full license accompanies this example in meanflow_exp.py.
"""

import math
from collections import OrderedDict

import torch
from torch import nn


class TimeEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))
        self.register_buffer("freq", torch.exp(-math.log(10000) * torch.arange(128).float() / 128), persistent=False)

    def forward(self, t):
        angle = (t * 1000)[:, None].float() * self.freq
        return self.mlp(torch.cat((angle.cos(), angle.sin()), dim=-1))


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, width * 3)
        self.q_norm = nn.RMSNorm(width // heads)
        self.k_norm = nn.RMSNorm(width // heads)
        self.proj = nn.Linear(width, width)

    def forward(self, x):
        batch, tokens, width = x.shape
        q, k, v = self.qkv(x).reshape(batch, tokens, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        attention = (self.q_norm(q) @ self.k_norm(k).transpose(-2, -1)) * (q.shape[-1] ** -0.5)
        out = (attention.softmax(dim=-1) @ v).transpose(1, 2).reshape_as(x)
        return self.proj(out)


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1 = nn.RMSNorm(width, elementwise_affine=False)
        self.attn = Attention(width, heads)
        self.norm2 = nn.RMSNorm(width, elementwise_affine=False)
        self.mlp = nn.Sequential(
            OrderedDict(
                fc1=nn.Linear(width, 4 * width), act=nn.GELU(approximate="tanh"), fc2=nn.Linear(4 * width, width)
            )
        )
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))

    def forward(self, x, c):
        shift, scale, gate, shift2, scale2, gate2 = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate * self.attn(self.norm1(x) * (1 + scale) + shift)
        return x + gate2 * self.mlp(self.norm2(x) * (1 + scale2) + shift2)


class Head(nn.Module):
    def __init__(self, width, patch):
        super().__init__()
        self.norm_final = nn.RMSNorm(width, elementwise_affine=False)
        self.linear = nn.Linear(width, 3 * patch**2)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        return self.linear(self.norm_final(x) * (1 + scale) + shift)


class ReferenceDiT(nn.Module):
    """CIFAR-10 MFDiT, including independent t/r/w embedders and both modulated heads."""

    def __init__(self, classes, width, depth, heads, patch):
        super().__init__()
        self.null_class = classes
        self.patch = patch
        self.x_embedder = nn.Sequential(OrderedDict(proj=nn.Conv2d(3, width, patch, stride=patch)))
        self.t_embedder = TimeEmbedding(width)
        self.r_embedder = TimeEmbedding(width)
        self.w_embedder = TimeEmbedding(width)
        self.y_embedder = nn.Sequential(OrderedDict(embedding=nn.Embedding(classes + 1, width)))
        side = 32 // patch
        x, y = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="xy")
        omega = 1 / (10000 ** (torch.arange(width // 4, dtype=torch.float64) / (width // 4)))
        x, y = x.reshape(-1, 1) * omega, y.reshape(-1, 1) * omega
        self.pos_embed = nn.Parameter(torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim=1).float()[None])
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.final_layer_v = Head(width, patch)
        self.final_layer_u = Head(width, patch)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.xavier_uniform_(self.x_embedder.proj.weight.flatten(1))
        nn.init.zeros_(self.x_embedder.proj.bias)
        nn.init.normal_(self.y_embedder.embedding.weight, std=0.02)
        for embed in (self.t_embedder, self.r_embedder, self.w_embedder):
            for linear in (embed.mlp[0], embed.mlp[2]):
                nn.init.normal_(linear.weight, std=0.02)
        for layer in (*self.blocks, self.final_layer_v, self.final_layer_u):
            nn.init.zeros_(layer.adaLN_modulation[-1].weight)
            nn.init.zeros_(layer.adaLN_modulation[-1].bias)
        for head in (self.final_layer_u, self.final_layer_v):
            nn.init.zeros_(head.linear.weight)
            nn.init.zeros_(head.linear.bias)

    def unpatch(self, tokens):
        side = 32 // self.patch
        pixels = tokens.reshape(-1, side, side, self.patch, self.patch, 3)
        return pixels.permute(0, 5, 1, 3, 2, 4).reshape(-1, 3, 32, 32)

    def forward(self, images, t, r, labels, guidance):
        x = self.x_embedder(images).flatten(2).transpose(1, 2) + self.pos_embed
        c = self.t_embedder(t) + self.r_embedder(r) + self.w_embedder(guidance / 7.5) + self.y_embedder(labels)
        for block in self.blocks:
            x = block(x, c[:, None])
        return self.unpatch(self.final_layer_u(x, c[:, None])), self.unpatch(self.final_layer_v(x, c[:, None]))
