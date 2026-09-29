"""Simple exponential moving average of model weights."""

from __future__ import annotations

import copy

import torch


class TraditionalEMA:
    """EMA tracker used during distillation (halflife in mega-images)."""

    @torch.no_grad()
    def __init__(self, net, halflife_Mimg=float("inf"), rampup_ratio=0.09):
        self.net = net
        self.halflife_Mimg = halflife_Mimg
        self.rampup_ratio = rampup_ratio
        self.ema = copy.deepcopy(net).eval().requires_grad_(False)

    @torch.no_grad()
    def reset(self):
        for p_net, p_ema in zip(self.net.parameters(), self.ema.parameters()):
            p_ema.copy_(p_net)
        for p_net, p_ema in zip(self.net.buffers(), self.ema.buffers()):
            p_ema.copy_(p_net)

    @torch.no_grad()
    def update(self, cur_nimg, batch_size):
        halflife_Mimg = self.halflife_Mimg
        if self.rampup_ratio is not None:
            halflife_Mimg = min(halflife_Mimg, cur_nimg / 1e6 * self.rampup_ratio)
        beta = 0.5 ** (batch_size / max(halflife_Mimg * 1e6, 1e-8))

        for p_net, p_ema in zip(self.net.parameters(), self.ema.parameters()):
            p_ema.lerp_(p_net, 1 - beta)

        for p_net, p_ema in zip(self.net.buffers(), self.ema.buffers()):
            if p_net.dtype in [torch.float32, torch.float16, torch.bfloat16]:
                p_ema.lerp_(p_net, 1 - beta)

    def state_dict(self):
        return self.ema.state_dict()

    def load_state_dict(self, state):
        self.ema.load_state_dict(state)
