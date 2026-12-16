from .settings import parse_variant
"""原始 UMI 是生成目标；编码器接收 log1p(UMI)，非 CP10K。"""

import torch
from torch import nn
import torch.nn.functional as F


def layers(widths, ln, drop):
    norm = nn.LayerNorm if ln else nn.BatchNorm1d
    return nn.Sequential(
        *(
            op
            for a, b in zip(widths, widths[1:])
            for op in (nn.Linear(a, b), norm(b), nn.ReLU(), nn.Dropout(drop))
        )
    )


class Encoder(nn.Module):
    def __init__(self, g, ln, entry=False, dropout=0.1):
        super().__init__()
        self.trunk = layers([g, 512, 256, 64], ln, dropout)
        # 输入 LayerNorm 在第一层 Linear 之前，按样本跨基因。患者副本连同该层整体复制。
        if entry:
            self.trunk = nn.Sequential(
                nn.LayerNorm(g, elementwise_affine=False), self.trunk
            )
        # 隐藏层共享。mu 传入患者网络，logvar 参与重参数化和 KL。
        self.mu = nn.Linear(64, 16)
        self.logvar = nn.Linear(64, 16)

    def forward(self, log_input):
        h = self.trunk(log_input)
        return self.mu(h), self.logvar(h)


def zinb(counts, log_mu, theta, gate):
    # log_mu 直接构造 NB logits，避免先 exp 再 log 的溢出
    nb = torch.distributions.NegativeBinomial(
        theta, logits=log_mu - theta.log(), validate_args=False
    )
    expr = F.logsigmoid(-gate) + nb.log_prob(counts)
    return torch.where(counts == 0, torch.logaddexp(F.logsigmoid(gate), expr), expr)


class VAE(nn.Module):
    def __init__(self, g, donors, variant, dropout=0.1, free_bits=0.0):
        super().__init__()
        ln = parse_variant(variant)["ln"]
        self.encoder = Encoder(g, ln, parse_variant(variant)["entry"], dropout)
        self.free_bits = free_bits
        self.conditional = parse_variant(variant)["conditional"]
        self.decoder = layers(
            [16 + (donors if self.conditional else 0), 64, 256, 512], ln, dropout
        )
        self.outputs = nn.Linear(512, g * 2)
        self.dispersion = nn.Parameter(torch.zeros(g))

    def forward(self, counts, donor, weights, beta, return_raw=False):
        mu, lv = self.encoder(counts.log1p())
        # lv 表示 log(方差)。高斯标准差必须为正。
        # 从标准正态采样噪声，乘标准差。不能直接把对数方差传给 Normal。
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        if self.conditional:
            z = torch.cat((z, donor), 1)
        log_mu, gate = self.outputs(self.decoder(z)).float().chunk(2, 1)
        theta = F.softplus(self.dispersion) + 1e-6
        # 逐细胞、逐基因求原始 UMI 对数似然。权重只乘重构项。
        loglike = zinb(counts.float(), log_mu, theta, gate)
        recon = -(loglike if weights is None else weights * loglike).sum(1).mean()
        # 对潜变量维度求和，对细胞求平均。独立于患者损失。
        twice_kl = mu.square() + lv.exp() - lv - 1
        kl_raw = 0.5 * twice_kl.sum(1).mean()
        kl_opt = kl_raw
        if self.free_bits > 0.0:
            kl_opt = (0.5 * twice_kl.mean(dim=0)).clamp_min(self.free_bits).sum()
        result = (recon + beta * kl_opt, recon, kl_opt)
        return (*result, kl_raw) if return_raw else result
