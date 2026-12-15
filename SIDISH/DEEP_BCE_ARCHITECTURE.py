"""DeepCox → DeepBCE。迁移编码主干和均值层，其他 VAE 参数留在单细胞训练中。"""

from torch import nn
from copy import deepcopy


class DeepBCE(nn.Module):
    def __init__(self, enc, freeze=False, style="legacy", dropout=0.2):
        super().__init__()
        # 官方 children()[:-1] 对应 before_last_layer + fc_mean。显式命名以免误删层。
        self.encoder = nn.Sequential(deepcopy(enc.trunk), deepcopy(enc.mu))
        self.encoder.requires_grad_(not freeze)
        self.style = style
        if style == "legacy":
            # 保留 41042 的参数名，便于读取历史患者模型。
            self.head = nn.Sequential(
                nn.Linear(16, 192), nn.Tanh(), nn.Dropout(dropout), nn.Linear(192, 1)
            )
        elif style == "upstream":
            # 对应 DEEP_COX_ARCHITECTURE.forward 的两次 af(dr(x)) 和无偏置输出。
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Tanh(),
                nn.Linear(16, 192),
                nn.Dropout(dropout),
                nn.Tanh(),
                nn.Linear(192, 1, bias=False),
            )
        else:
            raise ValueError(style)

    def forward(self, x):
        # 返回原始 logit。BCEWithLogitsLoss 内部完成稳定的 sigmoid 计算。
        return self.head(self.encoder(x)).flatten()
