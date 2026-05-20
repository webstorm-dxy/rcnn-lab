import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNBackbone(nn.Module):
    """Conv-BN-ReLU-Pool blocks: input [B,C,H,W] -> feature map [B,C_feat,h,w]."""

    def __init__(self, in_channels: int = 3, features: list[int] | None = None):
        super().__init__()
        if features is None:
            features = [64, 128, 256, 512]

        layers: list[nn.Module] = []
        ch = in_channels
        for f in features:
            layers.extend([
                nn.Conv2d(ch, f, kernel_size=3, padding=1),
                nn.BatchNorm2d(f),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ])
            ch = f

        self.conv = nn.Sequential(*layers)
        self.out_channels = ch
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class CNNHead(nn.Module):
    """Pool + classifier: feature map -> logits [B,num_classes]."""

    def __init__(self, in_features: int, num_classes: int = 10, dropout: float = 0.5):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.pool(features)
        x = x.flatten(1)
        return self.classifier(x)


class RCNN(nn.Module):
    """Iterative CNN with trainable depth and cosine-similarity weighted recurrence.

    Each iteration:
      1. Backbone extracts features from the original image.
      2. Previous logits are projected to FiLM (gamma, beta) that modulate features.
      3. Head produces new logits from the modulated features.
      4. Cosine similarity between current and previous softmax weights the logits.

    Final output is a weighted sum across iterations, gated by the learned depth.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        features: list[int] | None = None,
        dropout: float = 0.5,
        n_max: int = 5,
    ):
        super().__init__()
        if features is None:
            features = [64, 128, 256, 512]

        c_feat = features[-1]

        self.backbone = CNNBackbone(in_channels, features)
        self.head = CNNHead(c_feat, num_classes, dropout)
        self.n_max = n_max

        self.logits_projector = nn.Sequential(
            nn.Linear(num_classes, c_feat),
            nn.ReLU(inplace=True),
            nn.Linear(c_feat, 2 * c_feat),
        )

        self.log_alpha = nn.Parameter(torch.zeros(()))

    def _iteration_weights(self, n_eff: torch.Tensor, device) -> torch.Tensor:
        t = torch.linspace(0, self.n_max - 1, self.n_max, dtype=torch.float, device=device)
        w = F.sigmoid((n_eff - t) / 0.5)
        return w / (w.sum() + 1e-8)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = x.shape[0]

        n_eff = F.sigmoid(self.log_alpha) * self.n_max + 1.0

        all_logits: list[torch.Tensor] = []
        prev_logits: torch.Tensor | None = None
        prev_softmax: torch.Tensor | None = None

        for t in range(self.n_max):
            features = self.backbone(x)

            if prev_logits is not None:
                gb = self.logits_projector(prev_logits.clamp(-50, 50))
                gamma, beta = gb.chunk(2, dim=1)
                features = gamma.unsqueeze(-1).unsqueeze(-1) * features + beta.unsqueeze(-1).unsqueeze(-1)

            logits = self.head(features)

            softmax_t = F.softmax(logits, dim=1)
            if prev_softmax is not None:
                cos_sim = F.cosine_similarity(softmax_t, prev_softmax, dim=1)
                cos_sim = cos_sim.clamp(min=0.0)
                logits = logits * cos_sim.unsqueeze(1)

            all_logits.append(logits)
            prev_logits = logits
            prev_softmax = softmax_t

        stacked = torch.stack(all_logits, dim=1)
        w = self._iteration_weights(n_eff, x.device).view(1, -1, 1)
        final_logits = (stacked * w).sum(dim=1)

        return final_logits, n_eff


class CNN(nn.Module):
    """Single-pass CNN, backward-compatible wrapper around Backbone + Head."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        features: list[int] | None = None,
        dropout: float = 0.5,
    ):
        super().__init__()
        if features is None:
            features = [64, 128, 256, 512]
        self.backbone = CNNBackbone(in_channels, features)
        self.head = CNNHead(features[-1], num_classes, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))
