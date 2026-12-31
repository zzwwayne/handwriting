"""Single-logit adapters for the four reference networks."""

from torch import nn
from torch.nn import functional as F

NAMES = ("espnet", "lednet", "malunet", "egeunet")


class ESPNet(nn.Module):
    def __init__(self):
        super().__init__()
        from data.references.esp import ESPNet as Backbone

        # Five parallel branches require multi-channel decoder features.
        self.net = Backbone(classes=20, p=2, q=8)
        self.head = nn.Conv2d(20, 1, 1)

    def forward(self, x):
        return self.head(self.net(x))


class LEDNet(nn.Module):
    def __init__(self):
        super().__init__()
        from data.references.led2 import APN_Module, Encoder

        self.encoder = Encoder(2)
        del self.encoder.output_conv  # encoder-only pretraining head
        self.apn = APN_Module(128, 2)

    def forward(self, x):
        logits = self.apn(self.encoder(x))
        binary = logits[:, 1:2] - logits[:, 0:1]
        return F.interpolate(
            binary, size=x.shape[-2:], mode="bilinear", align_corners=True
        )


class EGE(nn.Module):
    def __init__(self):
        super().__init__()
        from data.references.ege import EGEUNet

        self.net = EGEUNet()

    def forward(self, x):
        # Retain bridge guidance. Optimize only the final logits for parity.
        return self.net(x)[1]


def create(name):
    if name == "malunet":
        from data.references.mal import MALUNet

        return MALUNet()
    return {"espnet": ESPNet, "lednet": LEDNet, "egeunet": EGE}[name]()
