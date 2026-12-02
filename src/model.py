"""DS-CNN : petit CNN à convolutions depthwise separable.

Entrée : une image log-mel (1, 32, 151). Sortie : un logit (score "anormal").
"""
import torch
import torch.nn as nn


class DSBlock(nn.Module):
    """Depthwise 3x3 (un filtre par canal) puis pointwise 1x1 (mélange des canaux)."""

    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.depthwise = nn.Sequential(
            nn.Conv2d(c_in, c_in, 3, stride=stride, padding=1, groups=c_in, bias=False),
            nn.BatchNorm2d(c_in), nn.ReLU())
        self.pointwise = nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out), nn.ReLU())

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class DSCNN(nn.Module):
    """Conv classique (stride 2) -> 4 blocs DS -> moyenne globale -> 1 sortie."""

    def __init__(self, channels=(16, 32, 32, 64, 64), dropout=0.2):
        super().__init__()
        c = channels
        self.stem = nn.Sequential(                       # 32x151 -> 16x76
            nn.Conv2d(1, c[0], 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c[0]), nn.ReLU())
        self.blocks = nn.Sequential(
            DSBlock(c[0], c[1]),                         # 16x76
            DSBlock(c[1], c[2], stride=2),               # 8x38
            DSBlock(c[2], c[3]),                         # 8x38
            DSBlock(c[3], c[4], stride=2))               # 4x19
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),       # Global Average Pooling -> c[4]
            nn.Dropout(dropout), nn.Linear(c[4], 1))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x))).squeeze(1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_macs(model: nn.Module, input_shape=(1, 1, 32, 151)) -> int:
    """Nombre de multiplications-additions pour UNE fenêtre (convs + couches denses)."""
    macs = []

    def hook(module, inp, out):
        if isinstance(module, nn.Conv2d):
            k = module.kernel_size[0] * module.kernel_size[1] * module.in_channels // module.groups
            macs.append(out.numel() * k)
        elif isinstance(module, nn.Linear):
            macs.append(module.in_features * module.out_features)

    hooks = [m.register_forward_hook(hook) for m in model.modules()
             if isinstance(m, (nn.Conv2d, nn.Linear))]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(input_shape))
    for h in hooks:
        h.remove()
    return int(sum(macs))


def layer_table(model: nn.Module, input_shape=(1, 1, 32, 151)):
    """Tableau couche par couche : sortie, paramètres, MACs (pour le notebook et le papier)."""
    rows = []

    def hook(module, inp, out):
        params = sum(p.numel() for p in module.parameters())
        if isinstance(module, nn.Conv2d):
            k = module.kernel_size[0] * module.kernel_size[1] * module.in_channels // module.groups
            kind = "depthwise" if module.groups > 1 else ("pointwise" if module.kernel_size == (1, 1) else "conv 3x3")
            rows.append((kind, tuple(out.shape[1:]), params, out.numel() * k))
        elif isinstance(module, nn.Linear):
            rows.append(("dense", tuple(out.shape[1:]), params, module.in_features * module.out_features))

    hooks = [m.register_forward_hook(hook) for m in model.modules()
             if isinstance(m, (nn.Conv2d, nn.Linear))]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(input_shape))
    for h in hooks:
        h.remove()
    return rows
