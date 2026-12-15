"""Modèles : DS-CNN, professeur, et hybrides DS-CNN + attention.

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


class TeacherCNN(nn.Module):
    """Modèle "professeur" : CNN classique ~40 fois plus gros que le DS-CNN, sans contrainte de taille.

    Il ne va jamais sur la montre : il sert seulement à guider le DS-CNN (distillation).
    """

    def __init__(self, channels=(32, 64, 128, 256), dropout=0.3):
        super().__init__()
        layers, c_in = [], 1
        for c in channels:                               # conv 3x3 classique + réduction par 2
            layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
                       nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(c_in, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


# ---------------------------------------------------------------------------
# Modèles hybrides : le DS-CNN (vision locale ~0,5 s) + une attention légère (vision sur les 3 s).
# Même tronc que le DS-CNN ; seule la fin change, pour une comparaison à armes égales.
#   - "hybrid_temporal" : self-attention entre les 19 instants (tokens = morceaux du temps, idée de PatchTST)
#   - "hybrid_channel"  : attention entre les 64 canaux, coût linéaire en tokens (idée d'EdgeNeXt)
#   - "hybrid_pool"     : moyenne finale remplacée par une moyenne pondérée apprise (attention pooling)
# ---------------------------------------------------------------------------

class HybridBase(nn.Module):
    """Tronc DS-CNN -> 19 tokens (un par instant), chacun décrit par 64 canaux."""

    def __init__(self, channels=(16, 32, 32, 64, 64)):
        super().__init__()
        backbone = DSCNN(channels)
        self.stem, self.blocks = backbone.stem, backbone.blocks
        self.c = channels[-1]

    def tokens(self, x):
        f = self.blocks(self.stem(x))            # (B, 64, 4 fréquences, 19 instants)
        return f.mean(dim=2).transpose(1, 2)     # moyenne sur les fréquences -> (B, 19, 64)

    def attention_macs(self) -> int:             # produits de matrices de l'attention (pas des nn.Linear)
        return 0


class HybridTemporal(HybridBase):
    """Self-attention : chaque instant regarde les 19 instants de la fenêtre.

    Z = softmax(Q Kᵀ / √d) V, avec Q, K, V = X W_Q, X W_K, X W_V  (une couche, 2 têtes, d = 32)
    """

    def __init__(self, d=32, heads=2, n_tokens=19, dropout=0.2):
        super().__init__()
        self.d, self.heads, self.n = d, heads, n_tokens
        self.proj = nn.Linear(self.c, d)                         # 64 -> 32
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, d))     # "je suis l'instant i" (appris)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 1))

    def forward(self, x):
        t = self.proj(self.tokens(x)) + self.pos                 # (B, 19, 32)
        b, n, d = t.shape
        h, dh = self.heads, d // self.heads
        q, k, v = self.qkv(self.norm1(t)).reshape(b, n, 3, h, dh).permute(2, 0, 3, 1, 4).unbind(0)
        a = torch.softmax(q @ k.transpose(-2, -1) / dh ** 0.5, dim=-1)   # (B, h, 19, 19)
        z = (a @ v).transpose(1, 2).reshape(b, n, d)
        t = t + self.out(z)                                      # résiduel : l'attention ajoute, n'écrase pas
        t = t + self.ffn(self.norm2(t))
        return self.head(t.mean(dim=1)).squeeze(1)

    def attention_macs(self) -> int:
        return 2 * self.n * self.n * self.d                      # Q·Kᵀ puis A·V


class HybridChannel(HybridBase):
    """Attention "transposée" d'EdgeNeXt : les 64 CANAUX se regardent (matrice 64 x 64).

    Le coût grandit linéairement avec le nombre d'instants, au lieu de quadratiquement.
    """

    def __init__(self, n_tokens=19, dropout=0.2):
        super().__init__()
        self.n = n_tokens
        self.norm = nn.LayerNorm(self.c)
        self.qkv = nn.Linear(self.c, 3 * self.c)
        self.out = nn.Linear(self.c, self.c)
        self.temperature = nn.Parameter(torch.ones(1))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.c, 1))

    def forward(self, x):
        t = self.tokens(x)                                       # (B, 19, 64)
        q, k, v = self.qkv(self.norm(t)).chunk(3, dim=-1)        # (B, 19, 64) chacun
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))         # (B, 64, 19) : un vecteur par canal
        q = q / (q.norm(dim=-1, keepdim=True) + 1e-6)
        k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
        a = torch.softmax(q @ k.transpose(-2, -1) * self.temperature, dim=-1)   # (B, 64, 64)
        t = t + self.out((a @ v).transpose(1, 2))
        return self.head(t.mean(dim=1)).squeeze(1)

    def attention_macs(self) -> int:
        return 2 * self.c * self.c * self.n


class HybridPool(HybridBase):
    """Attention pooling : au lieu de la moyenne simple des 19 instants, une moyenne pondérée apprise.

    poids_i = softmax(score(token_i)) ; sortie = somme(poids_i * token_i). Quelques dizaines de paramètres.
    """

    def __init__(self, dropout=0.2):
        super().__init__()
        self.score = nn.Linear(self.c, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.c, 1))

    def forward(self, x):
        t = self.tokens(x)                                       # (B, 19, 64)
        w = torch.softmax(self.score(t), dim=1)                  # (B, 19, 1) : importance de chaque instant
        return self.head((w * t).sum(dim=1)).squeeze(1)


MODELS = {"dscnn": DSCNN, "teacher": TeacherCNN, "hybrid_temporal": HybridTemporal,
          "hybrid_channel": HybridChannel, "hybrid_pool": HybridPool}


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
            macs.append(out.numel() * module.in_features)        # appliquée à chaque token

    hooks = [m.register_forward_hook(hook) for m in model.modules()
             if isinstance(m, (nn.Conv2d, nn.Linear))]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(input_shape))
    for h in hooks:
        h.remove()
    extra = model.attention_macs() if hasattr(model, "attention_macs") else 0
    return int(sum(macs) + extra)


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
            rows.append(("dense", tuple(out.shape[1:]), params, out.numel() * module.in_features))

    hooks = [m.register_forward_hook(hook) for m in model.modules()
             if isinstance(m, (nn.Conv2d, nn.Linear))]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(input_shape))
    for h in hooks:
        h.remove()
    return rows
