import torch, torch.nn as nn
from torchvision import models

# Backbones. "resnet50" is the original ImageNet model. The others are Hugging Face vision transformers whose
# features are far better at "where is this?" than ImageNet features.
#   clip-l14      : OpenAI CLIP ViT-L/14, 224 px
#   streetclip    : CLIP ViT-L/14 @336 px further trained for geolocation on street-level photos (CC-BY-NC 4.0)
#   siglip-so400m : Google SigLIP So400m/14 @384 px (stronger general image-text model, Apache-2.0)
#   dinov2-l      : Meta DINOv2 ViT-L/14 (self-supervised; strong on texture / vegetation / architecture)
# Combine backbones with "+", e.g. "streetclip+siglip-so400m": features are concatenated (frozen only).
CLIP_MEAN, CLIP_STD = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
HALF = [0.5, 0.5, 0.5]
HF_BACKBONES = {  # name: (family, hub id, input size, mean, std)
    "clip-l14": ("clip", "openai/clip-vit-large-patch14", 224, CLIP_MEAN, CLIP_STD),
    "clip-b16": ("clip", "openai/clip-vit-base-patch16", 224, CLIP_MEAN, CLIP_STD),
    "streetclip": ("clip", "geolocal/StreetCLIP", 336, CLIP_MEAN, CLIP_STD),
    "siglip-so400m": ("siglip", "google/siglip-so400m-patch14-384", 384, HALF, HALF),
    "dinov2-l": ("dinov2", "facebook/dinov2-large", 224, IMAGENET_MEAN, IMAGENET_STD),
}
CLIP_NAMES = {k: v[1] for k, v in HF_BACKBONES.items() if v[0] == "clip"}
BACKBONES = ["resnet50"] + list(HF_BACKBONES)

def parts(backbone): return backbone.split("+")

def check_backbone(backbone):
    for p in parts(backbone):
        if p not in BACKBONES: raise ValueError(f"unknown backbone {p!r}; choose from {BACKBONES} (combine with +)")
    if "+" in backbone and "resnet50" in parts(backbone): raise ValueError("resnet50 can't be combined")
    return backbone


class HFBackbone(nn.Module):
    """Hugging Face vision tower -> pooled embedding (CLIP: pre-projection pooled output; SigLIP: attention-pool
    output; DINOv2: layer-normed CLS token)."""
    def __init__(self, name, pretrained=True):
        super().__init__()
        import transformers as tr
        fam, hf = HF_BACKBONES[name][:2]
        cls, cfg = {"clip": (tr.CLIPVisionModel, tr.CLIPVisionConfig), "siglip": (tr.SiglipVisionModel, tr.SiglipVisionConfig),
                    "dinov2": (tr.Dinov2Model, tr.Dinov2Config)}[fam]
        self.vit = cls.from_pretrained(hf) if pretrained else cls(cfg.from_pretrained(hf))
        self.out_dim = self.vit.config.hidden_size
    def forward(self, x):
        return self.vit(pixel_values=x).pooler_output

ClipBackbone = HFBackbone   # old name


class MultiBackbone(nn.Module):
    """Several frozen backbones; input is a list with one tensor per backbone (each has its own size/normalisation)."""
    def __init__(self, names, pretrained=True):
        super().__init__()
        self.names = names
        self.parts = nn.ModuleList([HFBackbone(n, pretrained) for n in names])
        self.out_dim = sum(p.out_dim for p in self.parts)
    def forward(self, xs):
        return torch.cat([p(x) for p, x in zip(self.parts, xs)], -1)


def backbone_info(backbone):
    """(input size, mean, std) a single backbone expects."""
    if backbone == "resnet50":
        return 224, IMAGENET_MEAN, IMAGENET_STD
    return tuple(HF_BACKBONES[backbone][2:])


def build_model(k, head="mlp", pretrained=True, backbone="resnet50", hidden=512):
    """Pre-trained backbone + new classification head (softmax is inside the loss)."""
    if backbone == "resnet50":
        w = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        net = models.resnet50(weights=w)
        n = net.fc.in_features
        net.fc = nn.Identity()
    elif "+" in backbone:
        net = MultiBackbone(parts(backbone), pretrained); n = net.out_dim
    else:
        net = HFBackbone(backbone, pretrained); n = net.out_dim
    if head == "linear":   # == softmax (multi-class logistic) regression on frozen features
        fc = nn.Linear(n, k)
    else:                  # fully connected layers: ReLU + dropout
        fc = nn.Sequential(nn.Linear(n, hidden), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hidden, k))
    return nn.ModuleDict({"backbone": net, "head": fc})

def forward(model, x): return model["head"](model["backbone"](x))

def freeze_backbone(model):
    for p in model["backbone"].parameters(): p.requires_grad = False

def unfreeze_top(model, from_layer="layer4", clip_blocks=4):
    """Fine-tuning: unfreeze the top of the backbone. Returns the unfrozen parameters.
    ResNet: layer4 (or layer3+layer4). CLIP: the last `clip_blocks` transformer blocks + final LayerNorm."""
    bb = model["backbone"]
    if isinstance(bb, MultiBackbone):
        raise ValueError("fine-tuning a combined backbone isn't supported; use --ft-epochs 0")
    if isinstance(bb, HFBackbone):
        if not hasattr(bb.vit, "encoder") and not hasattr(bb.vit, "vision_model"):
            raise ValueError("fine-tuning is only wired up for CLIP backbones")
        vm = getattr(bb.vit, "vision_model", bb.vit)   # transformers <5 wraps the tower in .vision_model
        mods = list(vm.encoder.layers[-clip_blocks:]) + [vm.post_layernorm]
    else:
        names = ["layer4"] if from_layer == "layer4" else ["layer3", "layer4"]
        mods = [getattr(bb, n) for n in names]
    params = []
    for m in mods:
        for p in m.parameters():
            p.requires_grad = True; params.append(p)
    return params
