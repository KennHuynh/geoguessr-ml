import torch, torch.nn as nn
from torchvision import models

# Backbones. "resnet50" is the original ImageNet model. The CLIP ones are vision transformers trained on
# image-text pairs; their features are far better at "where is this?" than ImageNet features.
#   clip-l14   : OpenAI CLIP ViT-L/14, 224 px
#   streetclip : CLIP ViT-L/14 @336 px further trained for geolocation on street-level photos (CC-BY-NC 4.0)
CLIP_NAMES = {"clip-l14": "openai/clip-vit-large-patch14", "clip-b16": "openai/clip-vit-base-patch16",
              "streetclip": "geolocal/StreetCLIP"}
CLIP_MEAN, CLIP_STD = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
BACKBONES = ["resnet50"] + list(CLIP_NAMES)


class ClipBackbone(nn.Module):
    """CLIP vision tower -> pooled (pre-projection) embedding."""
    def __init__(self, name, pretrained=True):
        super().__init__()
        from transformers import CLIPVisionModel, CLIPVisionConfig
        hf = CLIP_NAMES[name]
        self.vit = (CLIPVisionModel.from_pretrained(hf) if pretrained
                    else CLIPVisionModel(CLIPVisionConfig.from_pretrained(hf)))
        self.out_dim = self.vit.config.hidden_size
        self.image_size = self.vit.config.image_size
    def forward(self, x):
        return self.vit(pixel_values=x).pooler_output


def backbone_info(backbone):
    """(input size, mean, std) the backbone expects."""
    if backbone == "resnet50":
        return 224, IMAGENET_MEAN, IMAGENET_STD
    return (336 if backbone == "streetclip" else 224), CLIP_MEAN, CLIP_STD


def build_model(k, head="mlp", pretrained=True, backbone="resnet50", hidden=512):
    """Pre-trained backbone + new classification head (softmax is inside the loss)."""
    if backbone == "resnet50":
        w = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        net = models.resnet50(weights=w)
        n = net.fc.in_features
        net.fc = nn.Identity()
    else:
        net = ClipBackbone(backbone, pretrained); n = net.out_dim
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
    if isinstance(bb, ClipBackbone):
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
