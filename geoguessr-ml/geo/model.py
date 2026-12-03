import torch.nn as nn
from torchvision import models

def build_model(k, head="mlp", pretrained=True):
    """Pre-trained ResNet-50 backbone + new classification head (softmax is inside the loss)."""
    w = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    net = models.resnet50(weights=w)
    n = net.fc.in_features
    net.fc = nn.Identity()
    if head == "linear":   # == softmax (multi-class logistic) regression on frozen features
        fc = nn.Linear(n, k)
    else:                  # fully connected layers: ReLU + dropout
        fc = nn.Sequential(nn.Linear(n, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, k))
    return nn.ModuleDict({"backbone": net, "head": fc})

def forward(model, x): return model["head"](model["backbone"](x))

def freeze_backbone(model):
    for p in model["backbone"].parameters(): p.requires_grad = False

def unfreeze_top(model, from_layer="layer4"):
    """Fine-tuning: unfreeze the top block(s) of the ResNet. Returns the unfrozen parameters."""
    names = ["layer4"] if from_layer == "layer4" else ["layer3", "layer4"]
    params = []
    for n in names:
        for p in getattr(model["backbone"], n).parameters():
            p.requires_grad = True; params.append(p)
    return params
