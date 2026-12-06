import timm
import torch.nn as nn

FAMILY = {"resnet50": "convolutional", "efficientnetv2s": "convolutional", "densenet201": "convolutional",
          "vit_b16": "attention", "swin_t": "attention", "deit_b": "attention"}


def arch_cfg(cfg, arch):
    for fam, archs in cfg["architectures"].items():
        if arch in archs:
            return fam, archs[arch]
    raise KeyError(arch)


def build(cfg, arch, num_classes, pretrained=True):
    fam, a = arch_cfg(cfg, arch)
    model = timm.create_model(a["timm"], pretrained=pretrained, num_classes=num_classes)
    return model, fam, a["input"]


def param_groups(model, lr_backbone, lr_head):
    head = model.get_classifier()
    head_ids = {id(p) for p in head.parameters()}
    return [{"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": lr_backbone},
            {"params": list(head.parameters()), "lr": lr_head}]
