"""Models: MLP (Split/Permuted-MNIST) and ConvNet (Split-CIFAR-10)."""
import copy
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# MLP — shared backbone + per-task heads
# Input: (B, 1, 28, 28)  →  backbone: 784→400→400  →  head: 400→num_classes
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    """784 -> 400 -> 400 -> (per-task heads)."""

    def __init__(self, num_tasks: int = 5, num_classes: int = 2):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 400),
            nn.ReLU(),
            nn.Linear(400, 400),
            nn.ReLU(),
        )
        self.heads = nn.ModuleList([nn.Linear(400, num_classes) for _ in range(num_tasks)])

    def forward(self, x: torch.Tensor, task_id: int) -> torch.Tensor:
        return self.heads[task_id](self.backbone(x))

    def get_backbone_params(self):
        return list(self.backbone.parameters())

    def get_head_params(self, task_id: int):
        return list(self.heads[task_id].parameters())

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = True

    def clone(self) -> "MLP":
        return copy.deepcopy(self)


# ---------------------------------------------------------------------------
# ConvNet — shared conv backbone + per-task heads
# Input: (B, 3, 32, 32)  →  backbone: conv layers  →  head: 512→num_classes
# ---------------------------------------------------------------------------

class ConvNet(nn.Module):
    """Small ConvNet for Split-CIFAR-10.

    Backbone: 3×conv blocks (Conv→BN→ReLU→MaxPool), yielding a 512-d feature.
    Heads: one linear layer per task.
    """

    def __init__(self, num_tasks: int = 5, num_classes: int = 2):
        super().__init__()
        self.backbone = nn.Sequential(
            # Block 1: 3×32×32 → 64×16×16
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 2: 64×16×16 → 128×8×8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 3: 128×8×8 → 256×4×4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Flatten: 256×4×4 = 4096 → 512
            nn.Flatten(),
            nn.Linear(4096, 512),
            nn.ReLU(inplace=True),
        )
        self.heads = nn.ModuleList([nn.Linear(512, num_classes) for _ in range(num_tasks)])

    def forward(self, x: torch.Tensor, task_id: int) -> torch.Tensor:
        return self.heads[task_id](self.backbone(x))

    def get_backbone_params(self):
        return list(self.backbone.parameters())

    def get_head_params(self, task_id: int):
        return list(self.heads[task_id].parameters())

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = True

    def clone(self) -> "ConvNet":
        return copy.deepcopy(self)


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------

def make_model(num_tasks: int = 5, num_classes: int = 2, seed: int = 42) -> MLP:
    torch.manual_seed(seed)
    return MLP(num_tasks=num_tasks, num_classes=num_classes)


def make_conv_model(num_tasks: int = 5, num_classes: int = 2, seed: int = 42) -> ConvNet:
    torch.manual_seed(seed)
    return ConvNet(num_tasks=num_tasks, num_classes=num_classes)
