"""Data loaders: Split-MNIST, Permuted-MNIST, Split-CIFAR-10."""
import torch
import numpy as np
from torch.utils.data import DataLoader, Subset, Dataset
from torchvision import datasets, transforms

# ---------------------------------------------------------------------------
# Split-MNIST  (5 tasks, 2 classes each, 28x28 grayscale)
# ---------------------------------------------------------------------------

TASK_CLASSES = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]


def get_split_mnist(task_id: int, train: bool, batch_size: int = 256, data_root: str = "./data"):
    """Return a DataLoader for a given Split-MNIST task (0-indexed)."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    dataset = datasets.MNIST(root=data_root, train=train, download=True, transform=transform)

    class_a, class_b = TASK_CLASSES[task_id]
    indices = [i for i, (_, y) in enumerate(dataset) if y in (class_a, class_b)]
    subset = Subset(dataset, indices)

    class LabelRemapDataset(Dataset):
        def __init__(self, base):
            self.base = base
            self.label_map = {class_a: 0, class_b: 1}

        def __len__(self):
            return len(self.base)

        def __getitem__(self, idx):
            x, y = self.base[idx]
            return x, self.label_map[y]

    remapped = LabelRemapDataset(subset)
    return DataLoader(remapped, batch_size=batch_size, shuffle=train, num_workers=2, pin_memory=True)


# ---------------------------------------------------------------------------
# Permuted-MNIST  (N tasks, 10 classes each, fixed random pixel permutation)
# ---------------------------------------------------------------------------

class _PermutedMNIST(Dataset):
    def __init__(self, base_dataset, permutation: np.ndarray):
        self.base = base_dataset
        self.perm = torch.from_numpy(permutation).long()

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]          # x: (1, 28, 28)
        x_flat = x.view(-1)            # (784,)
        x_perm = x_flat[self.perm].view(1, 28, 28)
        return x_perm, y


def get_permuted_mnist(
    task_id: int,
    train: bool,
    batch_size: int = 256,
    data_root: str = "./data",
    seed: int = 0,
):
    """Return a DataLoader for a Permuted-MNIST task.

    task_id=0 uses the identity permutation (original MNIST).
    Each subsequent task_id uses a fixed random permutation seeded by
    (seed * 1000 + task_id) so permutations are reproducible.
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    base = datasets.MNIST(root=data_root, train=train, download=True, transform=transform)

    rng = np.random.RandomState(seed * 1000 + task_id)
    if task_id == 0:
        perm = np.arange(784)
    else:
        perm = rng.permutation(784)

    dataset = _PermutedMNIST(base, perm)
    return DataLoader(dataset, batch_size=batch_size, shuffle=train, num_workers=2, pin_memory=True)


# ---------------------------------------------------------------------------
# Split-CIFAR-10  (5 tasks, 2 classes each, 32x32 RGB)
# ---------------------------------------------------------------------------

CIFAR10_TASK_CLASSES = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]

# Per-channel mean/std for CIFAR-10
_CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
_CIFAR10_STD  = (0.2023, 0.1994, 0.2010)


def get_split_cifar10(task_id: int, train: bool, batch_size: int = 256, data_root: str = "./data"):
    """Return a DataLoader for a given Split-CIFAR-10 task (0-indexed)."""
    if train:
        transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(_CIFAR10_MEAN, _CIFAR10_STD),
        ])
    else:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(_CIFAR10_MEAN, _CIFAR10_STD),
        ])

    dataset = datasets.CIFAR10(root=data_root, train=train, download=True, transform=transform)

    class_a, class_b = CIFAR10_TASK_CLASSES[task_id]
    indices = [i for i, (_, y) in enumerate(dataset) if y in (class_a, class_b)]
    subset = Subset(dataset, indices)

    class LabelRemapDataset(Dataset):
        def __init__(self, base):
            self.base = base
            self.label_map = {class_a: 0, class_b: 1}

        def __len__(self):
            return len(self.base)

        def __getitem__(self, idx):
            x, y = self.base[idx]
            return x, self.label_map[y]

    remapped = LabelRemapDataset(subset)
    return DataLoader(remapped, batch_size=batch_size, shuffle=train, num_workers=2, pin_memory=True)
