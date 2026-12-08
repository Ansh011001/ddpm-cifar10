"""CIFAR-10 loading. Images are scaled to [-1, 1]."""
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10


def get_train_loader(root: str = "data", batch_size: int = 128, num_workers: int = 4) -> DataLoader:
    """Training set with random horizontal flips (as in Ho et al.)."""
    tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    ds = CIFAR10(root=root, train=True, download=True, transform=tf)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def load_cifar10_tensor(root: str = "data", train: bool = False, n: int = None) -> torch.Tensor:
    """Whole split as one float tensor [N, 3, 32, 32] in [-1, 1], no augmentation.

    Converts the raw uint8 array directly, which is much faster than going through the
    per-image transform pipeline and gives identical values (x / 127.5 - 1).
    """
    ds = CIFAR10(root=root, train=train, download=True)
    data = ds.data if n is None else ds.data[:n]
    return torch.from_numpy(data).permute(0, 3, 1, 2).float().div(127.5).sub(1.0)


class DeviceLoader:
    """Keeps the whole training set on the GPU (CIFAR-10 is only ~150 MB as uint8) and builds
    shuffled, randomly flipped batches there. Removes all per-step CPU work and host-to-GPU
    copies, which matters on Apple-silicon (MPS) and on fast CUDA GPUs alike.

    Yields (images in [-1, 1], labels), like a DataLoader with drop_last=True.
    """

    def __init__(self, images_uint8: torch.Tensor, labels: torch.Tensor, batch_size: int = 128,
                 flip: bool = True, seed: int = 0):
        self.data = images_uint8          # [N, 3, H, W] uint8, already on the target device
        self.labels = labels
        self.batch_size = batch_size
        self.flip = flip
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return len(self.data) // self.batch_size

    def __iter__(self):
        device = self.data.device
        perm = torch.randperm(len(self.data), generator=self.generator).to(device)
        for i in range(len(self)):
            idx = perm[i * self.batch_size:(i + 1) * self.batch_size]
            x = self.data[idx].float().div_(127.5).sub_(1.0)
            if self.flip:
                flip = torch.rand(len(idx), 1, 1, 1, device=device) < 0.5
                x = torch.where(flip, x.flip(-1), x)
            yield x, self.labels[idx]


def get_device_loader(root: str, batch_size: int, device, seed: int = 0) -> DeviceLoader:
    ds = CIFAR10(root=root, train=True, download=True)
    images = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous().to(device)
    labels = torch.tensor(ds.targets).to(device)
    return DeviceLoader(images, labels, batch_size, flip=True, seed=seed)
