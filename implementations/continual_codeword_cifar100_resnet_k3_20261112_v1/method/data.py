import pickle
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.datasets import CIFAR100
from .common import require, sha, tensor_sha
from .core import MEAN, STD, normalize_pixels
from .protocol import decode


def cifar_directory(root):
    root = Path(root)
    candidates = [p for p in (root, root / 'cifar-100-python') if (p / 'train').is_file()]
    require(len(candidates) == 1, 'CIFAR directory missing or ambiguous: ' + repr(candidates))
    directory = candidates[0]
    import hashlib
    files = CIFAR100.train_list + CIFAR100.test_list + [(CIFAR100.meta['filename'], CIFAR100.meta['md5'])]
    for name, expected in files:
        p = directory / name
        require(p.is_file() and hashlib.md5(p.read_bytes()).hexdigest() == expected, 'CIFAR integrity: ' + str(p))
    return directory, {str(directory / name): sha(directory / name) for name, _ in files}


def read_cifar(directory, train):
    names = [n for n, _ in (CIFAR100.train_list if train else CIFAR100.test_list)]
    arrays, targets = [], []
    for name in names:
        with (Path(directory) / name).open('rb') as f:
            item = pickle.load(f, encoding='latin1')
        arrays.append(item['data'])
        targets.extend(item['fine_labels'])
    return np.concatenate(arrays).reshape(-1, 3, 32, 32), targets


class CleanDataset(torch.utils.data.Dataset):
    def __init__(self, directory, train, augment=False):
        self.data, self.targets = read_cifar(directory, train)
        self.transform = transforms.Compose(([
            transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()
        ] if augment else []) + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        return self.transform(Image.fromarray(self.data[i].transpose(1, 2, 0))), self.targets[i], i


def load_embed(rows, root, device='cpu'):
    # Reject query access before opening a single file.
    require(all(r['split'] == 'embed_train' and r['kind'] == 'legal' for r in rows), 'Optimizer may load only embed_train')
    return torch.stack([load_input(row, root) for row in rows]).to(device)


def load_input(row, root):
    p = (Path(root) / row['relative_path']).resolve()
    require(p.is_relative_to(Path(root).resolve()), 'Unsafe sample path')
    require(sha(p) == row['file_sha256'], 'PNG changed: ' + row['file_id'])
    pixels = decode(p.read_bytes())
    require(tensor_sha(pixels) == row['pixel_sha256'], 'Pixel hash mismatch')
    return normalize_pixels(pixels[None].float() / 255)[0]
