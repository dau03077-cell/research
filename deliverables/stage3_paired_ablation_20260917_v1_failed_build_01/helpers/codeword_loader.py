"""Ordered loader for codeword triggers.

Unlike the legacy watermark loader, this loader never shuffles: dataset order
is the codeword position order encoded by ``pos_XX`` filenames.  Labels are
still read from labels.txt and checked against the image count.
"""

from __future__ import annotations

import os

import numpy as np


def get_codeword_loader(root: str, batch_size: int = 16):
    try:
        import torch
        import torchvision.transforms as transforms
        from helpers.ImageFolderCustomClass import ImageFolderCustomClass
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("ordered codeword loader requires torch/torchvision: %s" % exc)

    transform = transforms.Compose([
        transforms.CenterCrop(32),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    dataset = ImageFolderCustomClass(root, transform)
    labels_path = os.path.join(root, "labels.txt")
    labels = np.atleast_1d(np.loadtxt(labels_path)).astype(int).tolist()
    if len(labels) != len(dataset.imgs):
        raise ValueError("labels/image count mismatch in %s" % root)
    dataset.imgs = [(path, int(labels[index])) for index, (path, _) in enumerate(dataset.imgs)]
    dataset.wm_targets = labels
    dataset.wm_labels_path = labels_path
    # ``shuffle=False`` is a protocol requirement: position order is evidence.
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )

