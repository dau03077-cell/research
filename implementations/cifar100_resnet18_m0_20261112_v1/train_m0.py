"""Train the clean (watermark-free) PreAct ResNet18 M0 on CIFAR-100.

The model class is imported from the continual-codeword pipeline already on the server
(--pipeline), so M0 and the embedding stages use the identical model file. Preprocessing
also matches the pipeline exactly: RandomCrop(32, padding=4), horizontal flip, and the
pipeline's fixed mean/std constants.

The final-epoch checkpoint is the M0. Test accuracy is logged every epoch but never used
to select a checkpoint.

  python train_m0.py smoke --out <new dir>          # 1 epoch, 20 batches: wiring only
  python train_m0.py train --out <new dir>          # formal M0
"""
import argparse
import hashlib
import json
import math
import os
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision import transforms
from torchvision.datasets import CIFAR100

# Same constants as the pipeline's method/core.py (normalize_pixels uses them for every input).
MEAN = (.4914, .4822, .4465)
STD = (.2023, .1994, .2010)
RECIPE = dict(optimizer='SGD', lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=False, epochs=200,
              batch=128, warmup_epochs=5, schedule='linear warmup + cosine to 0',
              label_smoothing=0.0, seed=314159, num_classes=100, labels='fine_labels',
              augmentation='RandomCrop(32,padding=4) + RandomHorizontalFlip (same as pipeline)')
CIFAR_MD5 = dict(CIFAR100.train_list + CIFAR100.test_list)   # {'train': md5, 'test': md5}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def seed_all(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def cifar_dir(root):
    root = Path(root)
    found = [p for p in (root, root / 'cifar-100-python') if (p / 'train').is_file() and (p / 'test').is_file()]
    if len(found) != 1:
        raise SystemExit('CIFAR-100 directory (files: train, test) missing or ambiguous under %s' % root)
    for name, md5 in CIFAR_MD5.items():
        if hashlib.md5((found[0] / name).read_bytes()).hexdigest() != md5:
            raise SystemExit('CIFAR-100 file corrupted: %s' % name)
    return found[0]


class Cifar100(torch.utils.data.Dataset):
    def __init__(self, directory, train):
        with open(Path(directory) / ('train' if train else 'test'), 'rb') as f:
            d = pickle.load(f, encoding='latin1')
        self.data = np.asarray(d['data']).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        self.labels = list(d['fine_labels'])
        self.tf = transforms.Compose(([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
                                      if train else []) + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.tf(Image.fromarray(self.data[i])), self.labels[i]


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        correct += int((pred == y).sum()); total += len(y)
    model.train()
    return correct, total


def run(args):
    out = Path(args.out).resolve()
    if out.exists():
        raise SystemExit('Output exists; refusing overwrite: %s' % out)
    if not torch.cuda.is_available():
        raise SystemExit('CUDA required')
    pipeline = Path(args.pipeline).resolve()
    model_file = pipeline / 'models' / 'resnet.py'
    if not model_file.is_file():
        raise SystemExit('Pipeline model file not found: %s' % model_file)
    sys.path.insert(0, str(pipeline))
    from models import ResNet18

    smoke = args.command == 'smoke'
    cfg = dict(RECIPE, epochs=1 if smoke else RECIPE['epochs'], smoke=smoke)
    seed_all(cfg['seed'])
    directory = cifar_dir(args.cifar)
    train_set, test_set = Cifar100(directory, True), Cifar100(directory, False)
    if len(train_set) != 50000 or len(test_set) != 10000 or set(train_set.labels) != set(range(100)):
        raise SystemExit('Unexpected CIFAR-100 contents')
    g = torch.Generator().manual_seed(cfg['seed'])
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=cfg['batch'], shuffle=True, drop_last=True,
                                               num_workers=args.workers, generator=g, persistent_workers=args.workers > 0)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=500, shuffle=False, num_workers=args.workers)

    device = torch.device('cuda')
    model = ResNet18(num_classes=cfg['num_classes']).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=cfg['lr'], momentum=cfg['momentum'],
                          weight_decay=cfg['weight_decay'], nesterov=cfg['nesterov'])
    per_epoch = len(train_loader)
    total = cfg['epochs'] * per_epoch
    warm = min(cfg['warmup_epochs'] * per_epoch, total // 2)

    out.mkdir(parents=True)
    (out / 'config.json').write_text(json.dumps(dict(cfg, cifar_directory=str(directory), mean=MEAN, std=STD,
                                                     model_file=str(model_file), model_file_sha256=sha256(model_file),
                                                     params=sum(p.numel() for p in model.parameters()),
                                                     torch=torch.__version__, gpu=torch.cuda.get_device_name(0)),
                                                indent=2) + '\n')
    step, start = 0, time.time()
    for epoch in range(cfg['epochs']):
        loss_sum = correct = seen = 0
        for batch, (x, y) in enumerate(train_loader):
            if smoke and batch == 20:
                break
            lr = cfg['lr'] * (step + 1) / warm if step < warm else \
                cfg['lr'] * .5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for group in opt.param_groups:
                group['lr'] = lr
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y, label_smoothing=cfg['label_smoothing'])
            if not torch.isfinite(loss):
                raise SystemExit('Nonfinite loss at epoch %d batch %d; stopping before the update' % (epoch, batch))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            loss_sum += float(loss) * len(y); correct += int((logits.argmax(1) == y).sum()); seen += len(y)
        test_correct, test_total = evaluate(model, test_loader, device)
        record = dict(epoch=epoch + 1, lr=lr, train_loss=loss_sum / seen, train_acc=correct / seen,
                      test_correct=test_correct, test_total=test_total, minutes=(time.time() - start) / 60)
        with (out / 'epochs.jsonl').open('a') as f:
            f.write(json.dumps(record) + '\n')
        print('epoch=%d/%d loss=%.4f train=%.4f test=%d/%d lr=%.2e %.1fmin' % (
            epoch + 1, cfg['epochs'], record['train_loss'], record['train_acc'], test_correct, test_total,
            lr, record['minutes']), flush=True)

    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(dict(architecture='preact_resnet18', dataset='cifar100', num_classes=cfg['num_classes'],
                    state_dict=state, clean_training=True, watermark_training_presentations=0,
                    epoch=cfg['epochs'], recipe=cfg), out / 'final_m0.pt')
    reloaded = ResNet18(num_classes=cfg['num_classes']).to(device)
    reloaded.load_state_dict(torch.load(out / 'final_m0.pt', map_location='cpu', weights_only=False)['state_dict'], strict=True)
    final_correct, final_total = evaluate(reloaded, test_loader, device)
    summary = dict(test_correct=final_correct, test_total=final_total, test_accuracy=final_correct / final_total,
                   checkpoint=str(out / 'final_m0.pt'), checkpoint_sha256=sha256(out / 'final_m0.pt'),
                   optimizer_steps=step, smoke=smoke, selection='final epoch only')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('smoke', 'train'))
    p.add_argument('--out', required=True)
    p.add_argument('--cifar', default='/root/autodl-tmp/WatermarkNN/data/cifar-100-python')
    p.add_argument('--pipeline', default='/root/autodl-tmp/WatermarkNN/implementations/continual_codeword_resnet_lrsched_20261109_v2')
    p.add_argument('--workers', type=int, default=4)
    run(p.parse_args())
