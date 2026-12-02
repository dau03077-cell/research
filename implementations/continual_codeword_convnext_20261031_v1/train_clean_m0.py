"""Train the ConvNeXt-T clean M0 that the continual-codeword pipeline starts from.

The M0 is a plain CIFAR-10 classifier: no watermark, no proxies, no triggers. Its only
job is to define the starting weights, and its test accuracy defines the fidelity
baseline that every later stage is compared against.

Two recipes are available because the two architectures do not share an optimizer:

  sgd       : SGD lr=0.01, 120 epochs, no schedule. Mirrors the historical ResNet M0
              recipe so an apples-to-apples architectural comparison is possible.
  adamw     : AdamW lr=1e-3, wd=0.05, 5-epoch warmup + cosine, 200 epochs, label
              smoothing 0.1. The standard ConvNeXt CIFAR recipe, used when the goal is
              to show the method works on a modern architecture at its natural accuracy.

The recipe is fixed per run and recorded; it is never selected by test accuracy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from method.common import require, seed_all, environment, write, sha
from method.core import build_model, MEAN, STD
from method.data import cifar_directory, CleanDataset

RECIPES = {
    'sgd': dict(optimizer='sgd', lr=0.01, momentum=0.9, weight_decay=5e-4,
                epochs=120, batch=100, scheduler=None, warmup_epochs=0,
                label_smoothing=0.0),
    'adamw': dict(optimizer='adamw', lr=1e-3, momentum=None, weight_decay=0.05,
                  epochs=200, batch=128, scheduler='warmup_cosine', warmup_epochs=5,
                  label_smoothing=0.1),
}


def lr_at(step, total, warmup, base, schedule):
    if schedule is None:
        return base
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.inference_mode()
def evaluate(model, dataset, device, batch=200):
    model.eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=0)
    correct = total = 0
    losses = 0.0
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        losses += float(F.cross_entropy(logits, y, reduction='sum'))
        correct += int((logits.argmax(1) == y).sum())
        total += len(y)
    model.train()
    return dict(correct=correct, total=total, accuracy=correct / total, mean_loss=losses / total)


def train(project, out, architecture, recipe_name, seed, device, epochs_override=None):
    require(architecture == 'convnext_t_cifar', 'This entry trains the ConvNeXt M0 only')
    require(recipe_name in RECIPES, 'Unknown recipe: %r' % recipe_name)
    cfg = dict(RECIPES[recipe_name])
    if epochs_override:
        cfg['epochs'] = int(epochs_override)
    out = Path(out).resolve()
    require(not out.exists(), 'Output exists; refusing overwrite')

    seed_all(seed)
    directory, inputs = cifar_directory(Path(project) / 'data/cifar-10-python/cifar-10-python')
    train_set = CleanDataset(directory, True, augment=True)
    test_set = CleanDataset(directory, False, augment=False)

    model = build_model(architecture).to(device)
    if cfg['optimizer'] == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg['lr'],
                                    momentum=cfg['momentum'], weight_decay=cfg['weight_decay'])
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'],
                                      weight_decay=cfg['weight_decay'])

    per_epoch = len(train_set) // cfg['batch']
    total_steps = cfg['epochs'] * per_epoch
    warmup = cfg['warmup_epochs'] * per_epoch

    out.mkdir(parents=True)
    write(out / 'config.json', dict(architecture=architecture, recipe=recipe_name, seed=seed,
                                    augmentation='RandomCrop(32,padding=4)+HorizontalFlip',
                                    normalization=dict(mean=list(MEAN), std=list(STD)),
                                    train_count=len(train_set), test_count=len(test_set),
                                    cifar_directory=str(directory), **cfg))
    history, step, started = [], 0, time.perf_counter()
    best = -1.0

    for epoch in range(cfg['epochs']):
        generator = torch.Generator().manual_seed(seed + epoch)
        order = torch.randperm(len(train_set), generator=generator).tolist()
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(train_set, order),
                                             batch_size=cfg['batch'], shuffle=False, num_workers=0)
        model.train()
        ep_loss = ep_correct = ep_count = 0
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            lr = lr_at(step, total_steps, warmup, cfg['lr'], cfg['scheduler'])
            for group in optimizer.param_groups:
                group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y, label_smoothing=cfg['label_smoothing'])
            require(bool(torch.isfinite(loss)), 'Nonfinite loss; stop before the update')
            loss.backward()
            require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()),
                    'Nonfinite gradient; stop before the update')
            optimizer.step()
            ep_loss += float(loss) * len(y)
            ep_correct += int((logits.argmax(1) == y).sum())
            ep_count += len(y)
            step += 1

        result = evaluate(model, test_set, device)
        record = dict(epoch=epoch + 1, lr=optimizer.param_groups[0]['lr'],
                      train_loss=ep_loss / ep_count, train_accuracy=ep_correct / ep_count,
                      test_accuracy=result['accuracy'], test_correct=result['correct'],
                      optimizer_steps=step, elapsed=time.perf_counter() - started)
        history.append(record)
        print('epoch=%d/%d train_acc=%.4f test_acc=%.4f lr=%.2e' %
              (record['epoch'], cfg['epochs'], record['train_accuracy'],
               record['test_accuracy'], record['lr']), flush=True)
        with (out / 'epochs.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(record) + '\n')
        # Final-epoch checkpoint only: selection by test accuracy would leak the test set.
        if epoch + 1 == cfg['epochs']:
            payload = dict(architecture=architecture, recipe=recipe_name, seed=seed,
                           epoch=epoch + 1, clean_training=True,
                           watermark_training_presentations=0,
                           test_accuracy=result['accuracy'],
                           state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()})
            torch.save(payload, out / 'final_m0.pt')
        best = max(best, result['accuracy'])

    final = evaluate(model, test_set, device)
    summary = dict(architecture=architecture, recipe=recipe_name, seed=seed,
                   epochs=cfg['epochs'], optimizer_steps=step,
                   clean_presentations=step * cfg['batch'],
                   final_test_correct=final['correct'], final_test_total=final['total'],
                   final_test_accuracy=final['accuracy'],
                   best_observed_test_accuracy=best,
                   checkpoint='final_m0.pt',
                   checkpoint_sha256=sha(out / 'final_m0.pt'),
                   environment=environment(device),
                   note='final epoch checkpoint only; test accuracy never selected the model')
    write(out / 'summary.json', summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='/root/autodl-tmp/WatermarkNN')
    parser.add_argument('--out', required=True)
    parser.add_argument('--architecture', default='convnext_t_cifar')
    parser.add_argument('--recipe', choices=tuple(RECIPES), default='adamw')
    parser.add_argument('--seed', type=int, default=314159)
    parser.add_argument('--device', default='cuda', choices=('cuda', 'cpu'))
    parser.add_argument('--epochs', type=int, help='override for a smoke run only; record it')
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable; a CPU M0 is not accepted as a formal baseline')
    train(args.project, args.out, args.architecture, args.recipe, args.seed, args.device, args.epochs)


if __name__ == '__main__':
    main()
