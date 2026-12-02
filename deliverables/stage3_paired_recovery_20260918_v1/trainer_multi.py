"""Training / evaluation loops for the multi-identity watermark baseline.

This is a thin extension of the original ``trainer.py`` logic. The ONLY change
to the training step is that we concatenate one watermark mini-batch from EACH
identity onto the clean CIFAR-10 batch, instead of a single watermark batch.
Everything else (loss, optimizer step, accuracy accounting) is identical to the
original code, so the single-watermark method is preserved.

Nothing here imports or mutates the original trainer.py; the single-identity
pipeline keeps working exactly as before.
"""
import numpy as np
import torch

from helpers.utils import progress_bar


def _prefetch_wm(wmloader, device):
    """Load an entire wm loader into a list of (input, target) GPU/CPU batches,
    exactly like the original trainer does for its single wm set."""
    wminputs, wmtargets = [], []
    for _, (wminput, wmtarget) in enumerate(wmloader):
        wminput, wmtarget = wminput.to(device), wmtarget.to(device)
        wminputs.append(wminput)
        wmtargets.append(wmtarget)
    return wminputs, wmtargets


def train_multi(epoch, net, criterion, optimizer, logfile, loader, device,
                wmloaders):
    """Train one epoch, mixing K identities' watermark batches into each clean
    batch. ``wmloaders`` is a list of K DataLoaders (one per identity).

    Mirrors trainer.train: same optimizer step, same accuracy accounting. When
    ``wmloaders`` has length 1 this reduces to the original single-wm behaviour.
    """
    print('\nEpoch: %d' % epoch)
    net.train()
    train_loss = 0
    correct = 0
    total = 0

    # Prefetch every identity's watermark batches, like the original code.
    all_wminputs, all_wmtargets, start_idx = [], [], []
    for wmloader in wmloaders:
        wminputs, wmtargets = _prefetch_wm(wmloader, device)
        all_wminputs.append(wminputs)
        all_wmtargets.append(wmtargets)
        # random starting offset per identity, as in the original
        start_idx.append(np.random.randint(len(wminputs)) if len(wminputs) else 0)

    for batch_idx, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.to(device), targets.to(device)

        # append one wm batch from each identity (same cat pattern as original)
        for k, wminputs in enumerate(all_wminputs):
            if len(wminputs) == 0:
                continue
            j = (start_idx[k] + batch_idx) % len(wminputs)
            inputs = torch.cat([inputs, wminputs[j]], dim=0)
            targets = torch.cat([targets, all_wmtargets[k][j]], dim=0)

        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += targets.size(0)
        correct += predicted.eq(targets.data).cpu().sum()

        progress_bar(batch_idx, len(loader), 'Loss: %.3f | Acc: %.3f%% (%d/%d)'
                     % (train_loss / (batch_idx + 1), 100. * correct / total, correct, total))

    with open(logfile, 'a') as f:
        f.write('Epoch: %d\n' % epoch)
        f.write('Loss: %.3f | Acc: %.3f%% (%d/%d)\n'
                % (train_loss / (batch_idx + 1), 100. * correct / total, correct, total))


def test_clean(net, criterion, logfile, loader, device):
    """Clean-accuracy evaluation. Identical to trainer.test."""
    net.eval()
    test_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(loader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = net(inputs)
            loss = criterion(outputs, targets)

            test_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += predicted.eq(targets.data).cpu().sum()

            progress_bar(batch_idx, len(loader), 'Loss: %.3f | Acc: %.3f%% (%d/%d)'
                         % (test_loss / (batch_idx + 1), 100. * correct / total, correct, total))

    acc = 100. * correct / total
    with open(logfile, 'a') as f:
        f.write('Clean test results:\n')
        f.write('Loss: %.3f | Acc: %.3f%% (%d/%d)\n'
                % (test_loss / (batch_idx + 1), acc, correct, total))
    return float(acc)


def collect_predictions(net, wmloader, device):
    """Run a single identity's trigger set through the model and return a 1D
    numpy array of predicted class indices (no grad)."""
    net.eval()
    preds = []
    with torch.no_grad():
        for inputs, _ in wmloader:
            inputs = inputs.to(device)
            outputs = net(inputs)
            _, predicted = torch.max(outputs.data, 1)
            preds.append(predicted.cpu().numpy())
    if len(preds) == 0:
        return np.array([], dtype=np.int64)
    return np.concatenate(preds)
