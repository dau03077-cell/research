"""Create the CIFAR-100 ConvNeXt-T K=3 bundle from the CIFAR-10 ConvNeXt bundle.

Each replacement must match exactly once; CRLF line endings are preserved.
"""
import shutil
import sys
from pathlib import Path

IMPL = Path(sys.argv[1])
SRC = IMPL / 'continual_codeword_convnext_k3_20261110_v1'
DST = IMPL / 'continual_codeword_cifar100_convnext_k3_20261114_v1'
if DST.exists():
    raise SystemExit('exists: %s' % DST)
skip = {'__pycache__', 'SOURCE_MANIFEST.json', 'SHA256SUMS', 'FILE_LIST.txt',
        'LOCAL_RUNTIME_TESTS.json', 'TEST_RESULTS.txt', 'AUTODL_COMMANDS.md', 'AUTODL_COMMANDS_LRSCHED.md'}
shutil.copytree(SRC, DST, ignore=lambda d, names: [n for n in names if n in skip])


def patch(rel, pairs):
    p = DST / rel
    text = p.read_bytes().decode()
    crlf = '\r\n' in text
    text = text.replace('\r\n', '\n')
    for old, new in pairs:
        n = text.count(old)
        if n != 1:
            raise SystemExit('%s: expected 1 match, got %d for %r' % (rel, n, old))
        text = text.replace(old, new)
    if crlf:
        text = text.replace('\n', '\r\n')
    p.write_bytes(text.encode())


patch('method/common.py', [(
    "# ConvNeXt-T clean M0 (m0_runs/convnext_t_m0_v1/final_m0.pt, test 9207/10000).\n"
    "M0_SHA = '26755a6900addcf90ceb06c29e780f8fe71736461352eeabde1ba3b760b731a9'\n"
    "M0_RELATIVE = 'm0_runs/convnext_t_m0_v1/final_m0.pt'\n",
    "# CIFAR-100 clean ConvNeXt-T M0 (m0_runs/cifar100_convnext_t_m0_v1/final_m0.pt, test 6880/10000).\n"
    "M0_SHA = 'd7d926654255c710096c6f68cf169d085f00091d34153e936e5a9f17bb445e78'\n"
    "M0_RELATIVE = 'm0_runs/cifar100_convnext_t_m0_v1/final_m0.pt'\n"
    "CIFAR_RELATIVE = 'data/cifar-100-python'\n"
    "NUM_CLASSES = 100\n"
    "# Codeword symbol s (0..9) is the CIFAR-100 fine class with index s. The 10 clean class\n"
    "# references in the proxy bank are the references of exactly these symbol classes.\n"
    "SYMBOLS = 10\n")])

patch('method/core.py', [
    ("from .common import require, state_sha, tensor_sha\n",
     "from .common import require, state_sha, tensor_sha, NUM_CLASSES\n"),
    ("    model = ConvNeXtT(num_classes=10)\n", "    model = ConvNeXtT(num_classes=NUM_CLASSES)\n")])

patch('method/data.py', [
    ("from torchvision.datasets import CIFAR10\n", "from torchvision.datasets import CIFAR100\n"),
    ("[p for p in (root, root / 'cifar-10-batches-py') if (p / 'data_batch_1').is_file()]",
     "[p for p in (root, root / 'cifar-100-python') if (p / 'train').is_file()]"),
    ("files = CIFAR10.train_list + CIFAR10.test_list + [(CIFAR10.meta['filename'], CIFAR10.meta['md5'])]",
     "files = CIFAR100.train_list + CIFAR100.test_list + [(CIFAR100.meta['filename'], CIFAR100.meta['md5'])]"),
    ("(CIFAR10.train_list if train else CIFAR10.test_list)", "(CIFAR100.train_list if train else CIFAR100.test_list)"),
    ("targets.extend(item['labels'])", "targets.extend(item['fine_labels'])")])

patch('method/pipeline.py', [(
    "votes={str(s):g.count(s) for s in range(10)}, winner=",
    "votes=dict({str(s):g.count(s) for s in range(10)}, other=sum(v >= 10 for v in g)), winner=")])

patch('method/protocol.py', [
    ("from .common import VERSION, canonical, digest, require\n",
     "from .common import VERSION, canonical, digest, require, NUM_CLASSES\n"),
    ("0 <= v < 10 for g in groups", "0 <= v < NUM_CLASSES for g in groups")])

patch('run_continual.py', [
    ("from method.common import (M0_SHA, M0_RELATIVE, FEATURE_DIM, SOURCE,",
     "from method.common import (M0_SHA, M0_RELATIVE, CIFAR_RELATIVE, NUM_CLASSES, FEATURE_DIM, SOURCE,"),
    ("cifar_directory(project / 'data/cifar-10-python/cifar-10-python')", "cifar_directory(project / CIFAR_RELATIVE)"),
    ("model.linear.out_features == 10, 'Expected ConvNeXt-T classifier')",
     "model.linear.out_features == NUM_CLASSES, 'Expected 100-class ConvNeXt-T classifier')")])

patch('tests/test_runtime.py', [
    ("        model = ConvNeXtT().eval()\n", "        model = ConvNeXtT(num_classes=100).eval()\n"),
    ("        with self.assertRaises(ValueError):decide([[.1]]*16,registry,['id_0'])\n",
     "        with self.assertRaises(ValueError):decide([[.1]]*16,registry,['id_0'])\n"
     "        # CIFAR-100: a top-1 class outside the 10 symbol classes is a legal observation that can\n"
     "        # never match a codeword symbol; classes outside 0..99 are rejected as malformed input.\n"
     "        self.assertEqual(decide([[0,0,57]]*16,registry,['id_0'])['accepted_identity'],'id_0')\n"
     "        self.assertIsNone(decide([[57,57,0]]*16,registry,['id_0'])['accepted_identity'])\n"
     "        with self.assertRaises(ValueError):decide([[100]]*16,registry,['id_0'])\n")])

for name in ('technical', 'k3', 'k5', 'k10'):
    patch('configs/%s.json' % name, [(
        '"experiment": "continual_codeword_convnext_',
        '"experiment": "continual_codeword_cifar100_convnext_')])
print('ok', DST)
