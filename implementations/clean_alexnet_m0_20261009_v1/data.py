"""Only original CIFAR-10; no watermark asset imports or loaders."""
import hashlib
import pickle
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from torchvision.datasets import CIFAR10
from common import require,sha

MEAN=(.4914,.4822,.4465)
STD=(.2023,.1994,.2010)

def transform(augment):
    return transforms.Compose(([
        transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip()
    ] if augment else [])+[transforms.ToTensor(),transforms.Normalize(MEAN,STD)])

def cifar_directory(root):
    root=Path(root)
    candidates=[p for p in (root,root/'cifar-10-batches-py') if (p/'data_batch_1').is_file()]
    require(len(candidates)==1,'CIFAR directory missing or ambiguous: '+repr(candidates))
    directory=candidates[0]
    files=CIFAR10.train_list+CIFAR10.test_list+[(CIFAR10.meta['filename'],CIFAR10.meta['md5'])]
    for name,expected in files:
        p=directory/name
        require(p.is_file() and hashlib.md5(p.read_bytes()).hexdigest()==expected,'CIFAR integrity: '+str(p))
    return directory,{str(directory/name):sha(directory/name) for name,_ in files}

class CleanDataset(torch.utils.data.Dataset):
    def __init__(self,directory,train,augment=False):
        names=[n for n,_ in (CIFAR10.train_list if train else CIFAR10.test_list)]
        arrays=[];self.targets=[]
        for name in names:
            with (Path(directory)/name).open('rb') as f:item=pickle.load(f,encoding='latin1')
            arrays.append(item['data']);self.targets.extend(item['labels'])
        self.data=np.concatenate(arrays).reshape(-1,3,32,32)
        self.transform=transform(augment)
    def __len__(self):return len(self.targets)
    def __getitem__(self,i):
        return self.transform(Image.fromarray(self.data[i].transpose(1,2,0))),self.targets[i],i
