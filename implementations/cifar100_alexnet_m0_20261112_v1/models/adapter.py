"""Interface only. Original ext3200 AlexNet and blocks are copied byte-for-byte."""
import torch
from .alexnet import AlexNet

ARCHITECTURE='fedipr-ext3200-cifar-alexnet-passport456-v1'
FEATURE_DIM=4096
FLAGS={'0':{'flag':False},'2':{'flag':False},'4':{'flag':True},'5':{'flag':True},'6':{'flag':True}}

class ContinualAlexNet(AlexNet):
    feature_dim=FEATURE_DIM
    architecture=ARCHITECTURE

    def __init__(self,num_classes=10):
        # Flag selection matches historical construct_passport_kwargs exactly.
        # b/M signature tensors are not used by AlexNet.__init__/forward.
        super().__init__(3,num_classes,FLAGS)

    def extract_features(self,x):
        for block in self.features:x=block(x)
        return x.view(x.size(0),-1)

    @property
    def linear(self):
        # Non-registered alias: no duplicate linear.* parameters/state_dict keys.
        return self.classifier

def validate_state(state,num_classes=10):
    if not isinstance(state,dict) or not state or not all(isinstance(v,torch.Tensor) for v in state.values()):
        raise ValueError('Expected tensor state_dict; serialized models are not accepted')
    if any(k.startswith('module.') for k in state):
        if not all(k.startswith('module.') for k in state):raise ValueError('Mixed DataParallel prefixes')
        state={k.removeprefix('module.'):v for k,v in state.items()}
    model=ContinualAlexNet(num_classes)
    expected=model.state_dict()
    if set(state)!=set(expected):raise ValueError('AlexNet strict tensor names differ (ResNet/torchvision/unapproved architecture rejected)')
    for key,value in expected.items():
        if state[key].shape!=value.shape or state[key].dtype!=value.dtype:raise ValueError('AlexNet tensor shape/dtype mismatch: '+key)
        if not bool(torch.isfinite(state[key]).all()):raise ValueError('Nonfinite checkpoint: '+key)
    # Passport blocks expose the SAME convolution parameter through two keys.
    # strict=True alone would not reject conflicting values loaded in succession.
    for idx in (4,5,6):
        if not torch.equal(state[f'features.{idx}.weight'],state[f'features.{idx}.conv.weight']):
            raise ValueError('Conflicting shared convolution aliases')
    model.load_state_dict(state,strict=True)
    return model
