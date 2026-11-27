"""Exponential moving average of a model's weights."""

from contextlib import contextmanager

import torch


class EMA:
    """shadow <- decay * shadow + (1 - decay) * weights, for every floating-point entry
    of the state dict (parameters and buffers); other buffers are copied. decay = 0 keeps
    the shadow equal to the weights."""

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        sd = model.state_dict()
        fl = [k for k, v in sd.items() if v.dtype.is_floating_point]
        torch._foreach_lerp_([self.shadow[k] for k in fl], [sd[k] for k in fl], 1 - self.decay)
        for k, v in sd.items():
            if not v.dtype.is_floating_point:
                self.shadow[k].copy_(v)

    def state_dict(self):
        return {k: v.clone() for k, v in self.shadow.items()}

    @contextmanager
    def applied(self, model):
        """Inside the block the model holds the averaged weights; its own come back after.
        Copied in place, so a compiled wrapper of the model keeps working."""
        own = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)
        try:
            yield model
        finally:
            model.load_state_dict(own)
