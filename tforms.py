import random
from typing import Dict

import numpy as np
from scipy import signal
from scipy.ndimage import convolve1d
import torchvision.transforms as transforms


def create_transforms(**kwargs):
    tform_dict = kwargs.get('tform_dict', {})
    tform_list = [Normalize(**kwargs)]

    for tform, prob in tform_dict.items():
        tform_class = globals().get(tform)
        if tform_class is not None:
            tform_list.append(transforms.RandomApply([tform_class(**kwargs)], p=prob))

    return transforms.Compose(tform_list)

class Normalize:
    def __init__(self, **kwargs):
        self.method = kwargs.get('normalization_method', None)

    def __call__(self, x):
        if self.method is None:
            return x
        elif self.method == 'z-score':
            return (x - x.mean()) / (x.std() + 1e-7)
        elif self.method == 'min-max':
            return (x - x.min()) / (x.max() - x.min() + 1e-7)
        else:
            raise NotImplementedError(f"""
            Noise method '{self.method}' not implemented.
            Use 'z-score' or 'min-max' instead.
            """)


class Identity:
    def __init__(self, **kwargs):
        return

    def __call__(self, x):
        return x


class GaussianNoise:
    def __init__(self, **kwargs):
        self.coefficient = kwargs.get('coefficient', 1.0)

    def __call__(self, x):
        std = x.std() * self.coefficient
        return x + np.random.normal(0, std, x.shape)


class SmartNoise:
    def __init__(self, **kwargs):
        self.noise = kwargs.get('noise', None)
        if self.noise is not None:
            self.n_samples = self.noise.shape[0]
    
    def __call__(self, x):
        if self.noise is None:
            return x
        i = np.random.choice(self.n_samples)
        return x + self.noise[i]


class AmplitudeJitter:
    def __init__(self, **kwargs):
        self.low = kwargs.get('low', 0.9)
        self.high = kwargs.get('high', 1.1)

    def __call__(self, x):
        jitter = np.random.uniform(self.low, self.high)
        return x * jitter


class TemporalJitter:
    def __init__(self, **kwargs):
        self.upsample_rate = kwargs.get('upsample_rate', 8)

    def __call__(self, x):
        l = x.shape[0]
        x = np.pad(x, pad_width=((1, 1)), mode='edge')
        x = signal.resample(x, num=x.shape[0] * self.upsample_rate, axis=0)
        shift = np.random.choice(2 * self.upsample_rate)
        return x[shift::self.upsample_rate][:l]


class CutOut:
    def __init__(self, **kwargs):
        self.max_n_cutouts = kwargs.get('max_n_cutouts', 5)
        self.stimulus_range = kwargs.get(
            'stimulus_range',
            [[3058, 3280], [3354, 3580], [3650, 3875], [3946, 4170],
             [4242, 4465], [4538, 4760], [4834, 5920], [6215, 7300],
             [7596, 10250],[10457, 10675],[10721, 11000],[11066, 11400]]
        )
        
        self.indices = [i for i, _ in enumerate(self.stimulus_range)]

    def __call__(self, x):
        random.shuffle(self.indices)
        x[self.stimulus_range[self.indices[0]][0]:
          self.stimulus_range[self.indices[0]][1]] = 0.0
        cutouts_so_far = 1
        while np.random.choice([1, 0]) and cutouts_so_far <= self.max_n_cutouts:
            x[self.stimulus_range[self.indices[cutouts_so_far]][0]:
              self.stimulus_range[self.indices[cutouts_so_far]][1]] = 0.0
            cutouts_so_far +=1
        return x


class MovingAverageSmoother:
    def __init__(self, **kwargs):
        self.r_max = kwargs.get('r_max', 5)

    def __call__(self, x):
        r = np.random.choice(self.r_max)
        weights = np.ones((2 * r + 1, )) / (2 * r + 1)
        x = convolve1d(x, weights=weights, axis=0, mode='nearest')
        return x
