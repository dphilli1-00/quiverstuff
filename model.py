from typing import List
import torch
from torch import nn


class MLPClassifier(nn.Module):
    def __init__(
            self,
            inFeatures: int,
            hiddenFeatures: List[int],
            nClasses: int
    ):
        super().__init__()

        self.layers = nn.ModuleList([
            nn.Linear(inFeatures, hiddenFeatures[0]),
            nn.SiLU(),
            *[nn.Sequential(
                nn.Linear(hiddenFeatures[i], hiddenFeatures[i + 1]),
                nn.SiLU()) for i in range(len(hiddenFeatures) - 1)],
            nn.Linear(hiddenFeatures[-1], nClasses),
            nn.Softmax(dim=1)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class ConvNextModel(nn.Module):
    def __init__(
        self,
        inChannels: int,
        stemChannels: int,
        stemKernelSize: int,
        widths: List[int],
        depths: List[int],
        headOutChannels: int,
        headOutFeatures: int,
        concatenatedSFT: int,
        projectionDim: int,
        expansion: int,
        **kwargs
    ):
        super().__init__()
        self.stem = ConvNextStem(
            stemInChannels=inChannels,
            stemChannels=stemChannels,
            stemKernelSize=stemKernelSize,
            **kwargs)

        self.backbone = ConvNextBackbone(
            widths,
            depths,
            stemChannels,
            headOutChannels,
            headOutFeatures,
            expansion,
            **kwargs)

        self.head = ConvNextHeadClassifier(
            headOutChannels,
            headOutFeatures,
            concatenatedSFT,
            projectionDim,
            )

    def encoder(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.backbone(x)
        return x

    def forward(self, x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor:
        x_i = self.encoder(x_i)
        x_j = self.encoder(x_j)
        x_i = self.head(x_i)
        x_j = self.head(x_j)
        return x_i, x_j


class ConvNextStem(nn.Module):
    def __init__(
        self,
        stemInChannels: int,
        stemChannels: int,
        stemKernelSize: int,
        stemStride: int = 1,
        poolKernel: int = 3,
        poolStride: int = 2,
        **kwargs
    ):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(
                stemInChannels, stemChannels,
                kernel_size=stemKernelSize, padding=stemKernelSize // 2,
                stride=stemStride
            ),
            torch.nn.BatchNorm1d(stemChannels),
            nn.SiLU(),
            nn.MaxPool1d(kernel_size=poolKernel,
                         stride=poolStride,
                         padding=poolKernel // 2)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block(x)
        return x


class ConvNextBackbone(nn.Module):
    def __init__(
        self,
        widths: List[int],
        depths: List[int],
        stemChannels: int,
        headOutChannels: int,
        headOutFeatures: int,
        expansion: int,
        **kwargs
    ):
        super().__init__()

        in_out_widths = list(zip(widths[:-1], widths[1:]))
        self.stages = nn.ModuleList(
            [
                ConvNexStage(stemChannels,
                             widths[0],
                             depths[0],
                             expansion,
                             **kwargs),
                *[
                    ConvNexStage(in_features,
                                 out_features,
                                 depth,
                                 expansion,
                                 **kwargs)
                    for (in_features, out_features), depth in zip(
                        in_out_widths, depths[1:]
                    )
                ],
                nn.Conv1d(widths[-1], headOutChannels, 1),
                nn.AdaptiveAvgPool1d(output_size=headOutFeatures),
                nn.Flatten()
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for stage in self.stages:
            x = stage(x)
        return x


class ConvNextHeadClassifier(nn.Module):
    def __init__(
            self,
            headOutChannels: int,
            headOutFeatures: int,
            concatenatedSFT: int,
            projectionDim: int,
    ):
        super().__init__()
        self.linearLayer = nn.Linear(
            headOutChannels * headOutFeatures + concatenatedSFT,
            headOutChannels * headOutFeatures)
        self.projection = nn.Sequential(
            nn.SiLU(),
            nn.Linear(headOutChannels * headOutFeatures,
                      projectionDim)
        )

    def linear_layer(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linearLayer(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear_layer(x)
        x = self.projection(x)
        return x


class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None] * x + self.bias[:, None]
        return x


class BottleNeckBlock(nn.Module):
    def __init__(
        self,
        inChannels: int,
        kernelSize: int = 7,
        expansion: int = 4,
        layernormEps: float = 1e-6,
        **kwargs
    ):
        super().__init__()
        expanded_features = inChannels * expansion
        self.block = nn.Sequential(
            nn.Conv1d(
                inChannels, inChannels,
                kernel_size=kernelSize, padding=kernelSize // 2,
                bias=False,
                groups=inChannels
            ),
            LayerNorm(inChannels, eps=layernormEps),
            nn.Conv1d(inChannels, expanded_features, kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(expanded_features, inChannels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        x = self.block(x)
        x += res
        return x


class ConvNexStage(nn.Sequential):
    def __init__(
        self,
        stageInChannels: int,
        stageOutChannels: int,
        stageDepth: int,
        expansion: int,
        downsampleKernelSize: int = 3,
        downsampleStride: int = 3,
        **kwargs
    ):
        super().__init__(
            *[
                BottleNeckBlock(stageInChannels, expansion, **kwargs)
                for _ in range(stageDepth)
            ],
            nn.Sequential(
                LayerNorm(stageInChannels),
                nn.Conv1d(stageInChannels,
                          stageOutChannels,
                          kernel_size=downsampleKernelSize,
                          stride=downsampleStride)
            ),
        )
