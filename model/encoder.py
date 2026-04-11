import torch.nn as nn
from torchvision import models

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        resnet = models.resnet50(pretrained=True)
        self.model = nn.Sequential(*list(resnet.children())[:-1])

        for param in self.model.parameters():
            param.requires_grad = False

    def forward(self, images):
        features = self.model(images)
        features = features.view(features.size(0), -1)
        return features