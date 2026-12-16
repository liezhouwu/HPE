"""CSI pose model adapted from official_code/MMFi_HPE/backbones/CSI_benchmark."""
import torchvision
import torch.nn as nn
import torch
from torchvision.transforms import Resize

class posenet(nn.Module):
    def __init__(self):
        super(posenet, self).__init__()
        resnet_raw_model1 = torchvision.models.resnet34(weights=None)
        self.encoder_conv1 = nn.Conv2d(in_channels=1, out_channels=64, kernel_size=3, stride=1, padding=1, bias=False)
        #self.encoder_conv1.weight.data = torch.unsqueeze(torch.mean(resnet_raw_model1.conv1.weight.data, dim=1), dim=1)
        self.encoder_bn1 = resnet_raw_model1.bn1
        self.encoder_relu = resnet_raw_model1.relu
        self.encoder_maxpool = resnet_raw_model1.maxpool
        self.encoder_layer1 = resnet_raw_model1.layer1
        self.encoder_layer2 = resnet_raw_model1.layer2
        self.encoder_layer3 = resnet_raw_model1.layer3
        self.encoder_layer4 = resnet_raw_model1.layer4

        self.decode = nn.Sequential(
            nn.Conv2d(512, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.Tanh(),
            nn.Conv2d(32, 3, kernel_size=1, stride=1, padding=0, bias=False),

           # nn.Conv2d(64, 2, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False),

        )
        self.m = torch.nn.AvgPool2d((1, 4))
        self.bn1 = nn.BatchNorm2d(3)
        self.bn2 = nn.BatchNorm2d(512)
        self.rl = nn.ReLU(inplace=True)



    def forward(self, x):
        # The CSI regressor and X-Fi use the same encoder and input transform.
        x = resize_csi(x)
        for layer in (self.encoder_conv1, self.encoder_bn1, self.encoder_relu,
                      self.encoder_layer1, self.encoder_layer2,
                      self.encoder_layer3, self.encoder_layer4):
            x = layer(x)
        return self.m(self.decode(x)).squeeze(-1).transpose(1, 2)


def resize_csi(x):
    # torchvision 0.16's default for tensor input to Resize was no antialiasing.
    return Resize((136, 32), antialias=False)(x.unsqueeze(1).transpose(2, 3).flatten(3, 4))
