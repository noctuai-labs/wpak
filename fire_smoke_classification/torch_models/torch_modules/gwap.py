import torch


class Gwap(torch.nn.Module):
    def __init__(self, num_conv_channels):
        super(Gwap, self).__init__()
        self.fc1 = torch.nn.Conv2d(in_channels=num_conv_channels, out_channels=1, kernel_size=(1, 1))

    def forward(self, features):
        x = self.fc1(features)
        x = torch.sigmoid(x)
        _, _, _, channel_size = x.shape
        x = x.view((-1, 1, channel_size * channel_size))
        x = torch.nn.functional.softmax(x, -1)
        x = x.view((-1, 1, channel_size, channel_size))
        x = torch.mul(features, x)
        return x
