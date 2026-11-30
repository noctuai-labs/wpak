import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from torch.autograd import Variable

from st_gcn.st_gcn import st_gcn
from st_gcn.graph import Graph

class HARSTGCNModel(nn.Module):
    r"""Spatial temporal graph convolutional networks.

    Args:
        in_channels (int): Number of channels in the input train_data_batch
        num_class (int): Number of classes for the classification task
        graph_args (dict): The arguments for building the graph
        edge_importance_weighting (bool): If ``True``, adds a learnable
            importance weighting to the edges of the graph
        **kwargs (optional): Other parameters for graph convolution units

    Shape:
        - Input: :math:`(N, in_channels, T_{in}, V_{in}, M_{in})`
        - Output: :math:`(N, num_class)` where
            :math:`N` is a batch size,
            :math:`T_{in}` is a length of input sequence,
            :math:`V_{in}` is the number of graph nodes,
            :math:`M_{in}` is the number of instance in a frame.
    """

    def __init__(self, in_channels, num_class, graph_args,
                 edge_importance_weighting, **kwargs):
        super().__init__()

        # load graph
        self.graph = Graph(**graph_args)
        A = torch.tensor(self.graph.A, dtype=torch.float32, requires_grad=False)
        self.register_buffer('A', A)

        # build networks
        spatial_kernel_size = A.size(0)
        temporal_kernel_size = 9
        kernel_size = (temporal_kernel_size, spatial_kernel_size)
        print(kernel_size)
        self.data_bn = nn.BatchNorm1d(in_channels * A.size(1))
        kwargs0 = {k: v for k, v in kwargs.items() if k != 'dropout'}
        self.st_gcn_networks = nn.ModuleList((
            st_gcn(in_channels, 64, kernel_size, 1, residual=False, **kwargs0),
            st_gcn(64, 64, kernel_size, 1, **kwargs),
            st_gcn(64, 64, kernel_size, 1, **kwargs),
            st_gcn(64, 64, kernel_size, 1, **kwargs),
            st_gcn(64, 128, kernel_size, 2, **kwargs),
            st_gcn(128, 128, kernel_size, 1, **kwargs),
            st_gcn(128, 128, kernel_size, 1, **kwargs),
            st_gcn(128, 256, kernel_size, 2, **kwargs),
            st_gcn(256, 256, kernel_size, 1, **kwargs),
            st_gcn(256, 256, kernel_size, 1, **kwargs),
        ))

        # initialize parameters for edge importance weighting
        if edge_importance_weighting:
            self.edge_importance = nn.ParameterList([
                nn.Parameter(torch.ones(self.A.size()))
                for i in self.st_gcn_networks
            ])
        else:
            self.edge_importance = [1] * len(self.st_gcn_networks)

        # fcn for prediction
        self.fcn1 = nn.Conv2d(256, 1, kernel_size=1)
        self.fcn2 = nn.Conv2d(256, 1, kernel_size=1)
        self.fcn3 = nn.Conv2d(256, 1, kernel_size=1)
        self.fcn4 = nn.Conv2d(256, 1, kernel_size=1)

        self.st_gcn_gwap1 = STGCN_GWAP(num_conv_channels=256, time_size=24, joints_size=1)
        self.st_gcn_gwap2 = STGCN_GWAP(num_conv_channels=256, time_size=24, joints_size=1)
        self.st_gcn_gwap3 = STGCN_GWAP(num_conv_channels=256, time_size=24, joints_size=1)
        self.st_gcn_gwap4 = STGCN_GWAP(num_conv_channels=256, time_size=24, joints_size=1)

    def forward(self, x):

        # train_data_batch normalization
        N, C, T, V, M = x.size()
        x = x.permute(0, 4, 3, 1, 2).contiguous()
        x = x.view(N * M, V * C, T)
        x = self.data_bn(x)
        x = x.view(N, M, V, C, T)
        x = x.permute(0, 1, 3, 4, 2).contiguous()
        x = x.view(N * M, C, T, V)

        # forward
        for gcn, importance in zip(self.st_gcn_networks, self.edge_importance):
            x, _ = gcn(x, self.A * importance)

        x = torch.mean(x, 3, True)  #to do gwap only over time dimension (mean is over joints)
        x1 = self.st_gcn_gwap1(x)
        x2 = self.st_gcn_gwap2(x)
        x3 = self.st_gcn_gwap3(x)
        x4 = self.st_gcn_gwap4(x)

        x1 = F.avg_pool2d(x1, x1.size()[2:])
        x1 = x1.view(N, M, -1, 1, 1).mean(dim=1)
        x2 = F.avg_pool2d(x2, x2.size()[2:])
        x2 = x2.view(N, M, -1, 1, 1).mean(dim=1)
        x3 = F.avg_pool2d(x3, x3.size()[2:])
        x3 = x3.view(N, M, -1, 1, 1).mean(dim=1)
        x4 = F.avg_pool2d(x4, x4.size()[2:])
        x4 = x4.view(N, M, -1, 1, 1).mean(dim=1)

        # prediction
        x1 = self.fcn1(x1)
        x2 = self.fcn2(x2)
        x3 = self.fcn3(x3)
        x4 = self.fcn4(x4)
        x = torch.cat((x1, x2, x3, x4), 1)
        x = x.view(x.size(0), -1)

        return x

    def extract_feature(self, x):

        N, C, T, V, M = x.size()
        x = x.permute(0, 4, 3, 1, 2).contiguous()
        x = x.view(N * M, V * C, T)
        x = self.data_bn(x)
        x = x.view(N, M, V, C, T)
        x = x.permute(0, 1, 3, 4, 2).contiguous()
        x = x.view(N * M, C, T, V)
        # print('shape before gcn: ', np.shape(x))

        # forwad
        for gcn, importance in zip(self.st_gcn_networks, self.edge_importance):
            x, _ = gcn(x, self.A * importance)
            print('shape after gcn: ', np.shape(x))
        x = self.st_gcn_gwap(x)

        _, c, t, v = x.size()
        feature = x.view(N, M, c, t, v).permute(0, 2, 3, 4, 1)

        x = F.avg_pool2d(x, x.size()[2:])
        output = x.view(N, M, -1, 1, 1).permute(0, 2, 3, 4, 1)

        return output, feature


class STGCN_GWAP(nn.Module):
    def __init__(self, num_conv_channels=256, time_size=24, joints_size=18):
        super(STGCN_GWAP, self).__init__()
        self.fc1 = nn.Linear(num_conv_channels, 1)
        self.time_size = time_size
        self.joints_size = joints_size

    def forward(self, features):
        x = features.permute(0, 2, 3, 1)
        x = self.fc1(x)
        x = torch.sigmoid(x)
        x = x.view((-1, self.time_size * self.joints_size, 1))
        x = F.softmax(x, 1)
        x = x.view((-1, self.time_size, self.joints_size, 1))
        x = x.permute(0, 3, 1, 2)
        x = torch.mul(features, x)
        return x
