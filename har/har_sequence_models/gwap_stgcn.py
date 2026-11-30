import torch
import torch.nn as nn
import torch.nn.functional as F

from har.har_sequence_models.graph import Graph
from har.har_sequence_models.st_gcn import st_gcn
import numpy as np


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
        # print(kernel_size)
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

        # fcns for prediction
        self.fcns = nn.ModuleList(
            [nn.Conv2d(256, 1, kernel_size=1) for i in range(num_class)])

        # class specific gwaps to localize crucial movements in skeleton sequences
        self.st_gcn_gwaps = nn.ModuleList(
            [STGCN_GWAP(num_conv_channels=256) for i in range(num_class)])

        # Average pooling (modify this if input changes):
        self.avg_pool_2d = torch.nn.AvgPool2d(
            kernel_size=(20, 1),
            stride=20
        )

    def forward(self, x):

        N, C, T, V, M = x.size()
        x = x.permute(0, 4, 3, 1, 2).contiguous()
        x = x.view(N * M, V * C, T)
        x = self.data_bn(x)
        x = x.view(N, M, V, C, T)
        x = x.permute(0, 1, 3, 4, 2).contiguous()
        x = x.view(N * M, C, T, V)

        for gcn, importance in zip(self.st_gcn_networks, self.edge_importance):
            x, _ = gcn(x, self.A * importance)

        # gwap only over time dimension (mean is over joints)
        x = torch.mean(x, 3, True)

        class_specific_features = list()
        for gwap in self.st_gcn_gwaps:
            class_specific_features.append(gwap(x))

        for i in range(len(class_specific_features)):
            class_specific_features[i] = self.avg_pool_2d(class_specific_features[i])
            class_specific_features[i] = class_specific_features[i].view(
                N, M, -1, 1, 1
            ).mean(dim=1)
            class_specific_features[i] = self.fcns[i](class_specific_features[i])

        x = torch.cat(class_specific_features, 1)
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

        for gcn, importance in zip(self.st_gcn_networks, self.edge_importance):
            x, _ = gcn(x, self.A * importance)

        _, c, t, v = x.size()
        feature = x.view(N, M, c, t, v).permute(0, 2, 3, 4, 1)

        # TODO: gwap only over time dimension (mean is over joints)
        x = torch.mean(x, 3, True)

        class_specific_features = list()
        for gwap in self.st_gcn_gwaps:
            class_specific_features.append(gwap(x))
        # print(len(class_specific_features))
        for i in range(len(class_specific_features)):
            class_specific_features[i] = self.avg_pool_2d(class_specific_features[i])
            class_specific_features[i] = class_specific_features[i].view(
                N * M, -1, 1, 1
            )
            class_specific_features[i] = self.fcns[i](class_specific_features[i])

        x = torch.cat(class_specific_features, 1)
        # print('np.shape(x): ', np.shape(x))
        x = x.view(N, M, -1, 1, 1)
        x = x.view(x.size(0), x.size(1), x.size(2))

        return x, feature


class STGCN_GWAP(nn.Module):
    def __init__(self, num_conv_channels=256):
        super(STGCN_GWAP, self).__init__()
        self.fc1 = nn.Linear(num_conv_channels, 1)

    def forward(self, features):
        time_dim = features.size()[2]
        x = features.permute(0, 2, 3, 1)
        x = self.fc1(x)
        x = torch.sigmoid(x)
        x = x.view((-1, time_dim, 1))
        x = F.softmax(x, 1)
        x = x.view((-1, time_dim, 1, 1))
        x = x.permute(0, 3, 1, 2)
        x = torch.mul(features, x)
        return x
