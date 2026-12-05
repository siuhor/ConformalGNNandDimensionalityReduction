""" GNN Models """

import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATv2Conv

class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv1(x, edge_index).relu()
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x

    def no_last_layer(self, x, edge_index, edge_weight=None):
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv1(x, edge_index, edge_weight).relu()
        return x


# https://antoniolonga.github.io/Pytorch_geometric_tutorials/posts/post3.html
class GAT(torch.nn.Module):
    def __init__(self, hidden_channels, dataset):
        super(GAT, self).__init__()
        self.in_head = 8
        self.out_head = 1

        self.conv1 = GATv2Conv(dataset.num_features, hidden_channels, heads=self.in_head, dropout = 0.6)
        self.conv2 = GATv2Conv(hidden_channels*self.in_head, dataset.num_classes, concat=False, heads=self.out_head, dropout=0.6)

    def forward(self, x, edge_index):
        x = F.dropout(x, p=0.6, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=0.6, training=self.training)
        x = self.conv2(x, edge_index)

        x = F.log_softmax(x, dim=1)
        return x