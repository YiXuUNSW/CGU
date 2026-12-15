import math

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv, GCNConv

CONVOLUTIONS = {"gcn": GCNConv, "gat": GATConv}


def edge_scores(embeddings, source, target):
    return (embeddings[source] * embeddings[target]).sum(dim=-1)


def integration_steps(horizon, step_size):
    num_full_steps = math.floor(horizon / step_size + 1e-9)
    steps = [step_size] * num_full_steps
    remainder = horizon - num_full_steps * step_size
    if remainder > 1e-9:
        steps.append(remainder)
    return steps


class Backbone(nn.Module):
    def __init__(self, name, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.conv1 = CONVOLUTIONS[name](input_dim, hidden_dim)
        self.conv2 = CONVOLUTIONS[name](hidden_dim, output_dim)

    def forward(self, features, edge_index):
        hidden = self.conv1(features, edge_index)
        return hidden, self.conv2(F.relu(hidden), edge_index)


class ForgettingFlow(nn.Module):
    def __init__(self, weight, nodes):
        super().__init__()
        self.weight = nn.Parameter(weight)
        self.nodes = nodes

    def forward(self, embeddings, steps):
        state = embeddings[self.nodes]
        for step in steps:
            state = state + step * (state @ self.weight)
        return embeddings.index_copy(0, self.nodes, state)


class CGU(nn.Module):
    def __init__(self, backbone, features, edge_index, flow_nodes, flow_weights, step_size):
        super().__init__()
        self.conv2 = backbone.conv2
        self.flow1 = ForgettingFlow(flow_weights[0], flow_nodes[0])
        self.flow2 = ForgettingFlow(flow_weights[1], flow_nodes[1])
        self.step_size = step_size
        self.edge_index = edge_index
        with torch.no_grad():
            self.base_hidden = backbone.conv1(features, edge_index)

    def forward(self, horizon):
        steps = integration_steps(horizon, self.step_size)
        hidden = self.flow1(self.base_hidden, steps)
        output = self.flow2(self.conv2(F.relu(hidden), self.edge_index), steps)
        return hidden, output

    def flow_weights(self):
        return [self.flow1.weight.detach(), self.flow2.weight.detach()]
