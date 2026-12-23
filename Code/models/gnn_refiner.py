import torch
import torch.nn as nn
from torch_geometric.nn import GINEConv
from torch_geometric.utils import to_dense_batch


class MLP(nn.Sequential):
    def __init__(self, sizes):
        layers = []
        for i in range(len(sizes) - 1):
            layers += [nn.Linear(sizes[i], sizes[i + 1])]
            if i < len(sizes) - 2:
                layers += [nn.ReLU()]
        super().__init__(*layers)


class GNNRefiner(nn.Module):
    """
    GINEConv backbone with optional Aux patch embedding.
    Node features dim_in  = node_dim
    Edge features dim_e   = edge_dim
    """
    def __init__(self, node_dim: int, edge_dim: int, hidden: int = 128,
                 num_layers: int = 2, use_aux: bool = True, aux_dim: int = 64,
                 out_dim: int = 9):            # x,y,w,h,angle,type,valid ...
        super().__init__()
        self.edge_mlp = nn.Linear(edge_dim, hidden)
        self.convs = nn.ModuleList([
            GINEConv(MLP([hidden, hidden, hidden]), train_eps=True)
            for _ in range(num_layers)
        ])
        self.node_proj = nn.Linear(node_dim, hidden)
        self.use_aux = use_aux
        if use_aux:
            self.aux_mlp = MLP([aux_dim, hidden])
        self.head = MLP([hidden * (2 if use_aux else 1), hidden, out_dim])

    def forward(self, data):
        """
        data.x         (N,node_dim)
        data.edge_index(2,E)
        data.edge_attr (E,edge_dim)
        data.aux       (N,aux_dim) optional
        """
        x = self.node_proj(data.x)
        edge_attr = self.edge_mlp(data.edge_attr)
        for conv in self.convs:
            x = conv(x, data.edge_index, edge_attr).relu()
        if self.use_aux:
            aux = self.aux_mlp(data.aux)
            x = torch.cat([x, aux], dim=1)
        return self.head(x)           # (N,out_dim)
