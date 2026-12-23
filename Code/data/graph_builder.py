import numpy as np
from shapely.geometry import Polygon, Point
from torch_geometric.data import Data

from utils.geometry import overlap_ratio, parallelism


def build_graph(polygons: list[Polygon], config) -> Data:
    """Return PyG Data with node/edge features."""
    n = len(polygons)
    if n == 0:
        return None

    # Node features
    node_feats = []
    centers = []
    angles = []
    for poly in polygons:
        cx, cy, w, h = poly.bounds[0] + (poly.bounds[2]-poly.bounds[0])/2, \
                       poly.bounds[1] + (poly.bounds[3]-poly.bounds[1])/2, \
                       poly.bounds[2]-poly.bounds[0], poly.bounds[3]-poly.bounds[1]
        ang = parallelism(0, 0)  # placeholder
        node_feats.append([cx, cy, w, h, ang])
        centers.append((cx, cy))
        angles.append(ang)
    node_feats = np.asarray(node_feats, dtype=np.float32)

    # edges
    src, dst, edge_attr = [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = np.array(centers[i]) - np.array(centers[j])
            dist = np.hypot(dx, dy)
            if dist > config['radius']:
                continue
            par = parallelism(angles[i], angles[j])
            # consistency
            # will be filled later by dataset class after all distances are known
            overlap = overlap_ratio(polygons[i], polygons[j])
            src.append(i), dst.append(j)
            edge_attr.append([dist, par, 0.0, overlap])  # consistency placeholder
    if not src:
        return None
    import torch
    return Data(
        x=torch.tensor(node_feats),
        edge_index=torch.tensor([src + dst, dst + src], dtype=torch.long),
        edge_attr=torch.tensor(edge_attr + edge_attr, dtype=torch.float32)
    )
