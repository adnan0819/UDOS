from pathlib import Path
import cv2
import numpy as np
import torch
from torch_geometric.data import InMemoryDataset

from utils.geometry import mask_to_polygon, orientation_from_poly, bbox_from_polygon
from data.graph_builder import build_graph


class BuildingGraphDataset(InMemoryDataset):
    def __init__(self, root, split="train", config=None, transform=None, pre_transform=None):
        self.split = split
        self.cfg = config
        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def processed_file_names(self):
        return [f'{self.split}.pt']

    def process(self):
        data_list = []
        img_dir = Path(self.root) / self.split / "images"
        msk_dir = Path(self.root) / self.split / "masks"
        for img_path in img_dir.glob("*"):
            img = cv2.imread(str(img_path))
            msk = cv2.imread(str(msk_dir / (img_path.stem + "_mask.png")), cv2.IMREAD_GRAYSCALE)
            polys = [mask_to_polygon(msk == 255)]
            data = build_graph(polys, self.cfg['graph'])
            if data is not None:
                # add GT attributes for training supervision if available
                data.y = ...  # fill ground truth attributes tensor
                data_list.append(data)
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])
