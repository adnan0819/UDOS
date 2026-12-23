import torch
import numpy as np
from segment_anything import sam_model_registry, SamPredictor


class SAMWrapper:
    """Thin wrapper around SAM2 predictor."""
    def __init__(self, ckpt_path: str, model_type: str = "vit_h", device: str = "cuda"):
        sam = sam_model_registry[model_type](checkpoint=ckpt_path)
        self.predictor = SamPredictor(sam.to(device))
        self.device = device

    @torch.no_grad()
    def segment_from_boxes(self, img_rgb: np.ndarray, boxes_xyxy: np.ndarray):
        """
        img_rgb : (H,W,3) uint8
        boxes_xyxy : (N,4) array [[x1,y1,x2,y2], ...]
        returns masks list bool (H,W)
        """
        self.predictor.set_image(img_rgb)
        masks = []
        for box in boxes_xyxy:
            m, _, _ = self.predictor.predict(box=box, multimask_output=False)
            masks.append(m[0])
        return masks
