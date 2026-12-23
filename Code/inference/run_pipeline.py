import argparse, yaml, cv2, torch, json
from pathlib import Path
import numpy as np

from models.point_predictor import PointPredictor
from models.sam_wrapper import SAMWrapper
from models.gnn_refiner import GNNRefiner
from utils.geometry import mask_to_polygon
from data.graph_builder import build_graph
from utils.coco_utils import save_coco


@torch.no_grad()
def main(cfg, args):
    # 1. point predictor
    point_model = PointPredictor().cuda().eval()
    point_model.load_state_dict(torch.load(args.point_weights))

    # 2. SAM
    sam = SAMWrapper(args.sam_ckpt)

    # 3. GNN refiner
    gnn = GNNRefiner(node_dim=5, edge_dim=4,
                     hidden=cfg['model']['hidden_dim'],
                     num_layers=cfg['model']['num_gine_layers']).cuda().eval()
    if args.gnn_weights:
        gnn.load_state_dict(torch.load(args.gnn_weights))

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = Path(args.data_root) / "images"

    for img_path in img_dir.glob("*"):
        img_bgr = cv2.imread(str(img_path))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # --- point prediction (toy: use center of image tile as a box) ---
        H, W = img_rgb.shape[:2]
        boxes = np.array([[0, 0, W, H]])  # replace with real predictor boxes
        masks = sam.segment_from_boxes(img_rgb, boxes)

        polygons = []
        for m in masks:
            p = mask_to_polygon(m)
            if p is not None:
                polygons.append(p)

        if not polygons: continue
        graph = build_graph(polygons, cfg['graph']).cuda()
        pred = gnn(graph).cpu().numpy()

        # post-process predictions to Polygons / RotRects here …

        # save COCO
        save_coco(polygons, out_dir / f"{img_path.stem}_pred.json", H, W)

        print("processed", img_path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--point-weights", default="weights/point_predictor.pth")
    parser.add_argument("--sam-ckpt", default="weights/sam_vit_h_4b8939.pth")
    parser.add_argument("--gnn-weights", default="")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    main(cfg, args)
