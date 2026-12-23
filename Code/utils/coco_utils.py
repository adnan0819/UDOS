import json
from pathlib import Path


def save_coco(polys, out_path: Path, image_h, image_w, category_id=0):
    """polys = list[Polygon]; writes minimal COCO json."""
    anns = []
    for idx, p in enumerate(polys, 1):
        x, y, w, h = p.bounds[0], p.bounds[1], p.bounds[2]-p.bounds[0], p.bounds[3]-p.bounds[1]
        anns.append({
            "id": idx,
            "image_id": 1,
            "category_id": category_id,
            "segmentation": [list(np.array(p.exterior.coords).ravel())],
            "area": p.area,
            "bbox": [x, y, w, h],
            "iscrowd": 0
        })
    coco = {
        "images": [{"id": 1, "file_name": out_path.stem + ".jpg", "height": image_h, "width": image_w}],
        "annotations": anns,
        "categories": [{"id": category_id, "name": "building"}]
    }
    with open(out_path, "w") as f:
        json.dump(coco, f, indent=2)
