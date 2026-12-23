import cv2
import numpy as np
from shapely.geometry import Polygon


def draw_polygons(img, polys, color=(0, 255, 0)):
    out = img.copy()
    for p in polys:
        pts = np.array(p.exterior.coords, dtype=np.int32)
        cv2.polylines(out, [pts], isClosed=True, color=color, thickness=2)
    return out
