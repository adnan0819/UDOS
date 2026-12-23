import numpy as np
from shapely.geometry import Polygon
from shapely.affinity import rotate
from math import cos, sin, pi


def mask_to_polygon(mask: np.ndarray, simplify_tol: float = 1.0) -> Polygon:
    """Find exterior contour of binary mask and return as shapely Polygon."""
    from skimage import measure
    contours = measure.find_contours(mask.astype(np.uint8), 0.5)
    if not contours:
        return None
    poly = Polygon(contours[0][:, ::-1]).simplify(simplify_tol)
    return poly


def bbox_from_polygon(poly: Polygon):
    x, y, w, h = poly.bounds[0], poly.bounds[1], poly.bounds[2]-poly.bounds[0], poly.bounds[3]-poly.bounds[1]
    return np.array([x+w/2, y+h/2, w, h])


def orientation_from_poly(poly: Polygon):
    """Orientation via PCA of polygon points."""
    pts = np.array(poly.exterior.coords)
    cov = np.cov(pts.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    largest = eigvecs[:, eigvals.argmax()]
    angle = np.arctan2(largest[1], largest[0]) * 180 / pi
    return angle


def overlap_ratio(poly_a: Polygon, poly_b: Polygon):
    inter = poly_a.intersection(poly_b).area
    return inter / min(poly_a.area, poly_b.area + 1e-6)


def parallelism(angle_a, angle_b):
    v1, v2 = np.array([cos(np.deg2rad(angle_a)), sin(np.deg2rad(angle_a))]), \
             np.array([cos(np.deg2rad(angle_b)), sin(np.deg2rad(angle_b))])
    return float(np.dot(v1, v2))      # already |v|=1
