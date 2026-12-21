"""Sparse source-camera checks. The fitted meshes never depend on a retake camera."""
import cv2
import numpy as np

from lib import read_ply


STEP = 4  # pixel spacing for the visibility test


def depth_buffer(uv, depth, triangles, shape):
    """Nearest mesh intersection at grid points, with perspective-correct depth."""
    z = np.full(shape, np.inf, np.float32)
    triangles = triangles[(depth[triangles] > .05).all(axis=1)]
    points = uv[triangles] / STEP
    lo = np.maximum(np.ceil(points.min(axis=1)), 0).astype(int)
    hi = np.minimum(np.floor(points.max(axis=1)), np.array(shape[::-1]) - 1).astype(int)
    width, height = np.maximum(hi - lo + 1, 0).T
    counts = width * height
    i = np.repeat(np.arange(len(points)), counts)
    offset = np.arange(len(i)) - (np.cumsum(counts) - counts)[i]
    x, y = lo[i, 0] + offset % width[i], lo[i, 1] + offset // width[i]
    a, b, c = points.transpose(1, 0, 2)
    bx, by = (b - a).T
    cx, cy = (c - a).T
    px, py = x - a[i, 0], y - a[i, 1]
    det = (bx * cy - cx * by)[i]
    with np.errstate(divide='ignore', invalid='ignore'):
        u = (px * cy[i] - py * cx[i]) / det
        v = (py * bx[i] - px * by[i]) / det
        inside = (u >= 0) & (v >= 0) & (u + v <= 1)
    za, zb, zc = depth[triangles[i[inside]]].T
    u, v = u[inside], v[inside]
    np.minimum.at(z, (y[inside], x[inside]), 1 / ((1 - u - v) / za + u / zb + v / zc))
    return z


def bounds(points):
    return np.r_[points.min(axis=0), points.max(axis=0)]


class Views:
    def __init__(self, root, shot):
        self.root = root
        self.size = np.asarray(shot['size'])
        self.focal = shot['focalPixels']
        self.camera = np.asarray(next(t for t in shot['takes'] if t['name'] == 'original')['path'])
        self.body = np.load(root / 'assets/dancer_shot.npy', mmap_mode='r')
        self.triangles = read_ply(next(m for m in shot['animated'] if m['name'] == 'dancer')['ply'])[1]
        self.buffers = {}

    def project(self, f, points):
        camera = self.camera[f]
        p = (points - camera[:3, 3]) @ camera[:3, :3]
        z = -p[..., 2]
        return self.size / 2 + p[..., :2] * [self.focal, -self.focal] / z[..., None], z

    def raster(self, f, points, triangles):
        return depth_buffer(*self.project(f, points), triangles, (self.size[::-1] + STEP - 1) // STEP)

    def body_depth(self, f):
        if f not in self.buffers:
            self.buffers[f] = self.raster(f, self.body[f], self.triangles)
        return self.buffers[f]

    def assess(self, mesh, observations, description):
        faces = np.concatenate(mesh.faces)
        checks, colours = [], []
        for f, box in observations:
            points = np.concatenate([v[f] for v in mesh.vertices])
            z = self.raster(f, points, faces)
            v, u = np.nonzero(z < self.body_depth(f))
            pixels = np.column_stack((u, v)) * STEP
            check = dict(frame=f, observed_px=box.tolist(), visible_box_px=None, box_iou=0.)
            checks.append(check)
            if len(pixels) == 0:
                continue
            low, high = bounds(pixels).reshape(2, 2)
            high = np.minimum(high + STEP, self.size)
            overlap = np.maximum(0, np.minimum(high, box[2:]) - np.maximum(low, box[:2])).prod()
            union = (high - low).prod() + (box[2:] - box[:2]).prod() - overlap
            check.update(visible_box_px=np.r_[low, high].tolist(), box_iou=float(overlap / union))
            inside = ((pixels >= box[:2]) & (pixels < box[2:])).all(axis=1)
            path = self.root / 'shot/frames' / f'{f:03d}.jpg'
            if inside.any() and path.exists():
                image = cv2.imread(str(path))
                x, y = pixels[inside].T
                colours.append(image[y, x, ::-1])
        colour = None
        if colours:
            # Use one source swatch, not a texture of the hand or face on the prop.
            rgb = np.concatenate(colours) / 255.
            light = rgb.mean(axis=1)
            text = description.lower().replace('-', ' ').split()
            if 'silver' in text:
                # Avoid borrowing skin colour from a narrow watch or ring.
                chroma = np.ptp(rgb, axis=1)
                rgb = rgb[chroma <= np.percentile(chroma, 20)]
            elif any(t in text for t in ('black', 'dark')):
                rgb = rgb[light <= np.median(light)]
            elif any(t in text for t in ('white', 'cream', 'ivory', 'light')):
                rgb = rgb[light >= np.percentile(light, 75)]
            c = np.median(rgb, axis=0)
            colour = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
        return checks, colour
