"""Small closed solids for Blender's animated PLY / vertex-cache pair."""
import numpy as np


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def rounded(width, height, radius):
    # Counterclockwise, looking down the extrusion axis at the front cap.
    a = (np.arange(4)[:, None] + np.linspace(0, 1, 6)) * np.pi / 2
    centres = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * (np.array([width, height]) / 2 - radius)
    return (centres[:, None] + radius * np.stack([np.cos(a), np.sin(a)], -1)).reshape(-1, 2)


class Mesh:
    def __init__(self):
        self.vertices, self.faces, self.shades = [], [], []
        self.count = 0

    def loft(self, rings, shade=1., loop=False):
        """Join successive sections [frame, section, perimeter, xyz] and seal both ends."""
        frames, steps, n, _ = rings.shape
        grid = np.arange(steps * n).reshape(steps, n) + self.count
        if loop:
            grid = np.vstack((grid, grid[0]))
        a, b = grid[:-1].ravel(), np.roll(grid[:-1], -1, axis=1).ravel()
        c, d = grid[1:].ravel(), np.roll(grid[1:], -1, axis=1).ravel()
        self.faces.extend((np.column_stack((a, b, d)), np.column_stack((a, d, c))))
        self.vertices.append(rings.reshape(frames, -1, 3))
        self.count += steps * n
        if not loop:
            self.vertices.append(rings[:, [0, -1]].mean(axis=2))
            for i, edge in enumerate((grid[0, ::-1], grid[-1])):
                self.faces.append(np.column_stack((edge, np.roll(edge, -1), np.full(n, self.count + i))))
            self.count += 2
        self.shades.append(np.full(steps * n + (0 if loop else 2), shade, np.float32))

    def slab(self, centre, basis, size, radius, bevel, shade=1.):
        """Bevel both rims so the broad faces stay flat under smooth shading."""
        w, h, t = size
        rings = []
        for sign, angles in ((-1, (0, 45, 90)), (1, (90, 45, 0))):
            for a in np.radians(angles):
                inset = bevel * (1 - np.sin(a))
                xy = rounded(w - 2 * inset, h - 2 * inset, radius - inset)
                rings.append(np.column_stack((xy, np.full(len(xy), sign * (t / 2 - bevel + bevel * np.cos(a))))))
        self.loft(centre[:, None, None] + np.einsum('spk,fjk->fspj', rings, basis), shade)

    def band(self, centre, basis, radius, width, thickness):
        # The band is an annulus, not a disc through the wearer's arm.
        a = np.arange(40) * (2 * np.pi / 40)
        radial = np.stack([np.cos(a), np.zeros_like(a), -np.sin(a)], -1)
        profile = rounded(thickness, width, thickness * .38)
        rings = radial[:, None] * (radius + profile[:, 0, None]) - profile[:, 1, None] * [0, 1, 0]
        self.loft(centre[:, None, None] + np.einsum('spk,fjk->fspj', rings, basis), loop=True)

    def save(self, directory, name, colour):
        vertices = np.concatenate(self.vertices, axis=1).astype('<f4')
        faces = np.concatenate(self.faces)
        if not np.isfinite(vertices).all():
            raise ValueError(f'{name}: non-finite geometry')
        ply, motion = directory / f'{name}.ply', directory / f'{name}.npy'
        header = (f'ply\nformat binary_little_endian 1.0\nelement vertex {self.count}\n'
                  'property float x\nproperty float y\nproperty float z\n'
                  f'element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n')
        records = np.empty(len(faces), dtype=[('count', 'u1'), ('corners', '<i4', 3)])
        records['count'], records['corners'] = 3, faces
        with ply.open('wb') as stream:
            stream.write(header.encode('ascii'))
            vertices[0].tofile(stream)
            records.tofile(stream)
        np.save(motion, vertices)
        entry = {'name': name, 'ply': str(ply), 'vertices': str(motion), 'class': 'built'}
        if colour is not None:
            path = directory / f'{name}_colours.npy'
            np.save(path, np.minimum(1, np.concatenate(self.shades)[:, None] * colour).astype(np.float32))
            entry['colours'] = str(path)
        return entry
