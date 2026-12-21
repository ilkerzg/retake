"""Blender: writes the vertices of several glTF files, each in its file's own coordinates, to one .npz.

    Blender -b --factory-startup --python dump_glbs.py -- out.npz a.glb b.glb ...

Array v_<n> holds the vertices of the n-th file.
"""
import sys
import bpy
import numpy as np
from mathutils import Matrix

target, *sources = sys.argv[sys.argv.index("--") + 1:]
to_file_axes = Matrix(((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, 0, 0, 1)))
out = {}
for n, source in enumerate(sources):
    for item in list(bpy.data.objects):
        bpy.data.objects.remove(item)
    bpy.ops.import_scene.gltf(filepath=source)
    parts = []
    for item in bpy.data.objects:
        if item.type != "MESH":
            continue
        matrix = np.array(to_file_axes @ item.matrix_world)
        vertices = np.empty(len(item.data.vertices) * 3, dtype=np.float32)
        item.data.vertices.foreach_get("co", vertices)
        parts.append(vertices.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])
    out[f"v_{n}"] = np.concatenate(parts).astype(np.float32)
    print("MESH", n, source.split("/")[-1], len(out[f"v_{n}"]), flush=True)
np.savez(target, **out)
