"""Assembles a scene from separately built 3D objects and films it as a white previz.

    Blender -b --factory-startup --python scene_previz.py -- job.json

Everything in the job is placed in the frame of the camera that shot the footage: that camera
sits at the origin, looks down -Z, with +X to its right and +Y up, in metres.

    size             [width, height] of the picture
    focalPixels      focal length of the original camera in pixels of that picture
    framesPerSecond
    paint            when true, entries that carry "colours" (a .npy of linear RGB per vertex,
                     in the file's own vertex order) wear them instead of white clay, and the
                     floor takes ground.colour
    meshes           [{name, ply, matrix?}]: meshes whose vertices are already in the camera's
                     frame, or are carried into it by the 4 x 4 `matrix` (rows)
    animated         [{name, ply, vertices}]: a mesh that moves. `ply` gives its triangles and
                     `vertices` is a .npy of shape [frames, vertices, 3], in the camera's frame
    models           [{name, glb, matrix}]: glTF models and the 4 x 4 matrix (rows) that carries
                     their own coordinates into the camera's frame
    ground           {point, normal, size, grid?}: the floor as a plane, or absent. `grid` is the
                     side in metres of squares ruled on it, which show how the floor recedes
                     when a camera sees little else
    decimate         optional share of each model's triangles to keep, 0...1
    orbit            {pivot, degrees: [from, to], elevation: [from, to], frames, hold}: a camera
                     move that starts as the original camera and travels around `pivot`, about
                     the ground's normal. `hold` frames stand still at each end.
    takes            instead of `orbit`: [{name, path}], each a camera given frame by frame as
                     4 x 4 camera-to-scene matrices (rows). Every take is rendered.
    stills           frames to also save as "<output>-<take>-<frame>.png"
    classes          when true, every take is also rendered as "<output>-<take>-classes.mp4"
                     (or, given a list of frames, as "<output>-<take>-classes-<frame>.png"):
                     flat colours that say what each pixel is, for measuring a re-render against
                     the previz. An entry's "class" picks its colour: dancer red, person yellow,
                     flowers green, plant blue, built magenta; the floor is black, the sky white.
                     Without one, animated meshes are the dancer, meshes people, models built.
    save             false to leave out the .blend (and the .pc2 beside it)
    output           path prefix; "<output>-<take>.mp4" and "<output>.blend" are written

The saved .blend plays on its own: every take is a keyframed camera named after it, and each
animated mesh reads its motion from "<output>-<name>.pc2", written beside it.

Progress goes to standard output as lines "PREVIZ <take> <frame> <frames>".
"""
import json
import math
import struct
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

job = json.load(open(sys.argv[sys.argv.index("--") + 1]))
width, height = job["size"]
scene = bpy.context.scene
for collection in (bpy.data.objects, bpy.data.meshes, bpy.data.lights, bpy.data.cameras):
    for item in list(collection):
        collection.remove(item)


def read_ply(path):
    """Vertices and triangles of a binary little-endian PLY, exactly as stored."""
    data = open(path, "rb").read()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode("ascii").split("\n")
    counts = {line.split()[1]: int(line.split()[2]) for line in header if line.startswith("element")}
    kinds = {"float": "f4", "double": "f8", "uchar": "u1", "int": "i4", "uint": "u4"}
    fields, element = [], ""
    for line in header:
        if line.startswith("element"):
            element = line.split()[1]
        elif line.startswith("property") and element == "vertex":
            fields.append((line.split()[2], "<" + kinds[line.split()[1]]))
    vertex = np.dtype(fields)
    vertices = np.frombuffer(data, vertex, counts["vertex"], end)
    positions = np.stack([vertices["x"], vertices["y"], vertices["z"]], axis=1)
    face = np.dtype([("count", "u1"), ("corners", "<i4", 3)])
    faces = np.frombuffer(data, face, counts["face"], end + counts["vertex"] * vertex.itemsize)["corners"]
    return positions, faces


# --- Looks: white clay under one soft key light ------------------------------------------------

def linear(displayed):
    return displayed / 12.92 if displayed <= 0.04045 else ((displayed + 0.055) / 1.055) ** 2.4


clay = bpy.data.materials.new("clay")
clay.use_nodes = True
nodes, links = clay.node_tree.nodes, clay.node_tree.links
nodes.clear()
diffuse = nodes.new("ShaderNodeBsdfDiffuse")
diffuse.inputs["Color"].default_value = (0.8, 0.8, 0.8, 1)
links.new(diffuse.outputs[0], nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])

# The same clay, wearing the colours the footage showed on each vertex.
painted = clay.copy()
painted.name = "painted clay"
worn_colour = painted.node_tree.nodes.new("ShaderNodeAttribute")
worn_colour.attribute_name = "paint"
painted.node_tree.links.new(worn_colour.outputs["Color"], next(n for n in painted.node_tree.nodes if n.type == "BSDF_DIFFUSE").inputs["Color"])
paint = bool(job.get("paint"))
clay_palette = {}


def clay_surface(value):
    # The guide remains neutral white. Albedo differences preserve seams, glazing,
    # eyelids and surface boundaries the single white shader used to erase.
    if value not in clay_palette:
        material = clay.copy()
        material.name = f"Porcelain {value:.3f}"
        node = next(n for n in material.node_tree.nodes if n.type == "BSDF_DIFFUSE")
        node.inputs["Color"].default_value = (value, value, value, 1)
        material.diffuse_color = (value, value, value, 1)
        clay_palette[value] = material
    return clay_palette[value]


def wear(meshes, entry):
    """Paints an entry's meshes with its per-vertex colours, taken in the order the meshes are given."""
    if not paint or "colours" not in entry:
        if "clay" in entry:
            for mesh in meshes:
                mesh.materials[0] = clay_surface(entry["clay"])
        return
    colours = np.load(entry["colours"])
    start = 0
    for mesh in meshes:
        count = len(mesh.vertices)
        rgba = np.ones((count, 4), dtype=np.float32)
        rgba[:, :3] = colours[start:start + count]
        start += count
        layer = mesh.color_attributes.new("paint", "FLOAT_COLOR", "POINT")
        layer.data.foreach_set("color", rgba.reshape(-1))
        mesh.materials.clear()
        mesh.materials.append(painted)


world = bpy.data.worlds.new("studio")
world.use_nodes = True
nodes, links = world.node_tree.nodes, world.node_tree.links
nodes.clear()
path = nodes.new("ShaderNodeLightPath")
strength = nodes.new("ShaderNodeMath")
strength.operation = "MULTIPLY_ADD"
links.new(path.outputs["Is Camera Ray"], strength.inputs[0])
# Bright all around for the clay; a calm grey where the camera looks past everything.
strength.inputs[1].default_value = linear(0.32) - 0.5
strength.inputs[2].default_value = 0.5
background = nodes.new("ShaderNodeBackground")
links.new(strength.outputs[0], background.inputs["Strength"])
links.new(background.outputs[0], nodes.new("ShaderNodeOutputWorld").inputs["Surface"])
scene.world = world

# --- The scene --------------------------------------------------------------------------------

def add_mesh(name, positions, faces):
    mesh = bpy.data.meshes.new(name)
    # The GLB/PLY boundary already supplies triangle indices. Avoid millions
    # of Python tuples for dense flowers and the seated crowd.
    mesh.vertices.add(len(positions))
    mesh.vertices.foreach_set("co", np.ascontiguousarray(positions, dtype=np.float32).reshape(-1))
    mesh.loops.add(3 * len(faces))
    mesh.loops.foreach_set("vertex_index", np.ascontiguousarray(faces, dtype=np.int32).reshape(-1))
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start", np.arange(0, 3 * len(faces), 3, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=bool))
    mesh.materials.append(clay)
    mesh.update()
    item = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(item)
    return item


def reduce_static(item, fraction):
    if fraction >= 1:
        return
    thin = item.modifiers.new("previz", "DECIMATE")
    thin.ratio = fraction
    dense = item.data
    item.data = bpy.data.meshes.new_from_object(item.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    item.modifiers.clear()
    bpy.data.meshes.remove(dense)
    item.data.polygons.foreach_set("use_smooth", np.ones(len(item.data.polygons), dtype=bool))


kinds = {}        # object name -> class, for the pass that says what each pixel is
for entry in job.get("meshes", []):
    item = add_mesh(entry["name"], *read_ply(entry["ply"]))
    kinds[item.name] = entry.get("class", "person")
    wear([item.data], entry)
    if "matrix" in entry:
        item.matrix_world = Matrix(entry["matrix"])
    if job.get("set_detail") and kinds[item.name] == "person" and len(item.data.polygons) > 9000:
        reduce_static(item, 9000 / len(item.data.polygons))

animated = []
for entry in job.get("animated", []):
    positions = np.load(entry["vertices"], mmap_mode="r")
    animated.append((add_mesh(entry["name"], positions[0], read_ply(entry["ply"])[1]), positions))
    kinds[animated[-1][0].name] = entry.get("class", "dancer")
    wear([animated[-1][0].data], entry)

# The glTF importer turns files to Blender's Z-up; this turns them back, so a model's own
# coordinates are the ones its matrix expects.
to_file_axes = Matrix(((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, 0, 0, 1)))
for entry in job.get("models", []):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=entry["glb"])
    imported = [item for item in bpy.data.objects if item not in before]
    placement = Matrix(entry["matrix"])
    for item in imported:
        if item.type == "MESH":
            item.data.materials.clear()
            item.data.materials.append(clay)
    wear([item.data for item in imported if item.type == "MESH"], entry)
    for item in imported:
        if item.parent is None:
            item.matrix_world = placement @ to_file_axes @ item.matrix_world
        if item.type == "MESH":
            item.name = entry["name"]
            kinds[item.name] = entry.get("class", "built")
            reduce_static(item, job.get("decimate", 1))

up = Vector((0, 1, 0))
if "ground" in job:
    up = Vector(job["ground"]["normal"]).normalized()
    size = job["ground"].get("size", 80)
    floor = add_mesh("ground", [(-size, 0, -size), (size, 0, -size), (size, 0, size), (-size, 0, size)], [(0, 3, 2), (0, 2, 1)])
    surface = Vector(job["ground"]["point"]) + up * job["ground"].get("surfaceOffset", 0)
    floor.matrix_world = Matrix.Translation(surface) @ Vector((0, 1, 0)).rotation_difference(up).to_matrix().to_4x4()
    if job["ground"].get("grid"):
        ruled = clay.copy()
        ruled.name = "ruled clay"
        nodes, links = ruled.node_tree.nodes, ruled.node_tree.links
        # The plane lies in its own x and z; the brick pattern is drawn over x and y.
        place = nodes.new("ShaderNodeTexCoord")
        split = nodes.new("ShaderNodeSeparateXYZ")
        flat = nodes.new("ShaderNodeCombineXYZ")
        links.new(place.outputs["Object"], split.inputs[0])
        links.new(split.outputs["X"], flat.inputs["X"])
        links.new(split.outputs["Z"], flat.inputs["Y"])
        squares = nodes.new("ShaderNodeTexBrick")
        squares.offset = 0
        squares.squash = 1
        tone = job["ground"].get("colour", (0.8, 0.8, 0.8)) if paint else (0.8, 0.8, 0.8)
        squares.inputs["Color1"].default_value = squares.inputs["Color2"].default_value = (*tone, 1)
        squares.inputs["Mortar"].default_value = (*(0.72 * c for c in tone), 1)
        squares.inputs["Scale"].default_value = 1 / job["ground"]["grid"]
        squares.inputs["Mortar Size"].default_value = 0.008
        squares.inputs["Mortar Smooth"].default_value = 0
        squares.inputs["Bias"].default_value = 0
        squares.inputs["Brick Width"].default_value = 1
        squares.inputs["Row Height"].default_value = 1
        links.new(flat.outputs[0], squares.inputs["Vector"])
        links.new(squares.outputs["Color"], next(n for n in nodes if n.type == "BSDF_DIFFUSE").inputs["Color"])
        floor.data.materials.clear()
        floor.data.materials.append(ruled)

key = bpy.data.objects.new("key", bpy.data.lights.new("key", "SUN"))
key.data.energy = 2.4
key.data.angle = math.radians(14)
# From over the original camera's left shoulder.
key.rotation_euler = (math.radians(-32), math.radians(-38), 0)
scene.collection.objects.link(key)
enclosed = any(entry.get("enclosure") for entry in job.get("meshes", []))
if enclosed:
    # A closed room blocks the sky and the sun. Place soft lights inside the
    # calibrated volume rather than cutting the ceiling away for a side shot.
    key.hide_render = True
    for label, origin, target, watts in (
            ("softbox", (-.85, .82, .12), (0, 0, -.85), 21),
            ("fill", (1.0, .6, -1.8), (0, -.1, -1.0), 19),
            ("room", (0, .6, -3.6), (0, -.3, -5.2), 32),
            ("return", (.22, .88, .84), (.48, -.35, .65), 18)):
        fixture = bpy.data.objects.new(label, bpy.data.lights.new(label, "AREA"))
        fixture.data.energy, fixture.data.size = watts, 1.1
        fixture.location = origin
        fixture.rotation_euler = (Vector(target) - Vector(origin)).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(fixture)

# --- The camera -------------------------------------------------------------------------------

lens = bpy.data.cameras.new("retake")
lens.sensor_width = 36
lens.sensor_fit = "AUTO"
lens.lens = job["focalPixels"] * 36 / max(width, height)
lens.clip_start = 0.05
lens.clip_end = 2000
camera = bpy.data.objects.new("retake", lens)
scene.collection.objects.link(camera)
scene.camera = camera

takes = job.get("takes") or [{"name": "", "path": None}]
move = job.get("orbit")
frames = len(takes[0]["path"]) if takes[0]["path"] else move["frames"]
take = takes[0]


def place_camera(frame):
    if take["path"]:
        camera.matrix_world = Matrix(take["path"][min(max(frame - 1, 0), frames - 1)])
        return
    pivot = Vector(move["pivot"])
    hold = move.get("hold", 0)
    # Sideways as the original camera sees it, flattened onto the ground: the axis the camera rises over.
    side = Vector((1, 0, 0))
    side = (side - up * side.dot(up)).normalized()
    travel = min(max((frame - 1 - hold) / max(frames - 1 - 2 * hold, 1), 0), 1)
    eased = travel * travel * (3 - 2 * travel)
    around = math.radians(move["degrees"][0] + (move["degrees"][1] - move["degrees"][0]) * eased)
    over = math.radians(move["elevation"][0] + (move["elevation"][1] - move["elevation"][0]) * eased)
    # Positive degrees carry the camera to its right; positive elevation raises it.
    turn = Matrix.Rotation(around, 4, up) @ Matrix.Rotation(-over, 4, side)
    camera.matrix_world = Matrix.Translation(pivot) @ turn @ Matrix.Translation(-pivot)


# --- Rendering --------------------------------------------------------------------------------

render = scene.render
render.engine = "CYCLES"
scene.cycles.device = "CPU"
if job.get("device") == "OPTIX":
    preferences = bpy.context.preferences.addons["cycles"].preferences
    preferences.compute_device_type = "OPTIX"
    preferences.refresh_devices()
    if not any(d.type == "OPTIX" for d in preferences.devices):
        raise RuntimeError("This render requires a compatible OptiX device")
    for device in preferences.devices:
        device.use = device.type == "OPTIX"
    scene.cycles.device = "GPU"
scene.cycles.samples = job.get("samples", 32)
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 3
render.resolution_x, render.resolution_y = width, height
render.resolution_percentage = 100
rate = job["framesPerSecond"]
render.fps = max(1, round(rate))
render.fps_base = render.fps / rate
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"
if job.get("detailed"):
    # Retain the contours of white clay in directly illuminated areas.
    scene.view_settings.exposure = -.92 if enclosed else -.65
scene.frame_start, scene.frame_end = 1, frames
# Most of the scene stands still: it is prepared once and kept between frames.
render.use_persistent_data = True


def prepare(scene, *_):
    frame = min(max(scene.frame_current, 1), frames)
    for item, positions in animated:
        item.data.vertices.foreach_set("co", np.ascontiguousarray(positions[frame - 1], dtype=np.float32).reshape(-1))
        item.data.update()
    place_camera(frame)
    print(f"PREVIZ {take['name']} {frame} {frames}", flush=True)


bpy.app.handlers.frame_change_pre.append(prepare)
place_camera(1)

for take in takes:
    label = f"-{take['name']}" if take["name"] else ""
    if hasattr(render.image_settings, "media_type"):
        render.image_settings.media_type = "IMAGE"
    render.image_settings.file_format = "PNG"
    for frame in job.get("stills", []):
        scene.frame_set(frame)
        render.filepath = f"{job['output']}{label}-{frame:04d}.png"
        bpy.ops.render.render(write_still=True)
    if not job.get("video", True):
        continue
    if hasattr(render.image_settings, "media_type"):
        render.image_settings.media_type = "VIDEO"
    render.image_settings.file_format = "FFMPEG"
    render.ffmpeg.format = "MPEG4"
    render.ffmpeg.codec = "H264"
    render.ffmpeg.constant_rate_factor = "HIGH"
    render.ffmpeg.gopsize = 12
    render.ffmpeg.audio_codec = "NONE"
    render.filepath = f"{job['output']}{label}.mp4"
    bpy.ops.render.render(animation=True)

# --- What each pixel is -----------------------------------------------------------------------
if job.get("classes"):
    # Class passes must be exact labels, not exposure-adjusted or dithered.
    exposure, dither = scene.view_settings.exposure, render.dither_intensity
    scene.view_settings.exposure = render.dither_intensity = 0
    colours = {"dancer": (1, 0, 0), "person": (1, 1, 0), "flowers": (0, 1, 0), "plant": (0, 0, 1), "built": (1, 0, 1), "floor": (0, 0, 0)}
    flat = {}
    for name, colour in colours.items():
        material = bpy.data.materials.new(f"class {name}")
        material.use_nodes = True
        nodes, links = material.node_tree.nodes, material.node_tree.links
        nodes.clear()
        glow = nodes.new("ShaderNodeEmission")
        glow.inputs["Color"].default_value = (*colour, 1)
        links.new(glow.outputs[0], nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
        flat[name] = material
    sky = bpy.data.worlds.new("class sky")
    sky.use_nodes = True
    sky.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
    sky.node_tree.nodes["Background"].inputs["Strength"].default_value = 1
    worn = {}
    for item in bpy.data.objects:
        if item.type == "MESH":
            worn[item.name] = list(item.data.materials)
            item.data.materials.clear()
            item.data.materials.append(flat[kinds.get(item.name, "floor")])
    scene.world = sky
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    for take in takes:
        label = f"-{take['name']}" if take["name"] else ""
        if isinstance(job["classes"], list):
            if hasattr(render.image_settings, "media_type"):
                render.image_settings.media_type = "IMAGE"
            render.image_settings.file_format = "PNG"
            render.image_settings.color_mode = "RGB"
            render.image_settings.color_depth = "8"
            render.image_settings.compression = 60
            for frame in job["classes"]:
                scene.frame_set(frame)
                render.filepath = f"{job['output']}{label}-classes-{frame:04d}.png"
                bpy.ops.render.render(write_still=True)
            continue
        if hasattr(render.image_settings, "media_type"):
            render.image_settings.media_type = "VIDEO"
        render.image_settings.file_format = "FFMPEG"
        render.ffmpeg.format = "MPEG4"
        render.ffmpeg.codec = "H264"
        render.ffmpeg.constant_rate_factor = "PERC_LOSSLESS"
        render.ffmpeg.audio_codec = "NONE"
        render.filepath = f"{job['output']}{label}-classes.mp4"
        bpy.ops.render.render(animation=True)
    for item in bpy.data.objects:
        if item.name in worn:
            item.data.materials.clear()
            for material in worn[item.name]:
                item.data.materials.append(material)
    scene.world = world
    scene.view_settings.exposure, render.dither_intensity = exposure, dither
    scene.cycles.samples = job.get("samples", 32)
    scene.cycles.use_denoising = True

# --- The scene file ---------------------------------------------------------------------------
if not job.get("save", True):
    print("PREVIZ done", flush=True)
    sys.exit()
# What the handler above did frame by frame is written into the file, so it plays without it.
bpy.app.handlers.frame_change_pre.remove(prepare)
scene.frame_set(1)
for take in takes:
    if not take["path"]:
        continue
    shot = bpy.data.objects.new(take["name"], lens)
    scene.collection.objects.link(shot)
    shot.rotation_mode = "QUATERNION"
    previous = None
    for frame, rows in enumerate(take["path"], start=1):
        matrix = Matrix(rows)
        turn = matrix.to_quaternion()
        if previous is not None and previous.dot(turn) < 0:
            turn.negate()          # the same rotation, on the side that does not spin between keys
        previous = turn.copy()
        shot.location, shot.rotation_quaternion = matrix.to_translation(), turn
        shot.keyframe_insert("location", frame=frame)
        shot.keyframe_insert("rotation_quaternion", frame=frame)
if any(take["path"] for take in takes):
    scene.camera = bpy.data.objects[next(take["name"] for take in takes if take["path"])]
    bpy.data.objects.remove(camera)
for (item, positions), entry in zip(animated, job.get("animated", [])):
    cache = f"{job['output']}-{entry['name']}.pc2"
    with open(cache, "wb") as file:
        file.write(struct.pack("<12siiffi", b"POINTCACHE2\0", 1, positions.shape[1], 1.0, 1.0, positions.shape[0]))
        np.ascontiguousarray(positions, dtype="<f4").tofile(file)
    item.data.vertices.foreach_set("co", np.ascontiguousarray(positions[0], dtype=np.float32).reshape(-1))
    item.data.update()
    motion = item.modifiers.new("performance", "MESH_CACHE")
    motion.cache_format = "PC2"
    motion.filepath = cache
    motion.frame_start = 1          # the file's first sample belongs to frame 1
    # Checked, not assumed: the file must give back the positions it was written from.
    middle = positions.shape[0] // 2
    scene.frame_set(middle + 1)
    evaluated = item.evaluated_get(bpy.context.evaluated_depsgraph_get())
    played = evaluated.to_mesh()
    back = np.empty(len(played.vertices) * 3, dtype=np.float32)
    played.vertices.foreach_get("co", back)
    evaluated.to_mesh_clear()
    error = float(np.abs(back.reshape(-1, 3) - positions[middle]).max())
    print(f"PREVIZ cache {entry['name']} deviation {error:.6f}", flush=True)
    if not np.isfinite(error) or error > .0001:
        raise ValueError(f"Blender's mesh cache differs from the source by {error} m")
    scene.frame_set(1)
# The blend and the caches can be moved together.
bpy.context.preferences.filepaths.save_version = 0
for item, _ in animated:
    modifier = item.modifiers["performance"]
    modifier.filepath = "//" + bpy.path.basename(modifier.filepath)
bpy.ops.wm.save_as_mainfile(filepath=job["output"] + ".blend", check_existing=False, relative_remap=False, compress=True)
print("PREVIZ done", flush=True)
