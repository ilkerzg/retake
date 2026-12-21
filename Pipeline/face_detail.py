"""Small solid facial features, bound once to the actual deforming head.

A weighted skin attachment keeps contact under rotation. The corneal centre
comes from each tracked iris, not a billboard or a fixed look-at-camera rig.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

import lib
from _prop_mesh import Mesh
from face_motion import head_axes, face_coordinates, connected_head, signals


def enrich(scene, job, survey):
    if not (scene.root / 'raw/face_performance.json').exists():
        return []
    report = lib.raw('face_performance')
    if not report['active']:
        return []
    actor = next(m for m in job['animated'] if m['name'] == 'dancer')
    body = np.load(actor['vertices'], mmap_mode='r')
    rest = np.load(scene.root / 'assets/dancer_shot.npy', mmap_mode='r')
    joints = np.load(scene.root / 'assets/joints_shot.npy')
    tip, axes, span = head_axes(joints)
    shape = np.median((rest[::6] - tip[::6, None]) @ axes[::6], axis=0)
    head = connected_head(shape, lib.read_ply(actor['ply'])[1])
    front = head[shape[head, 2] > -.056]
    cloud = cKDTree(shape[front, :2])
    n = len(body)
    scale = np.median(span)
    with np.load(scene.root / 'raw/landmarks_source.npz') as data:
        face = face_coordinates(data['points'])[0] * scale
    curves = signals(face)
    frames = np.arange(n)
    valid = np.setdiff1d(frames, report['unobserved_frames'])
    def smooth(v):
        return gaussian_filter1d(np.interp(frames, valid, v[valid]), .63, mode='nearest')

    def skin(x, y, relief):
        # Find a stable, anterior patch of the reference face; never pick a finger,
        # an inner eyelid, or a mouth-back vertex when it crosses a frontal ray.
        x, y = np.broadcast_arrays(x, y, subok=False)
        uv = np.stack((x, y), -1)
        d, ids = cloud.query(uv, k=12)
        indices = front[ids]
        depth = shape[indices, 2]
        gain = np.exp(-np.square(d/.0027) - (depth.max(axis=-1, keepdims=True)-depth)/.0016)
        weights = gain / gain.sum(axis=-1, keepdims=True)
        q = np.einsum('fsk,fskd->fsd', weights, body[frames[:,None,None], indices])
        centre = np.einsum('fsk,fskd->fsd', weights, shape[indices, :2])
        return q + (uv-centre) @ axes[:, :, :2].transpose(0,2,1) + axes[:, None, :, 2] * relief

    brows, creases, irises, whites = Mesh(), Mesh(), Mesh(), Mesh()
    # A near-profile track often compresses the far eyelid or mistakes the
    # nose edge for that lid. Fuse only the occluded side with the nearer eye;
    # a visible wink in a frontal view must not become a bilateral blink.
    pose = np.asarray(next(t['path'] for t in job['takes'] if t['name']=='original'))
    to_camera = pose[:,:3,3] - tip
    to_camera /= np.linalg.norm(to_camera, axis=1, keepdims=True)
    yaw = np.einsum('fi,fi->f', axes[:,:,0], to_camera)
    lids = {s:smooth(curves['lid_' + s]) for s in ('left','right')}
    def strip(mesh, x, y, height, thickness=.00065, relief=.00065):
        x, y, height = np.broadcast_arrays(x, y, height)
        centre = skin(x, y, relief)
        t = np.arange(8) * np.pi/4
        up = axes[:, None, None, :, 1] * (np.cos(t)[None,None,:,None] * height[:,:,None,None])
        outward = axes[:, None, None, :, 2] * (np.sin(t)[None,None,:,None] * thickness)
        mesh.loft(centre[:,:,None] + up + outward)

    for i, (side, sign, inner, outer, iris, top, bottom) in enumerate([
            ('left', 1, 362, 263, 473, 386, 374), ('right', -1, 133, 33, 468, 159, 145)]):
        centre = np.median(((joints[:, i+1:i+2] - tip[:, None]) @ axes)[:, 0], axis=0)
        t = np.linspace(-1, 1, 19)[None, :]
        span_x = np.clip(np.nanmedian(abs(face[valid, inner, 0] - face[valid, outer, 0])), .023, .031)
        x = centre[0] + span_x * t*.5
        resting = centre[1] - .0014 + .0014 * t * sign
        occluded = np.clip((-sign*yaw-.32)/.46, 0, .90)
        other = lids['right' if sign==1 else 'left']
        opening = (1-occluded)*lids[side] + occluded*other
        gap = np.clip(opening, .00025, .013)[:, None]
        taper = .07 + .93 * (1-t*t)
        centreline = resting + (gap*.2 - .001)*taper
        strip(whites, x, centreline, gap*.48*taper, .0012, .0013)
        for amount in (-.30, .70):
            strip(creases, x, resting + (gap * amount - .001) * taper, taper*.00074, .0012, .0019)
        # The skin carries the measured brow lift already. Follow the individual
        # arch instead of applying that displacement to it a second time.
        brow_height = np.clip(np.nanmedian(curves['brow_' + side][valid]), .016, .025)
        brow_x = centre[0] + .004*sign + .020*t
        brow_y = centre[1] + brow_height - .005*t*t - .001*t*sign
        strip(brows, brow_x, np.broadcast_to(brow_y,(n,t.shape[1])), .00025 + taper*.00185, .00096, .001)
        offset = face[:, iris, 0] - (face[:, inner, 0] + face[:, outer, 0]) * .5
        dx = np.clip(smooth(offset), -.0065, .0065)[:,None]
        mid = .5 * (face[:, top, 1] + face[:, bottom, 1])
        dy = np.clip(smooth(face[:,iris,1]-mid), -.002, .002)[:,None]
        bell = np.sqrt(np.maximum(0,1-t*t))
        # Clip the iris against both eyelid margins and move it under the
        # closing lids. It is behind the face on a complete blink.
        offset_x = dx + t*.0048
        iris_t = np.clip(2*offset_x/span_x, -1, 1)
        midline = centre[1] - .0014 + .0014*iris_t*sign + (gap*.20-.001)*(1-.93*iris_t**2)
        limit = gap*.47*(1-.93*iris_t**2)
        top_edge = np.minimum(dy+.0054*bell, limit)
        bottom_edge = np.maximum(dy-.0054*bell, -limit)
        height = np.maximum((top_edge-bottom_edge)*.5, .00004)
        reveal = np.clip((gap-.0008)/.0018, 0, 1)
        strip(irises, centre[0] + offset_x, midline + .5*(top_edge+bottom_edge),
              height, .0011, (.0032*reveal - .005*(1-reveal))[:,:,None])

    # Fit a moving recessed lip crease to the actual topology, not an image-space
    # detector polygon. Aperture and smile are already present in the deformed skin.
    x, y, z = shape[head].T
    distances = np.linspace(0., .024, 7)
    centreline = []
    for d in distances:
        in_band = (abs(abs(x)-d)<.0025) & (y<-.023) & (y>-.047) & (z>-.042)
        centreline.append(np.median(y[in_band & (z<=np.percentile(z[in_band],20))]))
    t = np.linspace(-1.,1.,27)[None]
    lip = np.interp(abs(t)*.024, distances, centreline)
    arc = np.broadcast_to(lip,(n,t.shape[1]))
    opening = np.clip(smooth(curves['mouth']),0,.025)[:,None]
    strip(creases, t*.024, arc, .00025 + (.0005+.20*opening)*(1-t*t), .001, .0012)
    entries = []
    for name, mesh, clay in [('brows', brows, .37), ('eyelids_and_lips', creases, .28),
                             ('cornea', whites, .92), ('gaze', irises, .19)]:
        item = mesh.save(scene.folder, 'expression_' + name, None)
        item.update({'class':'dancer', 'clay':clay})
        entries.append(item)
    return entries
