"""Grounded, view-independent planting for measured ceremony aisles."""
import re

import numpy as np

from scene_detail import UP, source_id


GOLDEN = np.pi * (3 - np.sqrt(5))
TAU = 2 * np.pi


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _radial(angle):
    return np.stack((np.cos(angle), np.zeros_like(angle), np.sin(angle)), axis=-1)


class _Planting:
    """Batch identical topologies. Share vertices along folds, not between organs."""
    def __init__(self, rng):
        self.rng = rng
        self.points, self.faces = [], []
        self.count = 0

    def add(self, vertices, faces):
        n = vertices.shape[-2]
        points = vertices.reshape(-1, 3)
        offsets = np.arange(self.count, self.count + len(points), n, dtype=np.int32)
        self.faces.append((np.asarray(faces, np.int32) + offsets[:, None, None]).reshape(-1, 3))
        self.points.append(points)
        self.count += len(points)

    def emit(self, scene, key, note, kind='plant'):
        if self.count:
            scene.indexed('floral_' + key, np.concatenate(self.points), np.concatenate(self.faces), note, kind)

    def folded(self, rim, ridge, underside):
        # Radial triangulation around two midribs; even the smallest leaf has thickness.
        n = rim.shape[-2]
        a = np.arange(n)
        b = (a + 1) % n
        faces = np.vstack((np.column_stack((a, b, np.full(n, n))),
                           np.column_stack((b, a, np.full(n, n + 1)))))
        self.add(np.concatenate((rim, ridge[..., None, :], underside[..., None, :]), axis=-2), faces)

    def leaves(self, base, blade, wing, fold=.22):
        # Wing is a half-width vector. The offset rib gives a folded, pointed blade.
        rib = base + .41 * blade
        depth = _unit(np.cross(blade, wing)) * (fold * np.linalg.norm(wing, axis=-1, keepdims=True))
        self.folded(np.stack((base, rib - wing, base + blade, rib + wing), axis=-2),
                    rib + depth, rib - .45 * depth)

    def sweep(self, path, radius, side, sides=3):
        """Closed taper along a curve in a plane perpendicular to `side`."""
        steps = path.shape[-2]
        tangent = np.gradient(path, axis=-2)
        normal = _unit(np.cross(tangent, side[..., None, :]))
        a = np.arange(sides) * (TAU / sides)
        circle = side[..., None, None, :] * np.cos(a)[:, None] + normal[..., None, :] * np.sin(a)[:, None]
        rings = path[..., None, :] + radius[..., None, None] * circle
        grid = np.arange(steps * sides).reshape(steps, sides)
        i, j = grid[:-1].ravel(), np.roll(grid[:-1], -1, axis=1).ravel()
        caps = np.column_stack((np.zeros(sides - 2, int), np.arange(1, sides - 1), np.arange(2, sides)))
        faces = np.vstack((np.column_stack((i, j, j + sides)), np.column_stack((i, j + sides, i + sides)),
                           caps[:, ::-1], caps + grid[-1, 0]))
        self.add(rings.reshape(-1, steps * sides, 3), faces)

    def stems(self, base, tip, radius):
        v = tip - base
        side = _unit(np.cross(v, np.where(abs(v[..., 1:2]) > abs(v[..., :1]), [1., 0., 0.], UP)))
        self.sweep(np.stack(np.broadcast_arrays(base, tip), axis=-2), radius * np.array([1., .58]), side)

    def blooms(self, base, normal, radius, petals=5, double=False):
        """Scalloped outer corolla, cupped inner whorl on roses and raised receptacle."""
        n = len(base)
        radial = _unit(np.cross(normal, [1., 0., 0.]))
        lateral = np.cross(normal, radial)
        phase = self.rng.uniform(0, TAU, (n, 1))
        lift = self.rng.uniform(.29, .60, (n, 1, 1))
        for k in range(1 + int(double)):
            count = petals if not k else 3
            a = (phase + .57 * k + TAU / count * np.arange(count) + self.rng.uniform(-.08, .08, (n, count)))[..., None]
            spoke = np.cos(a) * radial[:, None] + np.sin(a) * lateral[:, None]
            scale = radius[:, None] * self.rng.uniform(.89, 1.1, (n, count, 1))
            up = normal[:, None] * scale
            wing = np.cross(normal[:, None], spoke) * scale * (.59 if not k else .39)
            run = scale * spoke * (1 - .52 * k) + up * (lift + .29 * k)
            root = base[:, None] + .05 * up * k
            mid = root + .52 * run
            lip = root + .88 * run + .09 * up
            rim = np.stack((root, mid - wing, lip - .61 * wing, root + run + .17 * up,
                            lip + .61 * wing, mid + wing), axis=-2)
            self.folded(rim, mid + .08 * up, mid - .13 * up)
        self.leaves(base - normal * .06 * radius, normal * (.72 * radius), radial * (.34 * radius), fold=1.)


def _bouquets(mesh, centres, fwd, right, span, height):
    """Low bank of clustered white heads with occasional taller roses and airy spires."""
    rng = mesh.rng
    n = len(centres)
    # Four staggered sprays around the cross section, facing out on both sides.
    u = np.repeat([-.76, -.25, .25, .76], 6)
    angle = np.tile(np.linspace(-1.47, 1.47, 6), 4) + rng.uniform(-.14, .14, (n, 24))
    along = span[:, None] * (u + rng.uniform(-.105, .105, (n, 24)))
    base = centres[:, None] + along[..., None] * fwd + .142 * np.sin(angle)[..., None] * right
    y = .066 + height[:, None] * (.94 - .24 * u**2) * np.cos(angle) + rng.uniform(-.024, .024, (n, 24))
    heads = base + UP * y[..., None]
    axis = np.sin(angle)[..., None] * right + np.cos(angle)[..., None] * UP + u[:, None] * .52 * fwd
    axis += rng.uniform(-.15, .15, axis.shape)
    # A second stratum breaks up the top silhouette above the denser florets.
    roses = (centres[:, None] + span[:, None, None] * np.array([-.64, .06, .64])[:, None] * fwd
             + rng.uniform(-.072, .072, (n, 3, 1)) * right + (height[:, None, None] + rng.uniform(.08, .21, (n, 3, 1))) * UP)
    mesh.blooms(heads.reshape(-1, 3), _unit(axis.reshape(-1, 3)), rng.uniform(.052, .079, (n * 24, 1)))
    mesh.blooms(roses.reshape(-1, 3), _unit(UP + rng.uniform(-.65, .65, (n * 3, 3))),
                rng.uniform(.039, .065, (n * 3, 1)), double=True)
    tips = np.concatenate((heads, roses), axis=1)
    feet = centres[:, None] + .40 * (tips - centres[:, None]) * [1, 0, 1]
    mesh.stems(feet, tips, .004)
    leaf = _radial(rng.uniform(0, TAU, (n, 27)))
    mesh.leaves(feet + .54 * (tips - feet), .114 * leaf + .046 * UP, .042 * np.cross(UP, leaf))

    # Slender branching spikes: open blooms below, progressively smaller buds at the tip.
    count = n * 3
    roots = np.repeat(centres, 3, axis=0) + rng.uniform(-.145, .145, (count, 1)) * fwd
    rise = rng.uniform(.40, .66, (count, 1)) * UP + rng.uniform(-.14, .14, (count, 3)) * [1, 0, 1]
    mesh.stems(roots, roots + rise, .004)
    t = np.linspace(.55, .996, 6)[None, :, None]
    ray = _radial(rng.uniform(0, TAU, (count, 1)) + GOLDEN * np.arange(6))
    branch = roots[:, None] + t * rise[:, None]
    tip = branch + (.113 - .101 * t) * ray + .032 * UP
    mesh.stems(branch, tip, .0024)
    mesh.leaves(branch, .066 * ray + .050 * UP, .017 * np.cross(ray, UP))
    mesh.blooms(tip[:, :2].reshape(-1, 3), _unit(ray[:, :2].reshape(-1, 3) + UP),
                rng.uniform(.018, .036, (count * 2, 1)), petals=4)
    buds = ray[:, 2:]
    size = np.linspace(.016, .007, 4)[:, None]
    mesh.leaves(tip[:, 2:], (buds + 2 * UP) * size, np.cross(buds, UP) * size, fold=.88)


def _borders(scene, aisle, local, near_side, rng):
    fwd, right = np.asarray(aisle['forward']), np.asarray(aisle['right'])
    origin = np.asarray(aisle['origin']) + UP * (aisle.get('runner_height', .04) - .006)
    start, end = aisle['start'], aisle['end']
    width = aisle['half_width']
    for sign, key in ((1, 'right'), (-1, 'left')):
        # Guest side: distinct arrangements with sight gaps. Near edge: almost
        # touching, with staggered seams and a shorter return.
        gap = sign != near_side
        n = max(1, round((end - start) / (.718 if gap else .598)))
        pitch = (end - start) / n
        along = start + (np.arange(n) + .5) * pitch
        candidates = local[(np.abs(local[:, 0] - sign * width) < .48) & (local[:, 1] > start) & (local[:, 1] < end)]
        lateral = width + .04
        if len(candidates):
            offset, centre = candidates[np.argmin(abs(candidates[:, 0] - sign * width))]
            lateral += np.clip((sign * offset - width) * .32, -.05, .05)
            along += np.clip(centre - along[np.argmin(abs(along - centre))], -.064, .064)
        along += rng.uniform(-.043, .043, n)
        span = rng.uniform(.219, .292, n)
        if gap:
            # Visible separation increases toward the front row, not at every seam.
            span *= np.linspace(1.12, .84, n)
        else:
            along[0] += .115
            span[0] -= .055
        centres = origin + along[:, None] * fwd + sign * (lateral + rng.uniform(-.024, .024, (n, 1))) * right
        mesh = _Planting(rng)
        _bouquets(mesh, centres, fwd, right, span, rng.uniform(.151, .234, n))
        mesh.emit(scene, key + '_border',
                  f'{n} sprays at {pitch:.2f} m mean pitch; {27*n} primary blooms and {3*n} flowering spikes. '
                  'Aisle and bed centres measured; individual flower positions and openings inferred.', 'flowers')


def _trunk(mesh, centre, height, radius, lean, fan):
    # Raised annular leaf scars cut the profile; tighter and more ragged near the crown.
    rng = mesh.rng
    n = int(np.clip(height / .21, 7, 12 if fan else 23))
    t = (np.arange(n)[:, None] + [0, .76]).reshape(-1) / n
    t = np.append(t, 1.)
    path = centre + t[:, None] * UP * height - (1 - t[:, None]**1.65) * lean
    r = radius * (1 - .17 * t + .18 * np.exp(-18 * t) + .24 * t**5)
    r[1::2] *= rng.uniform(1.035, 1.105, n)
    mesh.sweep(path, r, _unit(np.cross(UP, lean)), sides=6 if fan else 8)
    if not fan:
        a = np.arange(40)
        radial = _radial(GOLDEN * a)
        h = 1 - np.linspace(.05, min(1.8, .39 * height), len(a))[:, None] / height
        foot = centre + h * UP * height - (1 - h**1.65) * lean
        mesh.leaves(foot, radius * (1.63 * radial + rng.uniform(.62, 1.73, (len(a), 1)) * UP),
                    radius * .64 * np.cross(UP, radial), fold=.53)
    return path[-1]


def _feathers(mesh, crown, reach):
    """Pinnate crown: articulated rachises and paired, hanging pinnae."""
    rng = mesh.rng
    n, pairs = 13, 13
    out = _radial(np.arange(n) * GOLDEN + rng.uniform(0, TAU))
    side = np.cross(UP, out)
    length = reach * rng.uniform(.80, 1.09, (n, 1, 1))
    slope = np.linspace(.12, 1.19, n)[:, None, None] + rng.uniform(-.09, .09, (n, 1, 1))
    t = np.linspace(0, 1, 7)[None, :, None]
    path = crown + length * (out[:, None] * t * (1.04 - .36 * slope) + UP * t * (slope + .78 - 1.23 * t))
    mesh.sweep(path, length[..., 0] * np.linspace(.019, .003, 7), side)
    # Interpolate on the actual polyline, not a nearby analytical curve.
    u = np.linspace(.155, .99, pairs) + rng.uniform(-.011, .009, (n, pairs))
    s = u * (path.shape[1] - 1)
    i = s.astype(int)
    row = np.arange(n)[:, None]
    node = path[row, i] + (s - i)[..., None] * (path[row, i + 1] - path[row, i])
    arc = np.sin(u * np.pi)[..., None] ** .58
    for sign in (-1, 1):
        droop = rng.uniform(.14, .28, (n, pairs, 1))
        blade = length * ((.053 + .124 * arc) * side[:, None] * sign + .10 * out[:, None] - droop * arc * UP)
        wing = length * (.012 + .025 * arc) * _unit(path[row, i + 1] - path[row, i])
        mesh.leaves(node, blade, wing, fold=.51)


def _fans(mesh, crown, reach):
    """Costapalmate leaves: radial petioles ending in pleated, split fans."""
    rng = mesh.rng
    n = 12
    radial = _radial(np.arange(n) * GOLDEN + rng.uniform(0, TAU))
    side = np.cross(UP, radial)
    tilt = np.linspace(-.28, 1.44, n)[:, None]
    ray = np.cos(tilt) * radial + np.sin(tilt) * UP
    length = rng.uniform(.77, 1.04, (n, 1)) * reach
    node = crown + length * (.51 * ray + .09 * UP)
    mesh.stems(crown, node, length * .021)
    a = np.linspace(-1.22, 1.22, 15)[:, None]
    forward = _unit(ray + .59 * UP)[:, None]
    lobe = forward * np.cos(a) + side[:, None] * np.sin(a)
    wing = side[:, None] * np.cos(a) - forward * np.sin(a)
    span = length[:, None] * rng.uniform(.45, .60, (n, 15, 1))
    root = np.broadcast_to(node[:, None], lobe.shape)
    mesh.leaves(root, span * lobe, span * .112 * wing, fold=.47)


def _palms(scene, palms, rng):
    mesh = _Planting(rng)
    counts = [0, 0]
    for centre, size, fan, bed in palms:
        number = max(1, round(size[0] / 2.55)) if bed else 1
        for i in range(number):
            x = size[0] * ((i + .5) / number - .5)
            base = np.array([centre[0] + x, 0., centre[2] + rng.uniform(-.31, .31) * (number > 1)])
            top = (centre[1] + .5 * size[1]) * (rng.uniform(.83, 1.04) if bed else 1.)
            reach = min((size[0] / number + size[2]) * .25, (.39 if fan else .32) * top)
            lean = _radial(rng.uniform(0, TAU)) * top * rng.uniform(.012, .048)
            radius = np.clip(top * (.031 if fan else .021), .078, .212)
            crown = _trunk(mesh, base, top - (.99 if fan else .78) * reach, radius, lean, fan)
            (_fans if fan else _feathers)(mesh, crown, reach)
            counts[int(fan)] += 1
    mesh.emit(scene, 'palms', f'{counts[0]} ringed palms with 13 fronds and 26 pinnae per frond; '
              f'{counts[1]} fan palms with 12 split fans each. Crown heights and spans follow measured bounds; '
              'obscured trunks continued to ground.')


def _hedges(scene, hedges, rng):
    mesh = _Planting(rng)
    for centre, size in hedges:
        # A staggered double row of rooted shrubs; avoid treating the entire depth
        # of a noisy mask as the hedge thickness.
        width = size[0]
        n = max(2, round(width / .34))
        height = centre[1] + .42 * size[1]
        base = np.tile(centre, (2 * n, 1))
        base[:, 0] += np.linspace(-.5, .5, 2*n) * width
        base[:, 1] = 0
        base[:, 2] += np.tile([-.19, .19], n)
        trunk = base + UP * height * .71
        mesh.stems(base, trunk, .035)
        rays = _radial(np.arange(8) * GOLDEN + rng.uniform(0, TAU, (2*n, 1)))
        foot = trunk[:, None] - rng.uniform(.0, .44, (2*n, 8, 1)) * UP
        tip = trunk[:, None] + rays * rng.uniform(.11, .29, (2*n, 8, 1)) + UP * rng.uniform(.05, .28, (2*n, 8, 1)) * height
        mesh.stems(foot, tip, .013)
        t = np.linspace(.27, 1., 5)[:, None]
        node = foot[:, :, None] + t * (tip - foot)[:, :, None]
        leaf = _radial(np.arange(5) * GOLDEN + rng.uniform(0, TAU, (2*n, 8, 1)))
        mesh.leaves(node, .162 * leaf + .099 * UP, .062 * np.cross(UP, leaf), fold=.39)
    mesh.emit(scene, 'hedging', 'Clipped shrub rows fitted to the measured hedge spans, with woody branches and individual leaves.')


def enrich(scene, job, survey):
    """Replace only identified border and planting models in a measured floral aisle."""
    aisle = survey.get('layout', {}).get('aisle')
    if not aisle or aisle['end'] <= aisle['start'] or aisle['half_width'] <= 0:
        return
    flowers, foreground, palms, hedges = [], [], [], []
    names, seen = set(), set()
    basis = np.column_stack((aisle['right'], aisle['forward']))
    origin = np.asarray(aisle['origin'])

    def border(words, centre):
        if not words & {'flower', 'flowers', 'floral', 'blossoms'} or not words & {'aisle', 'cluster', 'border', 'bed', 'foreground'}:
            return False
        lateral, along = (centre - origin) @ basis
        if abs(centre[1] - origin[1]) > 1.1 or not aisle['start'] - 1 < along < aisle['end'] + 1:
            return False
        if abs(lateral) > aisle['half_width'] + 1.2 and not words & {'aisle', 'border'}:
            return False
        flowers.append((lateral, along))
        if 'foreground' in words:
            foreground.append(lateral)
        return True
    for model in job.get('models', []):
        key = source_id(model)
        words = set(re.findall('[a-z]+', key.lower()))
        if 'bounds' not in model or words & {'arch', 'wall', 'platform', 'backdrop', 'pot', 'planter', 'vase', 'held'}:
            continue
        low, high = np.asarray(model['bounds'])
        centre = ((low + high) * .5 - scene.origin) @ scene.axes
        size = (high - low) @ abs(scene.axes)
        if words & {'palm', 'palms'} and centre[1] + .5 * size[1] > 1.5 and min(size[0], size[2]) > .5:
            if key not in seen:
                palms.append((centre, size, bool(words & {'fan', 'silver'}), bool(words & {'bed', 'palms'})))
        elif words & {'shrub', 'hedge'} and centre[1] > 0 and size[0] > .6:
            if key not in seen:
                hedges.append((centre, size))
        elif not border(words, centre):
            continue
        seen.add(key)
        names.add(model['name'])
    if not flowers:
        for obj in survey.get('objects', []):
            if obj.get('centre_ground_m') is not None:
                border(set(re.findall('[a-z]+', (obj['id'] + ' ' + obj['label']).lower())), obj['centre_ground_m'])
    local = np.asarray(flowers)
    if not flowers or not np.any(abs(abs(local[:, 0]) - aisle['half_width']) < .48):
        return
    near_side = 1 if foreground and np.median(foreground) > 0 else -1
    rng = np.random.default_rng(981)
    _borders(scene, aisle, local, near_side, rng)
    # Continue the same botanical vocabulary where the boundary disappears
    # behind the original camera. Record inferred planting separately.
    extra = []
    rear = aisle.get('garden_return')
    if rear is not None and len(palms) >= 4:
        r, f = basis.T
        for x, z, height, reach, fan in [
                (-11, rear-1, 5.8, 2.2, True), (-6.2, rear+1.1, 8.4, 2.38, False),
                (-4, rear+.6, 4.2, 1.62, True), (-1.8, rear+3, 6.8, 1.9, False),
                (1.5, rear+1, 4.1, 1.72, True), (8, rear+2, 7.2, 2.3, False),
                (-12, 8, 6.1, 1.8, True), (-14, 2, 7.6, 2.3, False),
                (-14, -5, 6.4, 2.2, False), (-12, -9, 4.5, 1.6, True),
                (-10, aisle['start']-11, 8.2, 2.4, False), (-6, aisle['start']-11, 5., 2., True),
                (-2.8, aisle['start']-13, 6.8, 2., False)]:
            extra.append((origin + x*r + z*f + UP*height*.5,
                          np.array([reach*2,height,reach*2]),fan,False))
        for z in (rear-1.3, aisle['start']-10.6):
            for x in (-10., -7.25, -4.5, -1.75):
                hedges.append((origin+x*r+z*f+UP*.59, np.array([2.82, 1.18, .64])))
        aisle['inferred_palms'] = len(extra)
    _palms(scene, palms+extra, rng)
    _hedges(scene, hedges, rng)
    if extra:
        for piece in scene.details:
            if piece['name'] in {'detail_floral_palms', 'detail_floral_hedging'}:
                piece['assumption'] += ' Rear and garden-side plantings are inferred continuations of the observed species.'
    scene.replace.update(names)
