"""Continue a measured shopping street in the curb's frame (+x shop, -z down street).

The truncated, often overlapping depth boxes of the distant cars and trees are
station observations, not usable object dimensions. Keep the measured modules
and report extrapolation separately from visible, retained geometry.
"""
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np

from scene_detail import Solid, UP, basis, read_json, unit


def _vertices(scene, mesh, first_box=False):
    # Only read Scene.emit's xyz PLY. The first solid in a façade is its core;
    # do not load all the individual brick courses or triangle indices.
    with open(mesh['ply'], 'rb') as f:
        for line in f:
            if line.startswith(b'element vertex '):
                n = int(line.split()[-1])
            if line.strip() == b'end_header':
                break
        v = np.fromfile(f, '<f4', 3 * (24 if first_box else n)).reshape(-1, 3)
    return (v - scene.origin) @ scene.axes


def _loft(solid, rings, loop=False):
    """Perimeters wind counterclockwise viewed from the last station."""
    rings = np.asarray(rings)
    n = rings.shape[1]
    if loop:
        rings = np.concatenate((rings, rings[:1]))
    else:
        # Quadrangulate the two convex, even-sided end caps without pole slivers.
        i = np.arange(1, n - 2, 2)
        cap = np.stack((i * 0, i, i + 1, i + 2), axis=1)
        solid.quads.extend((rings[0, cap[:, ::-1]], rings[-1, cap]))
    shifted = np.roll(rings, -1, axis=1)
    solid.quads.append(np.stack((rings[:-1], shifted[:-1], shifted[1:], rings[1:]), axis=2).reshape(-1, 4, 3))


def _rod(solid, a, b, r, end=None, sides=6):
    a, b = np.asarray(a), np.asarray(b)
    axis = unit(b - a)
    u = unit(np.cross(axis, UP if abs(axis[1]) < .9 else [1, 0, 0]))
    angle = np.arange(sides)[:, None] * (2 * np.pi / sides)
    ring = u * np.cos(angle) + np.cross(axis, u) * np.sin(angle)
    _loft(solid, (a + ring * r, b + ring * (r if end is None else end)))


def _wheel(solid, sign, z, close):
    # Outside bead, rounded tread shoulders, inset alloy lip and recessed disc.
    n = 24 if close else 14
    a = np.arange(n) * (2 * np.pi / n)
    circle = np.column_stack((np.zeros(n), np.cos(a), np.sin(a) * sign))
    def spin(profile):
        _loft(solid, [[sign * x, .321, z] + circle * r for x, r in profile], loop=True)
    spin([(.686, .282), (.705, .321), (.866, .321), (.898, .297),
          (.902, .245), (.888, .214), (.689, .214)])
    spin([(.727, .214), (.895, .214), (.895, .196), (.868, .189), (.727, .189)])
    _rod(solid, (.63 * sign, .321, z), (.745 * sign, .321, z), .186, sides=n)
    _rod(solid, (.745 * sign, .321, z), (.9 * sign, .321, z), .063, sides=12)
    for angle in np.arange(5) * (2 * np.pi / 5):
        _rod(solid, (.885 * sign, .321 + .05 * np.cos(angle), z + .05 * np.sin(angle)),
             (.873 * sign, .321 + .201 * np.cos(angle + .18), z + .201 * np.sin(angle + .18)),
             .027, .019, sides=4)


def _car(solid, x, station, hatch, close):
    """Wheel-arch cutouts are part of the body section, not painted disks."""
    car = Solid()
    rear = 2.045 if hatch else 2.255
    # station, half beam, crown of shoulder, height of underside
    sections = [(-2.235, .68, .667, .284), (-2.19, .797, .747, .204), (-2.034, .873, .817, .156)]
    for axle in (-1.34, 1.34):
        sections.append((axle - .405, .896, .88, .154))
        for t in np.linspace(-np.pi / 2, np.pi / 2, 11 if close else 7):
            sections.append((axle + .383 * np.sin(t), .91, .905 + .015 * np.sign(axle), .315 + .383 * np.cos(t)))
        sections.append((axle + .405, .896, .925, .154))
        if axle < 0:
            sections.append((0, .903, .91, .149))
    sections.extend([(rear - .138, .867, .926, .182), (rear - .04, .812, .906, .214), (rear, .73, .859, .264)])
    rings = []
    for z, w, h, low in sections:
        side = [(w - .079, low), (w - .024, low + .031), (w, low + .39 * (h - low)),
                (w - .006, h - .074), (w - .057, h - .006), (.53 * w, h + .018)]
        rings.append([(u, y, z) for u, y in side] + [(-u, y, z) for u, y in reversed(side)])
    _loft(car, rings)
    car.box(-.64, .64, .187, .71, -1.74, 1.74)
    # One continuous glazed cabin with a curved roof, raked windshield and
    # distinct rear-quarter geometry for a hatch versus a three-box sedan.
    roof = 1.534 if hatch else 1.454
    tail = 1.853 if hatch else 1.686
    cabin = [(-1.126, .963, .744), (-.913, 1.127, .746), (-.402, roof - .056, .661),
             (-.226, roof - .012, .657), (.47, roof, .655),
             (1.22 if hatch else .89, roof - .035, .664),
             (1.56 if hatch else 1.163, roof - .112, .709), (tail, .978, .783)]
    rings = []
    for z, h, w in cabin:
        side = [(.815, .856), (.81, .924), (w + .012, h - .027), (w - .031, h), (.39, h + .019)]
        rings.append([(u, y, z) for u, y in side] + [(-u, y, z) for u, y in reversed(side)])
    _loft(car, rings)
    for s in (-1, 1):
        for axle in (-1.34, 1.34):
            _wheel(car, s, axle, close)
        belt = [(s * (w + .012), h - .026, z) for z, h, w in cabin]
        for a, b in zip(belt, belt[1:]):
            _rod(car, a, b, .024)
        _rod(car, (s * .81, .931, -1.08), (s * .81, .945, tail), .017)
        for z, h, w in (cabin[1], (.162, roof, .657), cabin[-3]):
            _rod(car, (s * .812, .929, z - .055), (s * (w + .012), h - .025, z), .039)
        # Sail mount and tapered mirror housing.
        _rod(car, (s * .795, 1.019, -.8), (s * .953, 1.061, -.747), .032)
        _rod(car, (s * .919, 1.075, -.743), (s * 1.045, 1.089, -.747), .08, .051, 10)
        _rod(car, (s * .891, .209, -.951), (s * .891, .209, .951), .026)
        for z in (-.022, .897):
            _rod(car, (s * .896, .778, z - .134), (s * .896, .778, z), .019)
        if close:
            # Roll the stamped fender lip around each open arch.
            t = np.linspace(-np.pi / 2, np.pi / 2, 11)
            for axle in (-1.34, 1.34):
                edge = np.column_stack((np.full(len(t), s * .891), .345 + .383 * np.cos(t),
                                        axle + .383 * np.sin(t)))
                for p, q in zip(edge, edge[1:]):
                    _rod(car, p, q, .014, sides=4)
            for z in (-.914, .11, .958):
                _rod(car, (s * .886, .227, z), (s * .903, .492, z), .006, sides=4)
                _rod(car, (s * .903, .492, z), (s * .889, .856, z), .006, sides=4)
        # Wrapped light clusters at each corner.
        _rod(car, (s * .482, .614, -2.237), (s * .815, .67, -2.162), .053, .063, 8)
        _rod(car, (s * .439, .716, rear), (s * .787, .735, rear - .019), .066, .088, 8)
    for z, h, w in (cabin[2], cabin[-3]):
        _rod(car, (-w, h, z), (w, h, z), .026)
    for h in (.356, .403, .45, .497, .544):
        car.box(-.443, .443, h, h + .019, -2.251, -2.234)
    car.box(-.258, .258, .496, .638, rear, rear + .024)
    car.box(-.672, .672, .284, .336, rear, rear + .034)
    solid.quads.append(np.concatenate(car.quads) + [x, .002, station])


def _spray(solid, base, angle, lift):
    """A terminal twig with paired, folded blades against the sky."""
    direction = unit(np.array([np.cos(angle), lift, np.sin(angle)]))
    side = unit(np.cross(UP, direction))
    _rod(solid, base, base + direction * .746, .009, .003, 4)
    for d in (.518, .621, .741):
        for sign in (-1, 1):
            root = base + d * direction
            length = unit(direction + side * sign + (d - .645) * UP)
            across = unit(np.cross(UP, length))
            vein = np.cross(length, across)
            edge = np.array([across * .034, vein * .006, across * -.034, vein * -.004])
            _loft(solid, (root + edge * .09, root + .056 * length + edge,
                          root + .133 * length + edge * .11 - vein * .021))


def _tree(row, x, z, height, index, wall):
    """Forked trunk and interlocking irregular leaf clusters, not a sphere."""
    solid = Solid()
    rng = np.random.default_rng(835 + index)
    foot = np.array([x, .002, z])
    first = foot + [-.043, 1.03, .032]
    fork = foot + [-.102, 1.94, -.027]
    _rod(solid, foot, first, .112, .077, 10)
    _rod(solid, first - .018 * UP, fork, .079, .063, 10)
    for i in range(6):
        a = i * (np.pi / 3) + rng.uniform(-.35, .35)
        base = fork - UP * (.18 * (i % 3))
        elbow = base + [.315 * np.cos(a), .62 + i * .083, .393 * np.sin(a)]
        _rod(solid, base, elbow, .046, .032)
        for j, turn in enumerate((-.44, .38, 0)):
            t = a + turn
            reach = .34 if j == 2 else rng.uniform(.76, 1.043)
            y = height - (.85 if j == 2 else rng.uniform(1.76, 2.46))
            tip = foot + [-.19 + reach * np.cos(t), y, reach * np.sin(t)]
            _rod(solid, elbow, tip, .033, .012)
            if z > -15:
                for turn in (-.5, .5):
                    _spray(solid, tip, t + turn, rng.uniform(-.68, .78))
            if z > -14:
                # Near a reverse camera a solid crown reads as a rock. A
                # whorl of branching stems and folded leaves gives real
                # openings through to the sky even in silhouette.
                for k in range(13):
                    phi = k*2.39996 + t
                    dy = rng.uniform(-.46, .58)
                    twig = tip + np.array([.29*np.cos(phi),dy,.29*np.sin(phi)])
                    _rod(solid,tip,twig,.012,.006,4)
                    _spray(solid,twig,phi,rng.uniform(-.88,1.07))
                continue
            for k in range(2):
                centre = tip + (rng.uniform(-.283, .283, 3) if k else 0)
                size = np.array([.524, .836, .63]) * rng.uniform(.78, 1.17) * (1 if not k else .72)
                rings = []
                for dy, radius in ((-.96, .255), (-.46, .83), (.041, 1), (.554, .807), (.969, .253)):
                    angle = np.arange(8) * (-np.pi / 4) + dy * .22
                    r = radius * rng.uniform(.77, 1.23, 8) if abs(dy) < .9 else radius
                    rings.append(centre + size * np.column_stack((r * np.cos(angle), np.full(8, dy), r * np.sin(angle))))
                _loft(solid, rings)
    # Street trees are pruned on the shop side. Preserve rounded silhouettes
    # without clipping canopy vertices against the wall or deforming the bole.
    crown = np.concatenate(solid.quads)
    dx = crown[:, :, 0] - (x + .125)
    clearance = wall - x - .215
    if dx.max() > clearance:
        crown[:, :, 0] -= np.maximum(0, dx) * (1 - clearance / dx.max())
    row.quads.append(crown)


def _paving(solid, curb, wall, corner, pier_bounds, end, start, pitch, phase, pits, road):
    """Split actual slab footprints around the tree wells and stepped building."""
    pier_x, far_pier, pier = pier_bounds
    brim = curb - .156
    gutter = brim - .326
    far = brim - road
    z0 = phase + np.floor((start - phase) / pitch) * pitch
    for a in np.arange(z0, end, pitch):
        b = a + pitch
        # The existing uninterrupted ground is the datum: road surfaces cannot
        # be recessed below it. A crowned curb and gutter provide the relief.
        profile = [(brim, .001), (curb, .001), (curb, .043), (brim + .023, .055),
                   (brim + .007, .049), (brim, .034)]
        _loft(solid, [[(x, y, z) for x, y in profile] for z in (a + .004, b - .004)])
        solid.box(gutter, brim, 0, .003, a + .004, b - .004)
        solid.box(far - .155, far, 0, .055, a + .004, b - .004)
        solid.box(far - 2.65, far - .155, 0, .028, a + .004, b - .004)
        a, b = a + .004, b - .004
        stops = [a, b]
        for x, z, w in pits:
            stops.extend(v for v in (z - .484, z + .484) if a < v < b)
        stops.extend(v for v in (corner, pier) if a < v < b)
        cuts = sorted(stops)
        for z0, z1 in zip(cuts, cuts[1:]):
            mid = (z0 + z1) * .5
            right = wall - .049 if mid < corner else pier_x
            if mid < corner:
                # Narrow raised cement edging, with the actual open longitudinal
                # joint between it and the main slab, seen in the later views.
                solid.box(wall - .041, wall - .006, 0, .017, z0, z1)
            if mid > pier:
                right = far_pier
            left = curb
            for x, z, w in pits:
                if abs(mid - z) < .484:
                    solid.box(left, x - w, 0, .004, z0, z1)
                    left = x + w
            for cut in np.arange(wall - .006, right - .01, pitch):
                solid.box(left, cut, 0, .004, z0, z1)
                left = cut + .008
            solid.box(left, right, 0, .004, z0, z1)
    for x, z, w in pits:
        solid.box(x - w, x + w, 0, .002, z - .484, z + .484)
        for s in (-1, 1):
            u = x + s * (w - .022)
            solid.box(u - .022, u + .022, .002, .023, z - .484, z + .484)
            v = z + s * .463
            solid.box(x - w + .044, x + w - .044, .002, .023, v - .021, v + .021)
        for dz in np.arange(-.405, .425, .057):
            gap = np.sqrt(max(0., .164**2 - dz**2))
            solid.box(x - w + .044, x - gap, .002, .014, z + dz, z + dz + .026)
            solid.box(x + gap, x + w - .044, .002, .014, z + dz, z + dz + .026)
    for a in np.arange(phase - np.ceil((phase - start) / (4 * pitch)) * 4 * pitch, end, 4 * pitch):
        for l, r in ((far, far + .33), (far + .33, brim - 2.47), (brim - 2.47, gutter)):
            solid.box(l + .007, r - .007, 0, .002, a + .007, a + 4 * pitch - .007)


def _trim(solid, wall, a, b, low, high):
    """Metal glazing beads, projecting transom cap and hemmed drip sill."""
    for z in (a, b - .018):
        solid.box(wall + .018, wall + .045, low, high, z, z + .018)
    transom = high - .237 * (high - low)
    solid.box(wall - .023, wall + .045, transom, transom + .057, a, b)
    solid.box(wall - .036, wall - .023, transom + .011, transom + .046, a, b)
    solid.box(wall - .042, wall, low - .032, low, a, b)
    solid.box(wall - .048, wall - .042, low - .046, low, a, b)
    solid.box(wall - .023, wall, high - .034, high, a, b)


def _frontage(solid, wall, start, stop, pitch, bottom, height, upper=False, entry=None):
    """Recesses are gaps in the masonry, not windows pasted onto a flat wall."""
    count = max(1, round((stop - start) / pitch))
    cuts = np.linspace(start, stop, count + 1)
    for a, b in zip(cuts, cuts[1:]):
        door = entry is not None and a <= entry < b
        sill = .046 if door else bottom
        left, right = a + .124, b - .124
        head = height - .168
        solid.box(wall, wall + .215, 0, sill, left, right)
        solid.box(wall, wall + .215, head, height, left, right)
        for l, r in ((a, left), (right, b)):
            solid.box(wall, wall + .215, 0, height, l, r)
            solid.box(wall - .032, wall, 0, bottom, l, r)
            solid.box(wall - .045, wall, head - .082, head + .012, l, r)
        solid.box(wall + .045, wall + .067, sill, head, left, right)
        for z in (left, right - .042):
            solid.box(wall - .014, wall + .045, sill, head, z, z + .042)
        _trim(solid, wall, left + .042, right - .042, sill, head)
        if door:
            mid = (left + right) * .5
            solid.box(wall - .013, wall + .045, sill, head, mid - .041, mid + .041)
            for z in (mid - .114, mid + .114):
                _rod(solid, (wall - .044, .816, z), (wall - .044, 1.242, z), .014)
                for y in (.838, 1.22):
                    _rod(solid, (wall - .044, y, z), (wall + .045, y, z), .012)
        else:
            solid.box(wall, wall + .045, sill, sill + .061, left + .042, right - .042)
            for y in np.arange(.01, sill - .025, .17):
                solid.box(wall - .009, wall, y, min(y + .162, sill - .01), left + .005, right - .005)
        if upper:
            # A second, set-back row with thick jambs and deep stone heads.
            u, v = a + .46, b - .46
            base, top = height + .73, height + 2.516
            solid.box(wall, wall + .38, height, base, a, b)
            solid.box(wall, wall + .38, top, height + 3.12, a, b)
            solid.box(wall, wall + .38, base, top, a, u)
            solid.box(wall, wall + .38, base, top, v, b)
            solid.box(wall + .147, wall + .17, base, top, u, v)
            solid.box(wall - .09, wall + .147, base - .086, base, u - .078, v + .078)
            solid.box(wall - .038, wall, top, top + .168, u - .111, v + .111)
            mid = (u + v) * .5
            solid.box(wall + .072, wall + .147, base, top, mid - .042, mid + .042)
            solid.box(wall + .092, wall + .147, top - .613, top - .561, u, v)
            for z in (u, v - .052):
                solid.box(wall + .083, wall + .147, base, top, z, z + .052)
            # Cut stone surrounds with flush recessed joints on the outer piers.
            for y in np.arange(base, top, .256):
                for l, r in ((a + .006, u), (v, b - .006)):
                    solid.box(wall - .021, wall, y + .005, min(top, y + .249), l, r)
            solid.box(wall - .072, wall, top + .168, top + .221, u - .133, v + .133)
    for y in ((height, height + 3.12) if upper else (height,)):
        solid.box(wall - .078, wall, y - .161, y - .058, start, stop)
        solid.box(wall - .12, wall, y - .058, y, start, stop)


def _awning(solid, low, high):
    x, y, a = low
    wall, top, b = high
    fall = top - y - .146
    solid.box(x, wall, top - .034, top, a, b)
    roof = solid.quads[-1]
    roof[:, :, 1] -= (wall - roof[:, :, 0]) * fall / (wall - x)
    solid.box(x, x + .024, y, y + .114, a, b)
    solid.box(x - .009, x, y + .014, y + .035, a, b)
    _rod(solid, (x + .027, y + .108, a), (x + .027, y + .108, b), .021, sides=10)
    for z in np.linspace(a + .021, b - .021, 4):
        _rod(solid, (x + .024, y + .111, z), (wall, top - .044, z), .017)
        _rod(solid, (x + .024, y + .111, z), (wall, y + .111, z), .012)
        solid.box(wall - .032, wall, y + .067, top, z - .02, z + .02)


def _objects(scene, survey):
    manifest = scene.root / 'raw/scene_detail.json'
    if manifest.is_file():
        for key, item in read_json(manifest).get('evidence', {}).items():
            yield key.lower().replace('_', ' '), item
    for item in (survey or {}).get('objects', ()):
        yield f"{item['id']} {item.get('label', '')}".lower().replace('_', ' '), item


def _parked(objects, axes, curb, wall):
    """Reject glazing reflections and merge repeat detections of the same rear."""
    found = []
    for words, item in objects:
        description = item.get('description', '').lower()
        if not re.search(r'\b(cars?|vehicles?|sedans?|hatchbacks?)\b', words):
            continue
        if not ('park' in words + description or 'curb' in words):
            continue
        if re.search(r'\b(reflection|reflected|mirror image|storefront|shop window)\b', words + ' ' + description):
            continue
        if item.get('centre_ground_m') is None:
            continue
        x, y, z = np.asarray(item['centre_ground_m']) @ axes
        # Distant masks may end just inside the sidewalk, but not at the glass.
        if curb - 4.7 < x < curb + min(.5, (wall - curb) * .32) and -.2 < y < 2.3:
            found.append((z, item))
    distinct = []
    for z, item in sorted(found, key=lambda pair: pair[0]):
        if not distinct or z - distinct[-1][0] > 1.7:
            distinct.append((z, item))
        elif item.get('extent_ground_m') is not None:
            distinct[-1] = z, item  # prefer the measured surface to the broad inventory box
    return [item for _, item in distinct]


def _fittings(scene, meshes, objects, axes, wall, solid):
    # Anchor both tiny wall fittings to the existing plinth, but use the
    # multi-view close-ups for their proportions instead of a square proxy.
    fittings = []
    for words, item in objects:
        if (re.search(r'\b(fitting|sill block)\b', words) and item.get('centre_ground_m') is not None
                and item.get('extent_ground_m') is not None):
            fittings.append((np.asarray(item['centre_ground_m']) @ axes, np.asarray(item['extent_ground_m'])))
    if not fittings:
        return
    for mesh in meshes:
        if not mesh['name'].endswith('_fitting'):
            continue
        points = _vertices(scene, mesh) @ axes
        x, y, z = (points.min(0) + points.max(0)) * .5
        matches = [e for p, e in fittings if np.linalg.norm(p - [x, y, z]) < .165]
        if not matches or abs(x - wall) > .135:
            continue
        size = np.median(matches, axis=0)
        width = np.clip(size @ abs(axes[:, 2]), .031, .11)
        depth = np.clip(size @ abs(axes[:, 0]), .014, .072)
        h = np.clip(size[1], .052, .17)
        a, b = z - width / 2, z + width / 2
        low, high = y - h / 2, y + h / 2
        back = wall - .006
        front = back - depth
        solid.box(front + .005, back, low, high, a, b)
        solid.box(front, front + .005, low + .004, high - .004, a + .003, b - .003)
        solid.box(front - .004, back, high, high + .004, a - .003, b + .003)
        for at in (low + .012, high - .012):
            _rod(solid, (front - .002, at, z), (front, at, z), .003, sides=8)
        scene.replace.add(mesh['name'])


def _stations(anchors, axes, low, high, nominal):
    """Recover a repeat interval even when the middle detection overlaps its neighbour."""
    points = sorted(float(np.asarray(o['centre_ground_m']) @ axes[:, 2]) for o in anchors
                    if o.get('centre_ground_m') is not None)
    if not points:
        return None, nominal
    span = points[-1] - points[0]
    step = span / max(1, round(span / nominal))
    return points[-1], step if low <= step <= high else nominal


def _movement(scene, job, axes):
    """Reserve the swept foreground and the actual camera track, in street xz."""
    bounds = []
    for actor in job.get('animated', ()):
        path = actor.get('vertices')
        if not path or not Path(path).is_file():
            continue
        v = np.load(path, mmap_mode='r')
        points = v[::max(1, len(v) // 12)].reshape(-1, 3)
        xz = (points - scene.origin) @ (scene.axes @ axes[:, [0, 2]])
        bounds.append((xz.min(0) - .18, xz.max(0) + .18))
    for take in job.get('takes', ()):
        if take.get('path'):
            cameras = np.asarray(take['path'])[:, :3, 3]
            xz = (cameras - scene.origin) @ (scene.axes @ axes[:, [0, 2]])
            bounds.append((xz.min(0) - .29, xz.max(0) + .29))
    return bounds


def enrich(scene, job, survey):
    meshes = [m for m in job.get('meshes', ()) if m['name'].startswith('detail_')]
    def one(suffix):
        return next((m for m in meshes if m['name'].endswith(suffix)), None)

    edge, paving, plinth = one('_edge'), one('_pavement'), one('_plinth_and_sill')
    panes = [m for m in meshes if re.search(r'_bay_\d+$', m['name'])]
    if not edge or not plinth or not panes:
        return
    # Base street() always emits a closed curb box and aligned window bays.
    # Recover its exact axes, including the possible lateral reflection.
    v = _vertices(scene, edge, True)
    along = np.linalg.svd(v - v.mean(0), full_matrices=False)[2][0]
    if abs(along[2]) < .64:
        return
    axes = basis(along * np.sign(along[2]))
    first = _vertices(scene, panes[0], True)
    if (first.mean(0) - v.mean(0)) @ axes[:, 0] < 0:
        axes[:, 0] *= -1

    def bounds(m, core=False):
        p = _vertices(scene, m, core) @ axes
        return p.min(0), p.max(0)

    curb = (v @ axes)[:, 0].max()
    base, cap = bounds(plinth, True)
    wall, corner = base[0], cap[2]
    windows = [bounds(m) for m in panes]
    bottom, height = windows[0][0][1], windows[0][1][1]
    pitch = float(np.median([hi[2] - lo[2] for lo, hi in windows]) + .07)
    if not (1.15 < wall - curb < 8 and 1.25 < pitch < 5 and 2.2 < height < 6 and bottom < height - 1.1):
        return

    objects = list(_objects(scene, survey))
    cars = _parked(objects, axes, curb, wall)
    trees = [o for words, o in objects if re.search(r'\btrees?\b', words)]
    trunks = [m for m in meshes if m['name'].endswith('_trunk')]
    if not (cars or trees or trunks or re.search(r'curb|kerb|street', edge['name'])):
        return

    def emit(part, solid, note, kind='built', transform=axes):
        scene.emit(SimpleNamespace(key='street', colour=None), part, solid, note,
                   axes=transform, kind=kind, replaces=False)

    # Honour the measured joints and carry the same phase past both ends of
    # the observed pavement. The outer seam steps back twice around the pier.
    spacing, phase = 1.35, corner
    if paving:
        slabs = (_vertices(scene, paving) @ axes).reshape(-1, 24, 3)
        starts = np.sort(slabs[abs(slabs[:, :, 0].min(1) - curb) < .01, :, 2].min(1))
        if len(starts):
            phase = starts[-1] - .004
            widths = np.diff(starts)
            widths = widths[(widths > .4) & (widths < 3.)]
            if len(widths):
                spacing = float(np.median(widths))
    seams = [np.asarray(o['centre_ground_m']) @ axes[:, 2] for words, o in objects
             if 'transverse' in words and o.get('centre_ground_m') is not None]
    if seams:
        # Repeated sightings of the same transverse seam should not create
        # multiple close parallel grooves in the foreground.
        residuals = (np.asarray(seams) - phase + spacing / 2) % spacing - spacing / 2
        phase += float(np.median(residuals))
    pier = one('_pier')
    if pier:
        lower, upper = bounds(pier, True)
        pier_bounds = lower[0] - .006, upper[0], upper[2] + .006
    else:
        pier_bounds = wall + pitch, wall + pitch, corner
    far_end = (v @ axes)[:, 2].min()
    car_at, car_step = _stations(cars, axes, 4.94, 6.52, 5.48)
    tree_at, tree_step = _stations(trees, axes, 5.1, 9.4, 6.5)
    existing = sorted(((m, *bounds(m)) for m in trunks), key=lambda pair: -pair[1][2])
    if existing:
        tree_at = (existing[0][1][2] + existing[0][2][2]) / 2
        if len(existing) > 1:
            step = tree_at - (existing[1][1][2] + existing[1][2][2]) / 2
            if 5.1 < step < 9.4:
                tree_step = step
    start = max(-52., min(far_end - 2 * pitch, (car_at if car_at is not None else far_end) - 2.5 * car_step,
                          (tree_at if tree_at is not None else far_end) - 1.5 * tree_step))
    end = max(4 * pitch, (v @ axes)[:, 2].max())
    street_width = 2 * 2.25 + 2 * 3.12
    across = [o for words, o in objects if re.search(r'\b(opposite|across)\b', words)
              and re.search(r'\b(wall|shops?|building|facade|storefront)\b', words)]
    for o in across:
        if o.get('centre_ground_m') is not None:
            width = curb - .156 - np.asarray(o['centre_ground_m']) @ axes[:, 0] - 2.65
            if 6.5 < width < 25:
                street_width = width
                break

    frontage = Solid()
    _fittings(scene, meshes, objects, axes, wall, frontage)
    for lo, hi in windows:
        _trim(frontage, wall, lo[2], hi[2], bottom, height)
    canopy = one('_canopy')
    at = None
    if canopy:
        lo, hi = bounds(canopy)
        if abs(hi[0] - wall) < .025 and hi[0] - lo[0] > .08 and hi[1] - lo[1] > .148:
            _awning(frontage, lo, hi)
            at = (lo[2] + hi[2]) / 2
            scene.replace.add(canopy['name'])
    continuation = one('_continuation')
    if continuation:
        scene.replace.add(continuation['name'])
    _frontage(frontage, wall, start, base[2], pitch, bottom, height, entry=at)
    if pier:
        # Do not stop the building at the crop. The far edge of the existing
        # stepped pier starts the inferred shop return behind the camera.
        _frontage(frontage, pier_bounds[1], pier_bounds[2] - .006, end, pitch, bottom, height)
    emit('shopfront', frontage, f'Measured mullions and sill; {pitch:.2f} m shop module continued through the '
         'unresolved facade and around the cropped pier. Transom, framing and awning hardware inferred.')

    if across or (len(cars) >= 2 and len(trees) >= 2 and pier and continuation):
        # Opposite elevations are usually off-camera. Only complete a two-sided
        # block for an explicit observation or a sustained commercial street.
        block = Solid()
        _frontage(block, -curb + .156 + street_width + 2.65, start, end, pitch, bottom, height, upper=True)
        emit('opposite', block, 'Opposite street edge is a layout inference, not a measured elevation. '
             f'{street_width:.2f} m roadway; recessed masonry openings borrow the visible commercial module.',
             transform=axes * [-1, 1, 1])

    movement = _movement(scene, job, axes)
    def occupied(x, z, half_width, half_length):
        return any(lo[0] < x + half_width and hi[0] > x - half_width and
                   lo[1] < z + half_length and hi[1] > z - half_length for lo, hi in movement)

    pits = []
    wood = Solid()
    half = min(.345, .21 * (wall - curb))
    stem = curb + half + .018
    for m, lo, hi in existing:
        x, _, z = (lo + hi) * .5
        if not (start < z - .5 and z + .5 < end):
            continue
        root = np.clip(x, stem, wall - half - .026)
        if abs(x - root) > .035:
            # Keep detailed measured foliage. Only redirect the cropped lower
            # trunk from its suspended foot into the soil instead of the gutter.
            _rod(wood, (root, .002, z), (x, hi[1], z), .102, (hi[0] - lo[0]) * .37, 10)
            scene.replace.add(m['name'])
        pits.append((root, z, half))
    if tree_at is not None and (len(trees) > 1 or len(existing) > 1):
        heights = [size[1] for o in trees if (size := o.get('extent_ground_m') or o.get('extent_5_95_m'))]
        tree_height = np.clip(max(heights, default=5.1), 4.1, 6.7)
        # Keep the camera and performance area clear; no guessed trunk at the
        # subject or on the unobserved near side of the shop entrance.
        first = tree_at + np.floor((start + 1 - tree_at) / tree_step) * tree_step
        for i, z in enumerate(np.arange(first, min(-2.2, corner), tree_step)):
            if z < start + .6 or any(abs(z - q) < tree_step * .61 for _, q, _ in pits):
                continue
            if occupied(stem, z, half, .52) or (at is not None and abs(z - at) < 1.87):
                continue
            _tree(wood, stem, z, tree_height, i, wall)
            pits.append((stem, z, half))
    emit('trees', wood, f'Retained surveyed crowns; trunk spacing {tree_step:.2f} m continued along the curb. '
         'Forks and canopy outlines inferred from the observed tree scale.', 'plant')

    pavement = Solid()
    _paving(pavement, curb, wall, corner, pier_bounds, end, start, spacing, phase, pits, street_width)
    for words, item in objects:
        if (not re.search(r'\b(post|bollard)\b', words) or 'storefront' in words
                or item.get('centre_ground_m') is None):
            continue
        z = np.asarray(item['centre_ground_m']) @ axes[:, 2]
        if not start < z < min(end, corner) or one('_post'):
            continue
        for _, station, _ in pits:
            if abs(z - station) < .65:
                z = station + .68
        x = curb + .189
        pavement.ring(x, z, [(.098, .004), (.098, .081), (.048, .112), (.038, .868),
                             (.071, .89), (.071, 1.078), (.054, 1.104), (.002, 1.104), (.002, .004)], 12)
        break
    scene.replace.add(edge['name'])
    if paving:
        scene.replace.add(paving['name'])
    emit('streetbed', pavement, f'{spacing:.2f} m concrete modules carried through the stepped corner, '
         'jointed curb, gutter and tree grates. Surface relief above the continuous scene ground.')

    if cars and not any(re.search(r'\b(car|vehicle|sedan)\b', m['name'].replace('_', ' ')) for m in scene.models):
        parked = Solid()
        if car_at is None:
            car_at = far_end
        stations = [car_at]
        if len(cars) > 1:
            first = car_at + np.ceil((start + 2.38 - car_at) / car_step) * car_step
            stations = np.arange(first, min(end - 2.38, .35), car_step)
        for i, z in enumerate(stations):
            if occupied(curb - 1.322, z, 1.065, 2.31):
                continue
            hatch = i % 3 == 1 or (len(stations) == 1 and any('hatchback' in w for w, _ in objects))
            _car(parked, curb - 1.322, z, hatch, z > -13)
        emit('parking', parked, f'{len(cars)} parked vehicle observations resolved to one curb lane at {car_step:.2f} m spacing. '
             'Clipped row continued toward camera; individual bodies, wheels, glazing and trim inferred.')
