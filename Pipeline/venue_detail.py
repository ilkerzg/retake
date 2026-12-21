"""Solid ceremonial terraces in the registered ground frame, independent of the render camera."""
from types import SimpleNamespace

import numpy as np

from scene_detail import Solid, UP, basis, unit


def _place(target, part, centre, rotation):
    # Only proper rotations here. Scene.emit handles the left handed aisle frame once.
    target.quads.append(np.concatenate(part.quads) @ rotation.T + centre)


def _emit(scene, part, solid, note, axes=None, origin=None):
    if origin is not None and solid.quads:
        solid.quads = [np.concatenate(solid.quads) + origin @ axes]
    scene.emit(SimpleNamespace(key='venue', colour=None), part, solid, note, axes, replaces=False)


def _fit(scene, job, survey):
    models = job.get('models', [])
    flowers = [m for m in models if m.get('class') == 'flowers' and 'bounds' in m]
    labels = ' '.join([survey.get('setting', ''), *(m['name'] for m in models),
                       *(o['label'] for o in survey.get('objects', []))]).lower()
    if len(flowers) < 3 or not any(w in labels for w in ('aisle', 'ceremony', 'wedding')):
        return
    if not any(w in labels for w in ('palm', 'outdoor', 'resort', 'garden', 'terrace')):
        return
    actors = [a for a in job.get('animated', []) if a.get('vertices')]
    if not actors:
        return
    lead = next((a for a in actors if a.get('class') == 'dancer'), actors[0])
    track = np.load(lead['vertices'], mmap_mode='r')
    if len(track) < 6:
        return
    body = (track[::max(1, len(track) // 24)] - scene.origin) @ scene.axes
    path = body.mean(1)
    path[:, 1] = 0
    origin = path.mean(0)
    n = max(1, len(path) // 8)
    delta = path[-n:].mean(0) - path[:n].mean(0)
    if np.linalg.norm(delta) < 1.4:
        return
    forward = unit(delta)
    right = np.cross(forward, UP)
    axes = np.column_stack((right, UP, forward))
    centres = np.array([np.mean(m['bounds'], 0) for m in flowers])
    x, _, z = (((centres - scene.origin) @ scene.axes - origin) @ axes).T
    margin = np.abs(x)
    along = (path - origin) @ forward
    if np.ptp(z) < 2.5 or not (np.any(x < -.45) and np.any(x > .45)):
        return
    # Small cut-off foreground detections and distant flowers on the altar are not edges.
    edges = (margin > .5) & (margin < 1.85) & (z > along.min()-3) & (z < along.max()+4)
    if edges.sum() < 2 or np.ptp((path-origin) @ right) > 1.2:
        return
    width = float(np.clip(np.median(margin[edges]), .88, 1.6))
    if np.max(np.abs((body-origin) @ right)) > width:
        return
    start = float(min(along.min()-1, z[z > along.min()-5].min()-1.5))
    end = float(max(along.max()+1, np.percentile(z, 90)+.25))
    survey.setdefault('layout', {})['aisle'] = dict(origin=origin.tolist(), forward=forward.tolist(),
        right=right.tolist(), half_width=width, start=start, end=end)
    return origin, axes, width, start, end, (body-origin) @ axes


def _runner(scene, origin, axes, width, start, end, floor):
    deck = Solid()
    deck.box(-width, width, floor-.04, .040, start, end)
    if floor < -.12:
        deck.box(-width-.24, width+.24, floor-.012, .013, start, end)
        for side in (-1,1):
            x = side * (width+.243)
            deck.box(x-.014,x+.014,floor+.024,.031,start,end)
            deck.box(x-.022,x+.022,floor+.012,floor+.059,start,end)
    joints = np.linspace(start, end, int((end-start)/1.2)+2)
    for sign in (-1, 1):
        x = sign * (width + .015)
        deck.box(x-.012, x+.012, -.02, .038, start, end)
        # Shallow joint between the nosing and the bordering apron, not a second floor.
        x = sign * (width + .156)
        for a, b in zip(joints, joints[1:]):
            deck.box(x-.125, x+.125, -.02, .036, a+.002, b-.002)
    _emit(scene, 'processional_walk', deck, 'Continuous raised walk fitted to foot travel and flower margins; inferred apron and hidden return.', axes, origin)


def _court(scene, people, origin, axes, width, start, end, floor):
    # The aisle top remains unbroken. Limit expansion joints to the lower court
    # underneath the guest banks and the short apron at each end of the walk.
    row = [abs(p.hip[0]) for p in people if start < p.hip[2] < end and p.seated]
    if not row:
        return
    outer = min(6.0, max(4.8, max(row)+1.))
    paving = Solid()
    length = 1.5
    z_edges = np.linspace(start-2*length, end+length, 4+round((end-start)/length))
    for side in (-1, 1):
        x_edges = np.linspace(width+.29, outer, max(2, round((outer-width)/length)+1))
        for x0,x1 in zip(x_edges, x_edges[1:]):
            for z0,z1 in zip(z_edges, z_edges[1:]):
                a,b = sorted((side*x0, side*x1))
                paving.box(a+.004,b-.004,-.04,.004,z0+.004,z1-.004)
    for a,b in ((start-2*length,start-length),(start-length,start),(end,end+length)):
        paving.box(-width-.28,width+.28,-.04,.004,a+.004,b-.004)
    _emit(scene, 'court', paving, 'Lower terrace fitted to seated feet; nominal large-format slabs and recessed expansion joints.', axes, origin+UP*floor)
    if floor >= -.12:
        return
    # Keep the original world origin and camera pivot at the runner. Only the
    # court is lower. Infill under the measured walls so their bases do not float.
    scene.floor_offset = floor
    steps = Solid()
    risers = max(2, round(-floor/.17))
    for side in (-1,1):
        a,b = sorted((side*outer,side*64))
        steps.box(a,b,floor-.04,0,-64,64)
        for i in range(risers):
            x = side*(outer - (risers-i-.5)*.31)
            steps.box(x-.155,x+.155,floor-.02,floor*(1-(i+1)/risers),start-1.2,end+1.2)
    for z,sign in ((start,-1),(end,1)):
        a,b = sorted((z+sign*risers*.31,sign*64))
        steps.box(-outer,outer,floor-.04,0,a,b)
        for i in range(risers):
            centre = z+sign*(i+.5)*.31
            steps.box(-outer,outer,floor-.016,floor*(1-(i+1)/risers),centre-.155,centre+.155)
    _emit(scene, 'court_steps', steps, 'Seat-level terrace to grade: stair tread depth and outside returns inferred.', axes, origin)


def _chair(group, point, front, height):
    # Upholstered square sides, inset cushion and gently raked back with a welt.
    chair = Solid()
    for x in (-.20, .20):
        for z in (-.18, .18):
            chair.box(x-.022, x+.022, 0, height-.08, z-.022, z+.022)
    chair.box(-.221, .221, height-.102, height-.062, -.209, .206)
    chair.box(-.216, .216, height-.062, height-.008, -.206, .224)
    chair.box(-.208, .208, height-.008, height, -.198, .218)
    for x in (-.232, .232):
        chair.box(x-.016, x+.016, height-.09, height+.167, -.23, .196)
        chair.box(x-.019, x+.019, height+.167, height+.185, -.23, .198)
    back = Solid()
    back.box(-.247, .247, 0, .46, -.046, 0)
    back.box(-.239, .239, .46, .47, -.040, -.005)
    back.box(-.215, .215, .09, .435, 0, .018)
    tilt = .105
    c, s = np.cos(tilt), np.sin(tilt)
    _place(chair, back, [0, height-.09, -.206], np.array([[1,0,0], [0,c,s], [0,-s,c]]))
    _place(group, chair, point, basis(front))


def _phone(group, hand, direction):
    device = Solid()
    device.box(-.037, .037, -.077, .077, -.005, .005)
    device.box(-.034, .034, -.072, .072, -.006, -.005)
    device.box(-.032, -.001, .037, .071, .005, .008)
    for x, y in ((-.024, .046), (-.024, .063), (-.009, .054)):
        lens = Solid()
        lens.ring(0, 0, [(.006, 0), (.006, .003), (.004, .003), (.004, 0)], 10)
        _place(device, lens, [x, y, .008], np.array([[1,0,0], [0,0,-1], [0,1,0]]))
    _place(group, device, hand + direction*.023 + UP*.034, basis(direction))


def _landmarks(body):
    # Guests and performer are fits of the same indexed body. Learn the vertex regions
    # from its upright, moving example rather than using skeleton IDs or fixed PLY offsets.
    y = body[:, :, 1]
    h = np.median((y-y.min(1)[:, None]) / np.ptp(y, axis=1)[:, None], 0)
    masks = [(h > .46) & (h < .54), (h > .235) & (h < .28), h > .9]
    x = body[:, :, 0] - body[:, :, 0].mean(1)[:, None]
    hands = []
    for side in (-1, 1):
        reach = x * side
        frame = np.argmax(np.quantile(reach, .97, axis=1))
        distal = reach[frame] > np.quantile(reach[frame], .92)
        centre = np.median(body[frame, distal], 0)
        grip = distal & (np.linalg.norm(body[frame]-centre, axis=1) < .067)
        if grip.sum() > .025*len(h) and np.median(np.linalg.norm(body[:, grip].std(1), axis=1)) < .06:
            hands.append(grip)
    return masks, hands


def _people(scene, job, origin, axes, body):
    from lib import read_ply
    masks, hands = _landmarks(body)
    for mesh in job.get('meshes', []):
        if mesh.get('class') != 'person' or 'ply' not in mesh:
            continue
        verts, faces = read_ply(mesh['ply'])
        if len(verts) != body.shape[1]:
            continue
        m = np.asarray(mesh.get('matrix', np.eye(4)))
        ground = verts @ (m[:3, :3].T @ scene.axes) + (m[:3, 3]-scene.origin) @ scene.axes
        v = (ground-origin) @ axes
        hip, knee, head = (v[mask].mean(0) for mask in masks)
        front = (knee-hip) * [1, 0, 1]
        seated = np.linalg.norm(front) > .145 and hip[1]-knee[1] < .285
        if seated:
            front = unit(front)
        # Lowest surface immediately below the pelvis, excluding hanging calves.
        contact = v[np.linalg.norm((v-hip)*[1,0,1], axis=1) < .13, 1]
        contact = contact[(contact > hip[1]-.17) & (contact < hip[1])]
        yield SimpleNamespace(mesh=mesh, matrix=m, hip=hip, head=head, seated=seated and bool(contact.size),
            front=front, bottom=v[:, 1].min(), contact=contact.min() if contact.size else None,
            hands=[v[g].mean(0) for g in hands if np.linalg.norm(v[g].std(0)) < .060],
            bounds=np.array([ground.min(0), ground.max(0)]), triangles=len(faces))


def _support(scene, p, displacement, axes):
    # Preserve the registered mesh, topology, paint and pose. Reuse the original PLY.
    offset = scene.axes @ axes @ displacement
    m = p.matrix.copy()
    m[:3, 3] += offset
    name = 'detail_venue_guest_' + p.mesh['name']
    mesh = dict(p.mesh, name=name, matrix=m.tolist())
    if 'centre' in mesh:
        mesh['centre'] = (np.asarray(mesh['centre']) + offset).tolist()
    scene.meshes.append(mesh)
    scene.replace.add(p.mesh['name'])
    scene.details.append(dict(name=name, source=p.mesh['name'], triangles=p.triangles,
        displacement_ground_m=(axes @ displacement).round(4).tolist(),
        bounds_ground_m=(p.bounds + axes @ displacement).round(4).tolist(),
        assumption='Registered guest pose translated to inferred cushion or terrace contact; original mesh reused.'))


def _counterbank(scene, people, origin, axes, width, start, end, floor, chairs, devices, occupied):
    """Continue an observed seating pattern only on the *unfilmed* side of a two-bank aisle."""
    row = [p for p in people if p.seated and width < abs(p.hip[0]) < width+3 and start < p.hip[2] < end]
    if len(row) < 7:
        return
    side = -np.sign(np.median([p.hip[0] for p in row]))
    if sum(p.hip[0]*side > 0 for p in row) >= 3:
        return
    row = [p for p in row if p.hip[0]*side < 0]
    # Test in the recorded views, not the new cameras. Never put a synthetic
    # guest in a patch of the original that was visibly empty.
    cameras = scene.original[::4]
    world_axes = scene.axes @ axes
    base = scene.origin + scene.axes @ origin
    low = max(start+1.2, np.percentile([p.hip[2] for p in row], 12))
    high = min(end-1, np.percentile([p.hip[2] for p in row], 96))
    if high-low < 2.4:
        return
    copies, rng = 0, np.random.default_rng(824)
    for i, z in enumerate(np.arange(low, high, .695)):
        if abs(z - high*.74) < .83:
            continue  # cross aisle
        for j in range(3):
            p = row[(i + j*4) % len(row)]
            point = np.array([side*(width+.99+.88*j), floor, z + j*.057])
            if any(np.linalg.norm((point-other)*[1,0,1]) < .68 for other in occupied):
                continue
            bounds = point + np.array([[-.38,.22,0],[.38,.22,0],[0,1.40,-.28],[0,1.40,.28]])
            q = (bounds @ world_axes.T + base - cameras[:,None,:3,3]) @ cameras[:,:3,:3]
            f,w,h = scene.intrinsics
            if ((q[:,:,2] < -.05) & (abs(q[:,:,0]*f) < -.52*w*q[:,:,2]) & (abs(q[:,:,1]*f) < -.52*h*q[:,:,2])).any():
                continue
            facing = unit(np.array([-side, 0., rng.uniform(-.14,.46)]))
            rotation = basis(facing) @ basis(p.front).T
            scale = rng.uniform(.95, 1.04)
            height = float(np.clip((p.contact-p.bottom)*scale, .37, .49))
            centre = point - facing*.04 + UP*(height + (p.hip[1]-p.contact)*scale)
            m = np.eye(4)
            m[:3,:3] = world_axes @ rotation @ world_axes.T * scale
            m[:3,3] = base + world_axes @ centre - m[:3,:3] @ (base + world_axes @ p.hip)
            name = f'detail_venue_inferred_seat_{i}_{j}'
            entry = {'name':name, 'class':'person', 'ply':p.mesh['ply'], 'matrix':(m @ p.matrix).tolist(),
                     'clay':round(float(rng.uniform(.52,.76)),3)}
            scene.meshes.append(entry)
            _chair(chairs, point, facing, height)
            occupied.append(point)
            copies += 1
            raised = [v for v in p.hands if v[1]>p.head[1]-.13 and .17<np.linalg.norm(v-p.head)<.57]
            if raised:
                hand = centre + rotation @ (raised[0]-p.hip) * scale
                _phone(devices, hand, facing)
    scene.inferred_guests = copies


def _audience(scene, people, origin, axes, width, start, end, phones, seat_models, floor):
    chairs, devices = Solid(), Solid()
    occupied, seated = [], []
    for p in people:
        x, _, z = p.hip
        shift = UP * (p.floor - p.bottom)
        if p.seated:
            centre = p.hip * [1, 0, 1] + p.front*.04
            if start-.4 < z < end+.4:
                centre[0] = np.sign(x) * max(abs(centre[0]), width+.59)
            # Resolve small collider overlaps caused by independently registered frames.
            for other in occupied:
                diff = centre-other
                distance = np.linalg.norm(diff)
                if 0 < distance < .61:
                    centre += diff*(.61/distance-1)
            height = float(np.clip(p.contact-p.bottom, .37, .50))
            shift = centre - p.front*.04 - p.hip*[1,0,1] + UP*(p.floor+height-p.contact)
            _chair(chairs, centre+UP*p.floor, p.front, height)
            seated.append(centre)
            occupied.append(centre)
        else:
            occupied.append(p.hip*[1,0,1])
        if np.linalg.norm(shift) > .003:
            _support(scene, p, shift, axes)
        raised = [h for h in p.hands if h[1] > p.head[1]-.13 and .17 < np.linalg.norm(h-p.head) < .57]
        if phones and raised and start-2 < z < end+1:
            hand = max(raised, key=lambda h: h[1])
            _phone(devices, hand+shift, unit((hand-p.head)*[1,0,1]))
    if seated:
        # Continue the occupied banks into the hidden rows; leave the camera-side gap
        # and cross aisles free. No empty chair is added onto a registered person.
        for sign in (-1, 1):
            bank = [c for c in seated if sign*c[0] > 0 and start < c[2] < end]
            if len(bank) < 3:
                continue
            a, b = min(c[2] for c in bank), max(c[2] for c in bank)
            inner = max(width+.63, min(abs(c[0]) for c in bank))
            outer = max(abs(c[0]) for c in bank)
            for z in np.arange(a, b+.2, .77):
                for x in np.arange(inner, min(outer+.7, inner+3), .82):
                    centre = np.array([sign*x, 0, z])
                    if all(np.linalg.norm(centre-c) > .72 for c in occupied):
                        _chair(chairs, centre+UP*floor, unit(np.array([-sign, 0, .39])), .435)
                        occupied.append(centre)
        _counterbank(scene, people, origin, axes, width, start, end, floor, chairs, devices, occupied)
        for model, location in seat_models:
            if any(np.linalg.norm((location-c)*[1,0,1]) < .69 for c in occupied):
                scene.replace.add(model['name'])
    _emit(scene, 'guest_seating', chairs, 'Upholstered seats fitted to bent knees and hips; inferred continuation between occupied rows.', axes, origin)
    _emit(scene, 'guest_phones', devices, 'Portrait handsets only at compact, raised grips clear of the face; lens arrangement inferred.', axes, origin)


def _steps(solid, left, right, front, top, count, tread):
    for i in range(count):
        z = front+i*tread
        h = top*(1-i/count)
        solid.box(left, right, -.02, h-.018, z, z+tread)
        solid.box(left, right, h-.018, h, z, z+tread+.018)


def _wall(solid, a, b, h, thickness=.26):
    length = np.linalg.norm(b-a)
    wall = Solid()
    wall.box(0, length, -.03, h-.06, -thickness/2, thickness/2)
    joints = np.linspace(0, length, int(length/1.15)+2)
    for x, y in zip(joints, joints[1:]):
        wall.box(x+.003, y-.003, h-.06, h, -thickness/2-.025, thickness/2+.025)
        wall.box(x+.005, y-.005, .04, h-.075, thickness/2, thickness/2+.012)
    _place(solid, wall, a, basis(np.cross(b-a, UP)))


def _entrance(scene, people, origin, axes, walls):
    stone = Solid()
    for m, lo, hi in walls:
        x0, _, z0 = lo
        x1, top, z1 = hi
        h = np.clip(top, .72, 2.)
        if 'rear' in m['name']:
            corner = np.array([x0+(x1-x0)*.45, 0, z1])
            _wall(stone, np.array([x0,0,z1]), corner, h)
            _wall(stone, corner, np.array([x1,0,z0]), h)
            # Match the raised landing to the rear attendants, not the tall hedge.
            attendants = [(p, origin+axes @ p.hip) for p in people if not p.seated]
            rear = [(p,c) for p,c in attendants if x0 < c[0] < x1+2 and z1 < c[2] < z1+5]
            if rear:
                landing = np.clip(np.median([p.bottom for p,c in rear]), .18, .56)
                front = max(c[2] for p,c in rear)+.6
                for p,c in rear:
                    p.floor = landing
                left, right = x0-1.1, x1+4
                stone.box(left, right, -.025, landing, z1, front)
                _steps(stone, left, right, front, landing, 3, .37)
                for x in (left+.28, corner[0]+.48):
                    for z, y in ((front-.75, landing), (front, landing), (front+1.11, 0)):
                        stone.box(x-.019, x+.019, y, y+.87, z-.019, z+.019)
                    stone.box(x-.024,x+.024,landing+.85,landing+.89,front-.80,front)
                    slope = Solid()
                    slope.box(-.024,.024,-.02,.02,0,np.hypot(landing,1.11))
                    direction = unit(np.array([0, -landing, 1.11]))
                    _place(stone, slope, [x,landing+.87,front], np.column_stack(([1,0,0], np.cross(direction,[1,0,0]), direction)))
        elif 'partition' in m['name']:
            _wall(stone, np.array([x0,0,z0]), np.array([x1,0,z1]), h)
        else:
            _wall(stone, np.array([x0,0,z1]), np.array([x1,0,z1]), h)
        scene.replace.add(m['name'])
    _emit(scene, 'arrival', stone, 'Bounds of low walls; inferred return, coping joints, landing, stair nosings and handrails fitted to rear attendants.')


def _guest_terrace(group, people, partition, start, end, floor):
    # Retain the elevation of the high bank next to the surveyed partition. Its
    # supporting plinth is inferred from clustered foot heights, not an image mask.
    side = np.sign(partition[0])
    bank = [p for p in people if .28 < p.bottom < 1 and p.floor == 0
            and .60*abs(partition[0]) < side*p.hip[0] < abs(partition[0])
            and start < p.hip[2] < max(partition[2], end)+4]
    if len(bank) < 2:
        return
    left = min(side*p.hip[2] for p in bank)-.9
    right = max(side*p.hip[2] for p in bank)+.9
    inner = min(side*p.hip[0] for p in bank)-.85
    outer = abs(partition[0])+.5
    height = np.median([p.bottom for p in bank])
    for p in bank:
        p.floor = height
    terrace = Solid()
    terrace.box(left, right, floor-.01, height-.065, -outer, -inner)
    terrace.box(left-.025, right+.025, height-.065, height, -outer-.025, -inner)
    _steps(terrace, right-2.15, right-.13, -inner, height, max(2,round(height/.16)), .31)
    if floor < 0:
        terrace.box(right-2.15, right-.13, floor-.02, .002, -inner, -inner+.31*max(2,round(height/.16)))
    _place(group, terrace, [0,0,0], basis(np.array([-side,0,0])))


def _facade(group, lo, hi):
    # Only the crown is often visible above the fronds. Return the structure down to
    # grade and behind the viewing angle, with a deep gallery and true openings.
    centre = (lo+hi)*.5 * [1,0,1]
    front = unit(-centre)
    w = np.clip(np.linalg.norm(hi-lo)*.68, 5., 13.)
    h = max(3.5, hi[1])
    depth = max(5, .68*w)
    floors = max(1, round(h/3.6))
    bays = max(3, round(w*.78))
    step = (h-.30)/floors
    shell = Solid()
    shell.box(-w,w,0,h,-depth,-depth+.26)
    for x in (-w,w-.25):
        shell.box(x,x+.25,0,h,-depth+.26,0)
    for floor in range(floors):
        base = floor*step
        shell.box(-w-.12,w+.12,base,base+.19,-depth-.12,.35)
        shell.box(-w,w,base+step-.39,base+step,-1.45,-1.16)
        # A recessed inner partition occludes the far side through the open bays.
        shell.box(-w+.25,w-.25,base+.19,base+step,-depth+.92,-depth+1.09)
        grid = np.linspace(-w+.26,w-.26,bays+1)
        for i, (a,b) in enumerate(zip(grid,grid[1:])):
            shell.box(a,a+.15,base+.19,base+step,-1.46,-1.15)
            shell.frame(a+.15,b,base+.19,base+step-.39,-1.18,.054,.087)
            shell.box((a+b)/2-.024,(a+b)/2+.024,base+.245,base+step-.445,-1.175,-1.10)
            if not i%2:
                shell.box(a,a+.23,base+.19,base+step,-.25,.01)
            if floor:
                shell.box(a,b,base+.19,base+.50,-.045,.055)
                shell.box(a,b,base+1.09,base+1.14,-.045,.055)
                for x in np.arange(a+.10,b,.17):
                    shell.box(x-.012,x+.012,base+.50,base+1.09,-.01,.02)
    shell.box(-w-.5,w+.5,h-.3,h,-depth-.42,.9)
    shell.box(-w-.42,w+.42,h,h+.08,-depth-.35,.82)
    shell.box(-w-.28,w+.28,h-.38,h-.30,-.4,.68)
    _place(group,shell,centre,basis(front))


def enrich(scene, job, survey):
    fit = _fit(scene, job, survey)
    if fit is None:
        return
    origin, axes, width, start, end, body = fit
    people = list(_people(scene, job, origin, axes, body))
    scene.original = np.array(next(t['path'] for t in job['takes'] if t['name']=='original'))
    scene.intrinsics = (job['focalPixels'], *job['size'])
    feet = np.array([p.bottom for p in people if p.seated and abs(p.hip[0]) < 4 and start < p.hip[2] < end])
    floor = float(np.median(feet)) if len(feet) >= 4 else 0.
    floor = floor if -.9 < floor < -.12 and np.percentile(np.abs(feet-floor), 75) < .14 else 0.
    survey['layout']['aisle']['seating_floor'] = floor
    for p in people:
        p.floor = floor if abs(p.hip[0]) < 4.25 and start < p.hip[2] < end else 0.
    walls, seats, partitions = [], [], []
    buildings, platforms = Solid(), Solid()
    for m in job.get('models', []):
        if m.get('class') != 'built' or 'bounds' not in m:
            continue
        bounds = (np.asarray(m['bounds'])-scene.origin) @ scene.axes
        lo, hi = bounds.min(0), bounds.max(0)
        c = ((lo+hi)*.5-origin) @ axes
        name = m['name'].lower()
        if 'building' in name and np.linalg.norm(c[[0,2]]) > 12 and hi[1] > 3:
            _facade(buildings, lo, hi)
            scene.replace.add(m['name'])
        elif ('wall' in name or 'partition' in name) and np.linalg.norm(c[[0,2]]) > 6 and hi[1] < 2.6:
            walls.append((m,lo,hi))
            if 'partition' in name:
                partitions.append(c)
        elif 'seat' in name or 'chair' in name:
            seats.append((m,c))
        elif 'platform' in name and c[2] > end:
            w = np.linalg.norm((hi-lo)[[0,2]])*.48
            facing = basis(unit(-c*[1,0,1]))
            deck_centre = c*[1,0,1]
            guests = [p for p in people if np.linalg.norm((p.hip-c)*[1,0,1]) < w and p.bottom > .1]
            top = np.median([p.bottom for p in guests]) if guests else np.clip(hi[1], .15, 1.2)
            for p in guests:
                p.floor = top
            deck = Solid()
            deck.box(-w,w,floor-.01,top-.06,-w,w*.63)
            deck.box(-w-.04,w+.04,top-.06,top,-w-.04,w*.63)
            _steps(deck,-w*.7,w*.7,w*.63,top,max(1,round(top/.16)),.31)
            if floor < 0:
                deck.box(-w*.7,w*.7,floor-.02,.002,w*.63,w*.63+.31*max(1,round(top/.16)))
            _place(platforms,deck,deck_centre,facing)
            scene.replace.add(m['name'])
    _runner(scene, origin, axes, width, start, end, floor)
    _court(scene, people, origin, axes, width, start, end, floor)
    _entrance(scene, people, origin, axes, walls)
    _emit(scene,'resort',buildings,'Measured building limits and roof elevations; inferred gallery depth, open bays, side returns and hidden storeys.')
    for partition in partitions:
        _guest_terrace(platforms, people, partition, start, end, floor)
    _emit(scene,'platform',platforms,'Platform footprint and party foot levels; concealed substructure and return steps inferred.',axes,origin)
    raised = sum(any(h[1] > p.head[1]-.13 for h in p.hands) for p in people)
    phones = raised >= 3 or any('phone' in o['label'].lower() for o in survey.get('objects', []))
    _audience(scene, people, origin, axes, width, start, end, phones, seats, floor)
    if walls and buildings.quads:
        # The reverse camera looks past the edge of the source. Return the same
        # low parapet and repeated coping, not a new camera-specific backdrop.
        edge = Solid()
        rear = end + 8.4
        for a,b in (((-13,0,start-11),(-13,0,rear)), ((-13,0,rear),(11,0,rear)),
                    ((-13,0,start-11),(.3,0,start-11))):
            _wall(edge, np.asarray(a), np.asarray(b), .93)
        for x in np.arange(-11,2,1.4):
            edge.box(x-.026,x+.026,.91,1.22,rear-.08,rear-.028)
        edge.box(-11.04,1.65,1.21,1.25,rear-.08,rear-.028)
        _emit(scene,'garden_return',edge,'Boundary wall continued into the unobserved terrace; return lengths and railing inferred.',axes,origin)
        survey['layout']['aisle']['garden_return'] = rear
