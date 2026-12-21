"""Complete a cropped dining bay using the seated furniture, fittings and actor in metres."""
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from _prop_mesh import rounded
from scene_detail import UP, Solid, masonry, read_json, source_id


def _loft(solid, sections):
    """Closed convex sections, CCW viewed from the last end, with flat quad caps."""
    p = np.asarray(sections)
    q = np.roll(p, -1, axis=1)
    solid.quads.append(np.stack((p[:-1], q[:-1], q[1:], p[1:]), axis=2).reshape(-1, 4, 3))
    for edge in (p[0, ::-1], p[-1]):
        if len(edge) == 4:
            solid.quads.append(edge[None])
        else:
            centre = np.broadcast_to(edge.mean(0), edge[::2].shape)
            solid.quads.append(np.stack((edge[::2], edge[1::2], np.roll(edge, -2, axis=0)[::2], centre), axis=1))


def _slab(s, x, z, width, depth, radius, levels):
    rings = []
    for y, inset in levels:
        a, b = rounded(width - 2*inset, depth - 2*inset, radius - inset).T
        rings.append(np.column_stack((x + a, np.full_like(a, y), z - b)))
    _loft(s, rings)


def _turn(s, x, z, profile, sides=24):
    t = np.arange(sides) * (2*np.pi/sides)
    circle = np.column_stack((np.cos(t), np.zeros_like(t), -np.sin(t)))
    _loft(s, [circle*r + [x, y, z] for r, y in profile])


def _tufted(s, left, width, low, high, back):
    # A continuous padded front. Two diagonal families of compressed seams meet
    # at the button wells; the welt and return are actual sides, not a decal.
    nx = max(2, round(width/.205))
    ny = max(2, round((high-low)/.108))
    u, v = np.meshgrid(np.linspace(0, 2*nx, 20*nx+1), np.linspace(0, ny, 10*ny+1))
    diag = np.abs(np.sin((u+v)*np.pi/2) * np.sin((u-v)*np.pi/2))
    edge = np.minimum.reduce((u, 2*nx-u, v, ny-v))
    depth = .029 + .033*np.sqrt(diag) - .011*np.exp(-8*edge)
    front = np.stack((left + width*u/(2*nx), low + (high-low)*v/ny, back + depth), axis=2)
    s.quads.append(np.stack((front[:-1,:-1], front[:-1,1:], front[1:,1:], front[1:,:-1]), axis=2).reshape(-1, 4, 3))
    rim = np.concatenate((front[0,:-1], front[:-1,-1], front[-1,:0:-1], front[:0:-1,0]))
    base = rim.copy()
    base[:, 2] = back
    s.quads.append(np.stack((base, np.roll(base,-1,axis=0), np.roll(rim,-1,axis=0), rim), axis=1))
    # Subdivide the back on the same perimeter to keep all seam edges paired.
    centre = base.mean(0)
    s.quads.append(np.stack((base[::2], np.roll(base,1,axis=0)[::2],
                             np.broadcast_to(centre,base[::2].shape), base[1::2]), axis=1))
    t = np.arange(12)*np.pi/6
    ring = np.column_stack((np.cos(t), np.sin(t), np.zeros_like(t)))
    for j in range(1, ny):
        for i in range(1 if j%2 else 2, 2*nx, 2):
            p = front[10*j, 10*i]
            _loft(s, [p + r*ring + [0, 0, dz] for r, dz in ((.005,-.002),(.011,.008),(.010,.012),(.005,.014))])


def _booth(left, width, z, cap):
    s = Solid()
    right, x = left+width, left+width/2
    s.box(left+.04, right-.04, 0, .08, z-.07, z+.48)
    s.box(left+.012, right-.012, .08, .343, z-.095, z+.527)
    s.box(left+.005, right-.005, .32, .343, z+.527, z+.54)
    s.box(left+.01, right-.01, .343, cap-.037, z-.094, z+.005)
    for a in (left+.008, right-.036):
        s.box(a, a+.028, .345, cap-.037, z+.005, z+.052)
    _tufted(s, left+.036, width-.072, .432, cap-.041, z+.005)
    _slab(s, x, z+.304, width-.012, .475, .047,
          [(.343,.028),(.352,.009),(.377,.003),(.402,0),(.431,.005),(.449,.018),(.456,.038)])
    _slab(s, x, z+.304, width-.008, .479, .049, [(.392,.003),(.396,0),(.402,0),(.406,.003)])
    _slab(s, x, z-.014, width, .185, .019,
          [(cap-.041,.009),(cap-.036,.002),(cap-.029,.004),(cap-.026,0),(cap-.008,0),(cap,.009)])
    return s


def _table(x, z, w, d, h):
    s = Solid()
    _turn(s, x, z, [(.187,0),(.192,.01),(.182,.024),(.109,.042),(.076,.067),(.058,.081),
                    (.053,.103),(.053,h-.14),(.086,h-.102),(.137,h-.09)], 32)
    _slab(s, x, z, w-.16, d-.16, .028, [(h-.09,.009),(h-.082,0),(h-.041,0)])
    _slab(s, x, z, w, d, .036, [(h-.041,.009),(h-.036,.004),(h-.03,.004),(h-.026,0),
                                (h-.01,0),(h-.004,.002),(h,.007)])
    _slab(s, x, z, w-.053, d-.053, .021, [(h,.001),(h+.002,.002)])
    return s


def _napkin(s, x, z, y, angle):
    # A flat folded rectangle as in the crop, with a turned-back triangular flap.
    cloth = Solid()
    _slab(cloth, 0, 0, .112, .218, .005, [(0,.002),(.002,0),(.004,.001)])
    cloth.box(-.054, .054, .004, .006, -.107, .107)
    cloth.box(-.052, -.046, .006, .007, -.105, .102)
    a, b, c = np.array([[-.051,.006,.105],[.051,.006,.105],[.051,.006,-.068]])
    flap = np.stack((.98*a+.02*c, .98*a+.02*b, .98*b+.02*a, .98*b+.02*c, .98*c+.02*b, .98*c+.02*a))
    _loft(cloth, [flap, flap + [[0,.005,0],[0,.003,0],[0,.002,0],[0,.003,0],[0,.005,0],[0,.006,0]]])
    co, si = np.cos(angle), np.sin(angle)
    s.quads.append(np.concatenate(cloth.quads) @ [[co,0,-si],[0,1,0],[si,0,co]] + [x,y,z])


def _silver(s, x, z, y, kind):
    # The far end of the observed handle is cropped; taper it into the head.
    def section(w, h, dz):
        return np.array([[-w,-.0015,0],[w,-.0015,0],[w,.0015,0],[-w,.0015,0]]) + [x,y+h,z+dz]
    _loft(s, [section(w,h,dz) for w,h,dz in ((.006,.002,-.094),(.009,.002,-.088),(.006,.002,-.051),
                                             (.0035,.005,.022),(.005,.006,.042))])
    if kind == 'knife':
        _loft(s, [section(.008,.006,.042), section(.008,.006,.09), section(.004,.006,.105)])
    elif kind == 'spoon':
        bowl = Solid()
        bowl.ring(0, 0, [(.001,0),(.009,.002),(.018,.009),(.018,.011),(.009,.004),(.001,.002)], 20)
        s.quads.append(np.concatenate(bowl.quads)*[1,1,1.65] + [x,y,z+.064])
    else:
        _loft(s, [section(.005,.006,.042), section(.012,.006,.055), section(.012,.004,.064)])
        for dx in (-.009, -.003, .003, .009):
            _loft(s, [section(.002,.004,.064)+[dx,0,0], section(.001,.006,.096)+[dx,0,0]])


def _settings(left, back, h, pieces):
    s = Solid()
    y = h+.002
    napkins = sorted((p for p in pieces if 'napkin' in p.words), key=lambda p:p.c[0])
    # Measured centroid order is more reliable than the depth of near-empty
    # crop fragments. Reserve a real footprint for each item on the tabletop.
    # A cropped napkin corner and a second napkin under the silverware can
    # overlap in depth estimates. Separate their folded edges, not just centres.
    serving = np.clip(napkins[-1].c[0]-left, .256, .32) if napkins else .256
    for i in range(len(napkins)):
        first = i == 0 and len(napkins)>1
        offset = .12 if first else serving + .147*max(0,i-1)
        _napkin(s, left+offset, back+.151, y, -.29 if first else 0)
    words = set().union(*(p.words for p in pieces))
    if words & {'cutlery','fork','knife','spoon','utensil','silverware'}:
        kinds = [k for k in ('fork','knife','spoon') if k in words] or ['fork']
        for i, kind in enumerate(kinds):
            dx = (i-(len(kinds)-1)/2)*.035
            _silver(s, left+serving+dx, back+.151, y+(.007 if napkins else 0), kind)
    glass = {'glass','tumbler','glasses'}
    if words & glass:
        positions = [(left+.159, back+.304)]
        if any(p.words & glass and p.c[0] < left-.04 for p in pieces):
            positions.append((left+.061, back+.335))
        for x,z in positions:
            _turn(s, x, z, [(.031,y),(.035,y+.004),(.041,y+.117),(.040,y+.12),
                            (.037,y+.12),(.037,y+.117),(.031,y+.012),(.029,y+.01)], 36)
    if 'plate' in words:
        _turn(s, left+.156, back+.478, [(.066,y),(.071,y+.004),(.082,y+.007),(.114,y+.019),
                                      (.12,y+.025),(.118,y+.029),(.109,y+.028),(.077,y+.012),(.069,y+.01)], 40)
    return s


def _diner(scene, job, survey, axes, table, seat):
    """Seat a background silhouette only with support in different source views."""
    import cv2
    import lib

    if any(m.get('class')=='person' for m in job['meshes']):
        return
    pose = next(t['path'] for t in job['takes'] if t['name']=='original')
    width,height = job['size']
    visible = []
    for view in survey['views']:
        f = view['frame']
        raw = scene.root / f'raw/sam_people_{f:03d}.json'
        if not raw.exists():
            continue
        runs = lib.raw(raw.stem)['result']['rle'] or []
        if not isinstance(runs,list) or len(runs)<2:
            continue
        hero = cv2.imread(str(scene.root/f'shot/masks/{f:03d}.png'),0)>0
        depth = np.load(scene.root/f'assets/moge_depth_{f:03d}.npy',mmap_mode='r')
        cam = np.asarray(pose[f])
        for code in runs:
            if not code:
                continue
            mask = lib.rle_decode(code)
            if np.count_nonzero(mask & hero) > .2*np.count_nonzero(mask):
                continue
            y,x = np.nonzero(mask & np.isfinite(depth) & (depth>0))
            if len(x)<.001*width*height:
                continue
            x,y = x[::8],y[::8]
            z = depth[y,x]*view['metres_per_depth_unit']
            points = np.column_stack([(x+.5-width/2)*z/job['focalPixels'], (height/2-y-.5)*z/job['focalPixels'], -z])
            measured = (np.median(points,axis=0)@cam[:3,:3].T+cam[:3,3]-scene.origin)@scene.axes@axes
            if np.linalg.norm((measured-seat)[::2])<.49 and .35<measured[1]<1.25:
                visible.append(f)
                break
    if len(visible)<2:
        return
    # Only the upper silhouette is resolved behind the booth. Use a seated
    # anatomical envelope; the further knee and shoes stay under the table.
    diner = Solid()
    theta = np.arange(20)*np.pi/10
    def section(x,y,z,w,d):
        return np.column_stack([w*np.cos(theta),np.zeros_like(theta),-d*np.sin(theta)])+[x,y,z]
    def shape(*rings):
        _loft(diner,[section(*ring) for ring in rings])
    shape((0,.451,.055,.133,.092),(0,.506,.052,.167,.118),(0,.657,.036,.152,.11),
          (0,.84,.055,.172,.11),(0,.964,.076,.201,.104),(0,1.018,.085,.182,.094),
          (0,1.053,.091,.095,.076),(0,1.061,.095,.056,.053))
    _turn(diner,0,.1,[(.062,1.01),(.051,1.14)],16)
    shape((0,1.087,.169,.036,.048),(0,1.12,.148,.071,.082),(0,1.194,.137,.087,.107),
          (0,1.26,.126,.084,.1),(0,1.29,.12,.062,.076),(0,1.305,.117,.023,.028))
    lean = np.clip((table[0]-seat[0])*.35,-.095,.095)
    for sign in (-1,1):
        x = sign*.103
        shape((x,.008,.419,.047,.104),(x,.048,.419,.052,.11),(x,.102,.392,.041,.064),
              (x,.33,.403,.057,.059),(x,.461,.4,.062,.068),(x,.492,.23,.073,.221),
              (x,.55,.194,.079,.199),(x,.581,.135,.067,.114))
        x = sign*.183
        shape((x,.736,.109,.05,.058),(x,.812,.102,.055,.053),
              (x,.968,.077,.056,.069),(x,1.013,.079,.028,.052))
        shape((x,.759,.189,.046,.103),(x,.784,.219,.049,.151),
              (.61*x+lean,.815,.313,.048,.089),(.61*x+lean,.831,.318,.038,.06))
    diner.quads = [np.concatenate(diner.quads)+seat]
    scene.emit(SimpleNamespace(key='interior',colour=None), 'diner',diner,
               f'Background person beside the rear table in {len(visible)} independent masks. Seated pose and hidden limbs inferred.',
               axes,kind='person',replaces=False)


def _chair(x, z):
    s = Solid()
    for a in (x-.192, x+.192):
        for b in (z-.177, z+.177):
            s.box(a-.018,a+.018,0,.412,b-.018,b+.018)
        s.box(a-.017,a+.017,.412,.927,z-.194,z-.162)
        s.box(a-.009,a+.009,.186,.206,z-.16,z+.16)
    s.box(x-.21,x+.21,.373,.412,z-.158,z+.194)
    _slab(s,x,z+.018,.438,.404,.028,[(.412,.014),(.425,0),(.451,.003),(.462,.015)])
    for dx in np.linspace(-.133,.133,5):
        s.box(x+dx-.011,x+dx+.011,.412,.863,z-.185,z-.17)
    _slab(s,x,z-.178,.436,.045,.013,[(.863,.004),(.87,0),(.927,0),(.933,.005)])
    return s


def _planks(left, right, back, front):
    s = Solid()
    # Stagger butt joints on alternate runs. The worker supplies the continuous
    # ground beneath; a narrow bevel catches light even in unpainted previews.
    for i, a in enumerate(np.arange(left, right, .145)):
        b = min(a+.145,right)
        for z in np.arange(back-(i*.617)%1.84, front, 1.84):
            c, d = max(z,back), min(z+1.84,front)
            if min(b-a,d-c) < .012:
                continue
            s.box(a+.001,b-.001,0,.006,c+.001,d-.001)
            top = s.quads[-1]
            for k, mid in ((0,(a+b)/2),(2,(c+d)/2)):
                top[:,:,k] -= .002*np.sign(top[:,:,k]-mid)*(top[:,:,1]>.005)
    return s


def _strand(s, a, b, y, front):
    count = max(3,round((b-a)/.143))
    u = np.linspace(a,b,count+1)
    sag = (np.arange(count+1)%8)/8
    v = y-.075*4*sag*(1-sag)
    t = np.arange(8)*np.pi/4
    rim = np.column_stack((np.zeros_like(t), np.cos(t), np.sin(t)))*.005
    _loft(s, [rim+[x,h,front] for x,h in zip(u,v)])
    for i, (x,h) in enumerate(zip(u,v)):
        if i%8 == 0 or i==count:
            s.box(x-.007,x+.007,h-.007,h+.007,0,front)
        base = h-.023-(i%3)*.006
        _turn(s,x,front,[(.009,base),(.009,base+.013),(.004,base+.014),(.004,h)],8)
        _turn(s,x,front,[(.006,base-.035),(.014,base-.029),(.016,base-.018),(.01,base-.006),(.008,base)],10)


def _sconce(s, x, y):
    s.box(x-.046,x+.046,y-.151,y+.051,0,.038)
    s.box(x-.014,x+.014,y-.12,y-.098,.038,.19)
    _turn(s,x,.18,[(.014,y-.142),(.02,y-.126),(.02,y-.095),(.047,y-.083),(.047,y-.067)],16)
    s.ring(x,.18,[(.103,y-.07),(.074,y+.096),(.071,y+.101),(.066,y+.096),(.095,y-.07)],24)
    for h,r in ((-.072,.104),(.093,.076)):
        s.ring(x,.18,[(r,y+h),(r,y+h+.009),(r-.009,y+h+.009),(r-.009,y+h)],24)
    for k in (-1,1):
        s.box(x-.006,x+.006,y-.069,y-.062,.18+min(k*.043,k*.097),.18+max(k*.043,k*.097))


def _wall(length, height, brick, fittings, door):
    s = Solid()
    runs = [(0,length)]
    if door is not None:
        a = np.clip(door.u-.01, .18, length-1.23)
        b = a+1.02
        runs = [(0,a),(b,length)]
        s.box(a,b,2.13,height,-.16,0)
        s.frame(a,b,0,2.13,-.16,.048,.217,sill=False)
        s.frame(a-.061,b+.061,0,2.191,0,.065,.054,sill=False)
        s.frame(a-.045,b+.045,0,2.175,.054,.018,.013,sill=False)
        s.box(a+.048,b-.048,0,.014,-.17,.058)
        # Return the opening into a short recess, rather than leaving a view
        # through the edge of the reconstructed room into empty space.
        s.box(a-.08,a,0,2.13,-.84,-.16)
        s.box(b,b+.08,0,2.13,-.84,-.16)
        s.box(a,b,2.13,2.2,-.84,-.16)
        s.box(a-.08,b+.08,0,2.2,-.92,-.84)
    for start, end in runs:
        s.box(start,end,0,height,-.16,0)
        if brick:
            masonry(s,start,end,.92,height-.15,0)
        for y,h,d in ((0,.118,.043),(.118,.023,.035),(.846,.041,.037),(.887,.019,.055),(.906,.014,.043)):
            s.box(start,end,y,y+h,0,d)
        cuts = np.linspace(start,end,max(2,round((end-start)/.56)+1))
        for a,b in zip(cuts,cuts[1:]):
            s.frame(a,b,.141,.846,0,.029,.023)
            s.frame(a+.029,b-.029,.17,.817,0,.014,.015)
            s.box(a+.06,b-.06,.201,.786,0,.009)
    for y,h,d in ((height-.15,.021,.063),(height-.129,.085,.043),(height-.044,.044,.083)):
        s.box(0,length,y,y+h,0,d)
    words = set().union(*(p.words for p in fittings))
    shelf = 'shelf' in words
    rail = height-.46
    if shelf:
        s.box(0,length,rail-.037,rail,0,.135)
        s.box(0,length,rail-.07,rail-.037,0,.061)
        if 'display' in words:
            for i,x in enumerate(np.arange(.26, length-.18, .23)):
                if any(abs(x-p.u)<.22 and p.c[1] > rail-.1 and 'picture' in p.words for p in fittings):
                    continue
                top = rail + .168 + .032*(i%4)
                _turn(s,x,.071,[(.036,rail),(.041,rail+.011),(.038,top-.061),
                                (.017,top-.034),(.015,top),(.011,top+.008)],14)
    if words & {'lights','fairy','garland','string','bulbs'}:
        _strand(s,.14,length-.14,rail-.044 if shelf else height-.216,.144 if shelf else .081)
    for p in fittings:
        x, y = p.u,p.c[1]
        if p.words & {'lamp','sconce','light'}:
            _sconce(s,x,np.clip(y-.22 if shelf else y,1.18,1.8))
        elif p.words & {'picture','painting','portrait','artwork','print'}:
            w,h = np.clip(p.size[2 if brick else 0],.23,.303), np.clip(p.size[1],.235,.39)
            if shelf and y > rail:
                h,y = .238,rail+.135
            elif door is not None and x+w/2 > runs[0][1]-.06:
                if y > 1.72:
                    h,y = .26,2.355
                else:
                    x = runs[0][1]-.085-w/2
            x = np.clip(x,w/2+.076,length-w/2-.076)
            y = np.clip(y,.945+h/2,height-.155-h/2)
            for inset,thick,depth in ((0,.026,.045),(.008,.009,.054),(.026,.012,.034)):
                s.frame(x-w/2+inset,x+w/2-inset,y-h/2+inset,y+h/2-inset,0,thick,depth)
            s.box(x-w/2+.038,x+w/2-.038,y-h/2+.038,y+h/2-.038,0,.021)
    return s


def _ceiling(left, right, back, front, h, vent):
    s = Solid()
    s.box(left,right,h,h+.09,back,front)
    for x in np.arange(left,right,.61):
        for z in np.arange(back,front,.61):
            s.box(x+.004,min(x+.606,right),h-.009,h,z+.004,min(z+.606,front))
    if vent is not None:
        x,_,z = vent.c
        w,d = np.clip(vent.size[::2]/2,.14,.305)
        s.box(x-w,x+w,h-.025,h-.009,z-d,z+d)
        for sign in (-1,1):
            s.box(x+sign*(w-.011)-.011,x+sign*(w-.011)+.011,h-.052,h-.025,z-d,z+d)
            s.box(x-w+.022,x+w-.022,h-.052,h-.025,z+sign*(d-.011)-.011,z+sign*(d-.011)+.011)
        for v in np.arange(z-d+.037,z+d-.03,.026):
            s.box(x-w+.022,x+w-.022,h-.046,h-.025,v,v+.008)
    return s


def _observations(scene, job, survey):
    # Keep metric observations from the masked fit in preference to repeated
    # survey descriptions. The survey can supply missing names and fixtures.
    manifest = scene.root / 'raw/scene_detail.json'
    data = read_json(manifest) if manifest.exists() else {}
    report = {p['name']:p for p in data.get('report', [])}
    observations = {}

    def add(key, centre, extent, label='', material=''):
        if key in observations or centre is None:
            return
        words = set(re.findall('[a-z]+', f'{key} {label} {material}'.lower()))
        observations[key] = SimpleNamespace(key=key, words=words, c=np.asarray(centre),
                                            size=np.asarray(extent if extent is not None else [.28,.3,.25]))

    labels = {}
    inventory = scene.root / 'inventory_000.json'
    if inventory.exists():
        labels = {o['id']:o.get('label','') for o in read_json(inventory)['objects']}
    for key, obs in data.get('evidence', {}).items():
        add(key, obs['centre_ground_m'], obs['extent_5_95_m'], labels.get(key,''))
    # A copied job may carry the generated PLYs but not the depth-fit report.
    # Restrict this fallback to the binary XYZ layout authored by Scene.emit.
    if not data.get('evidence'):
        for mesh in job.get('meshes', []):
            match = re.fullmatch(r'detail_(.+)_(wall_mount|wall|table|setting|grille|jambs)',mesh['name'])
            if not match or not mesh.get('ply') or not Path(mesh['ply']).exists():
                continue
            key, part = match.groups()
            with open(mesh['ply'],'rb') as stream:
                header = stream.read(512).split(b'end_header\n',1)[0]
                count = re.search(rb'element vertex (\d+)\nproperty float x\nproperty float y\nproperty float z\n',header)
                if not count or not header.startswith(b'ply\nformat binary_little_endian 1.0\n'):
                    continue
                stream.seek(len(header)+len(b'end_header\n'))
                vertices = np.fromfile(stream,'<f4',int(count[1])*3).reshape(-1,3)
            pts = (vertices-scene.origin) @ scene.axes
            lo, hi = pts.min(0), pts.max(0)
            centre = (lo+hi)/2
            if part == 'table':
                centre[1] = hi[1]
            add(key,centre,hi-lo,labels.get(key,''))
    for model in job.get('models', []):
        if model.get('bounds') is not None:
            a,b = (np.asarray(model['bounds'])-scene.origin) @ scene.axes
            add(source_id(model),(a+b)/2,np.abs(b-a))
    for obs in (survey or {}).get('objects', []):
        key = obs['id']
        if key in observations or obs.get('centre_ground_m') is None:
            continue
        # Multi-frame descriptions can rename the very same object. Associate
        # nearby measurements before adding another chair, frame or setting.
        add(key, obs['centre_ground_m'], obs.get('extent_ground_m'), obs.get('label',''))
        new = observations[key]
        groups = ({'booth','banquette'}, {'chair','seating'}, {'napkin'}, {'lamp','sconce','light'},
                  {'picture','painting','print','portrait','artwork'}, {'door','doorway'}, {'table'}, {'wall'})
        for group in groups:
            if not new.words & group:
                continue
            if any(old is not new and old.words & group and np.linalg.norm(old.c-new.c)<.23
                   for old in observations.values()):
                del observations[key]
            break
    return list(observations.values()), report


def _body(scene, job, axes):
    # A few phases of the performance suffice for the static silhouette and
    # contact envelope. Include cuffs and watch, not just naked wrist joints.
    samples = []
    for item in job.get('animated', []):
        if not item.get('vertices') or not Path(item['vertices']).exists():
            continue
        if item.get('class') != 'dancer' and 'watch' not in item['name']:
            continue
        points = np.load(item['vertices'], mmap_mode='r')
        if points.ndim != 3:
            continue
        p = points[::max(1,len(points)//12),::3].reshape(-1,3)
        samples.append((p-scene.origin) @ (scene.axes @ axes))
    return np.concatenate(samples) if samples else None


def enrich(scene, job, survey):
    names = [m['name'] for k in ('meshes','models') for m in job.get(k,[])]
    names.extend(f"{p['id']} {p.get('label','')}" for p in (survey or {}).get('objects',[]))
    if not any(re.search(r'\b(booth|banquette)\b', name.replace('_',' '), re.I) for name in names):
        return
    items, report = _observations(scene, job, survey)
    booths = [p for p in items if p.words & {'booth','banquette'}]
    dishes = {'napkin','cutlery','fork','knife','spoon','utensil','silverware','plate','glass','tumbler','glasses'}
    tables = [p for p in items if 'table' in p.words and not p.words & dishes and .42 < p.c[1] < 1.05]
    if not booths or not tables:
        return
    anchored = {p['source'] for p in report.values()} | {source_id(m) for m in job.get('models',[])}
    pairs = ((b,t) for b in booths for t in tables if b is not t and b.c[2]<t.c[2]-.08)
    pair = min(pairs, default=None, key=lambda pair:(sum(p.key not in anchored for p in pair),
                                                     np.linalg.norm(pair[0].c-pair[1].c)))
    if pair is None:
        return
    booth, table = pair
    if np.linalg.norm(booth.c-table.c) > 1.45:
        return

    mounts = {'light','lights','lamp','fairy','sconce','picture','painting','artwork','print','portrait','shelf','display','door','doorway'}
    fixtures = [p for p in items if p.words & mounts]
    walls = [p for p in items if 'wall' in p.words and not p.words & mounts]
    rear = min(walls,key=lambda p:(p.key not in anchored,p.c[2]),default=None)
    side = min((p for p in walls if p is not rear),key=lambda p:(p.key not in anchored,p.c[0]),default=None)
    # The line of framed pieces and lamps on the far wall is a longer, more
    # reliable dining-bay direction than either heavily cropped table edge.
    right = np.array([1.,0.,0.])
    if rear is not None:
        near = [p for p in fixtures if np.linalg.norm((p.c-rear.c)[::2])<1.35]
        measured = [p for p in near if p.key in anchored]
        band = np.array([p.c[::2] for p in (measured if len(measured)>=3 else near)])
        if len(band)>=3 and np.ptp(band[:,0])>.45:
            direction = np.linalg.svd(band-band.mean(0),full_matrices=False)[2][0]
            if abs(direction[0])>.7:
                right[::2] = direction*np.sign(direction[0])
    axes = np.column_stack((right, UP, np.cross(right,UP)))
    body = _body(scene,job,axes)
    if body is None:
        return
    waist = body[(body[:,1]>.54)&(body[:,1]<.84)]
    if not len(waist):
        return
    if booth.c @ right < np.median(waist[:,0]):
        axes[:,0] *= -1
        body[:,0] *= -1
    for p in items:
        p.c = p.c @ axes
    placed = set()

    def emit(key, solid, reason, basis=axes):
        scene.emit(SimpleNamespace(key='interior',colour=None), key, solid, reason, basis, replaces=False)

    edge = np.max(body[(body[:,1]>.32)&(body[:,1]<.85),0]) + .025
    left = max(edge,booth.c[0]-np.clip(booth.size[0]/2,.09,.25))
    z = booth.c[2]
    if abs(left-booth.c[0])>.48 or not .15 < table.c[2]-z < 1.15:
        return
    # Only infer leaning contact where a low, lateral forearm is actually
    # present over the measured rail; the hanging fingers must stay in front.
    arm = body[(body[:,0]>left)&(body[:,0]<left+.32)&(np.abs(body[:,2]-z)<.095)]
    cap = np.clip(booth.c[1]+booth.size[1]/2,.94,1.21)
    if len(arm) and .91 < arm[:,1].min() < 1.28:
        cap = arm[:,1].min()
    width = np.clip(booth.size[0]+.96,1.15,1.62)
    emit('banquette', _booth(left,width,z,cap),
         'Cropped upholstery continued to a dining bay. Recessed kick, rolled seat, pressed diamond seams, buttons and a rail limited by the sampled forearm envelope.')
    placed.add(booth.key)

    back = np.clip(table.c[2]-.163,z+.354,z+.48)
    h = np.clip(table.c[1],.73,.79)
    w = width-.065
    emit('dining_table',_table(left+w/2,back+.372,w,.744,h),
         'Observed corner continued across the booth, keeping hip clearance. Stepped edge and inset top; hidden single pedestal clears the seat.')
    placed.add(table.key)
    pieces = [p for p in items if p.words & dishes and np.linalg.norm(p.c-table.c)<.54 and not p.words & {'window','door'}]
    setting = _settings(left,back,h,pieces)
    if setting.quads and w >= .98:
        # Only the near corner is in the crop. Complete a two-seat booth
        # using the measured service, without reflecting asymmetric cutlery.
        service = np.concatenate(setting.quads)
        dx = min(w-.43, w-(service[:,:,0].max()-left)-.04)
        if service[:,:,0].max() + dx < left + w - .018:
            setting.quads.append(service + [dx,0,0])
    emit('place_setting',setting,
         'Measured glass, plate and folded hems. Second place on wide benches, cutlery heads and concealed surfaces inferred.')
    placed.update(p.key for p in pieces)

    far = next((p for p in tables if p.c[2]<z-1.55),None)
    if far is not None:
        x,_,d = far.c
        dining = _table(x,d,.86,.72,.746)
        if any('dish' in p.words and np.linalg.norm((p.c-far.c)[::2]) < .46 for p in items):
            _turn(dining, x, d, [(.073,.748),(.081,.754),(.132,.773),(.135,.781),(.12,.779),(.074,.758)], 32)
        emit('rear_table',dining,'Distant dining surface placed at the measured depth, with the same pedestal construction.')
        placed.add(far.key)
    seats = [p for p in items if p.words & {'chair','seating'} and p.c[2]<z-.85]
    grounded, dining_seats = [], []
    for i,p in enumerate(seats):
        x,_,d = p.c
        dining = far is not None and np.linalg.norm((p.c-far.c)[::2])<.85
        if dining:
            d = far.c[2]-.53
        placed.add(p.key)
        seat = np.array([x,0,d])
        if any(np.linalg.norm(seat-other)<.46 for other in grounded):
            continue
        grounded.append(seat)
        if dining:
            dining_seats.append(seat)
        emit(f'chair_{i}',_chair(x,d),'Grounded timber seat at the observed chair footprint. Slats and stretchers complete the hidden back.')
    if dining_seats:
        _diner(scene,job,survey,axes,far.c,min(dining_seats,key=lambda p:abs(p[0]-far.c[0])))

    vent = next((p for p in items if 'vent' in p.words),None)
    if rear and side and side.c[0]<edge-.86 and rear.c[2]<z-2.25 and side.c[2]>rear.c[2]+.7:
        # Rebuild the envelope as one orthogonal room so diagonal fitted patches
        # and the outer box cannot bury the newly mounted fixtures.
        a = min(side.c[0],edge-1.25)-.085
        b = max(left+width+.84,1.85)
        c,d = rear.c[2]-.114,max(1.65,back+1.72)
        ceiling = np.clip(max([p.c[1] for p in fixtures]+[side.c[1]])+.225,2.78,3.35)
        emit('board_floor',_planks(a,b,c,d),'Bevelled boards with staggered end joints. Board gauge and concealed spans inferred from the indoor floor and room axes.')
        emit('ceiling',_ceiling(a,b,c,d,ceiling,vent),'Shadow joints complete the ceiling grid. Louver size follows the measured grille.' )
        placed.update((side.key,rear.key))
        if vent:
            placed.add(vent.key)
        faces = [('side',a,d,0,-1,d-c),('rear',a,c,1,0,b-a),('opposite',b,c,0,1,d-c),('return',b,d,-1,0,b-a)]
        for i,(name,x0,z0,dx,dz,length) in enumerate(faces):
            local = np.array([[dx,0,-dz],[0,1,0],[dz,0,dx]])
            fittings = []
            for p in fixtures:
                x,_,z = p.c
                if np.argmin(np.abs([x-a,z-c,x-b,z-d])) != i:
                    continue
                u,_,v = (p.c-[x0,0,z0]) @ local
                if -.1<u<length+.1 and abs(v)<.64:
                    p.u = u
                    fittings.append(p)
                    placed.add(p.key)
            door = next((p for p in fittings if p.words & {'door','doorway'}),None)
            if not fittings and name in {'return','opposite'}:
                # Preserve the scale and spacing of the wall-mounted pieces on
                # the two unfilmed returns. Do not introduce any new exit.
                samples = [p for p in fixtures if p.words & {'picture','painting','portrait','artwork','print'}]
                lamps = [p for p in fixtures if p.words & {'lamp','sconce'}]
                for index, u in enumerate(np.arange(.56,length-.26,.91)):
                    if lamps and index % 3 == 1:
                        fittings.append(SimpleNamespace(u=u,c=[0,1.74,0],words={'sconce'}))
                    elif samples:
                        source = samples[index % len(samples)]
                        fittings.append(SimpleNamespace(u=u,c=[0,1.57,0],words={'picture'},size=source.size))
                if any(p.words & {'string','lights','fairy','garland','bulbs'} for p in fixtures):
                    fittings.append(SimpleNamespace(u=0,c=[0,ceiling-.22,0],words={'string'}))
            wall = _wall(length,ceiling,name in {'side','opposite'} and 'brick' in side.words,fittings,door)
            wall.quads = [np.concatenate(wall.quads) @ local.T + [x0,0,z0]]
            emit(name+'_wall',wall,'Fitted wall run with dado panels and cornice. Trim, light spacing and frame placement on unseen returns are inferred from visible walls.')
    for obj in job.get('models',[]):
        if source_id(obj) in placed:
            scene.replace.add(obj['name'])
    for mesh in job.get('meshes',[]):
        name = mesh['name']
        if (report[name]['source'] in placed if name in report else
                any(name.startswith('detail_'+key+'_') for key in placed)):
            scene.replace.add(name)
