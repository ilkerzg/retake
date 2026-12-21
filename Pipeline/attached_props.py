"""Fit observed accessories once, then carry closed meshes with the stabilized body.

RETAKE_PROJECT/raw/accessories.json contains sparse source-pixel observations. Output
raw/attached_props.json is a sidecar: the caller merges its animated list into the shot.
Dimensions, occluded surfaces and contact between observations are estimates, not scans.
"""
import json
import os
import re
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from _prop_mesh import Mesh, rounded, unit
from _prop_views import STEP, Views, bounds


def frame(up, forward):
    y = unit(up)
    x = unit(np.cross(y, forward))
    return np.stack((x, y, np.cross(x, y)), axis=-1)


def typical(values):
    return float(np.median(values))


class Attachment:
    def __init__(self, views, joints, kind, side, observations):
        self.views, self.joints, self.kind, self.obs = views, joints, kind, observations
        self.mesh = Mesh()
        self.report = {}
        self.up = unit(joints['neck'] - (joints['left-hip'] + joints['right-hip']) / 2)
        self.front = unit(np.cross(joints['left-shoulder'] - joints['right-shoulder'], self.up))
        self.left = np.cross(self.up, self.front)
        anchor = {'phone': 'middle-third-joint', 'pocket_phone': 'hip', 'shoulder_bag': 'acromion',
                  'towel': 'acromion', 'watch': 'wrist', 'ring': 'ring-third-joint'}[kind]
        if side == 'unknown':
            side = min(('left', 'right'), key=lambda s: self.miss(joints[f'{s}-{anchor}']))
        self.side = side
        self.sign = 1 if side == 'left' else -1
        self.report.update(side=side, anchor=anchor)

    def j(self, name):
        return self.joints[f'{self.side}-{name}']

    def miss(self, path):
        return typical([np.linalg.norm(self.views.project(f, path[f])[0] - (box[:2] + box[2:]) / 2)
                        for f, box in self.obs])

    def span(self, path, axis):
        return typical([(b[axis+2] - b[axis]) * self.views.project(f, path[f])[1] / self.views.focal
                        for f, b in self.obs])

    def handset(self, centre, basis, length):
        w, h = .485 * length, length
        self.mesh.slab(centre, basis, (w, h, .009), .010, .002)
        self.mesh.slab(centre + .0045 * basis[:, :, 2], basis, (w - .006, h - .007, .001), .008, .00035, .5)
        self.report['size_m'] = [w, h, .0095]

    def phone(self):
        # A point near the palm and an ear landmark constrain a call. The screen
        # faces the head, not the source camera. When the hand pulls away, use
        # the palm's own axes, with no filtering of the fingers or wrist.
        palm, ear = self.j('middle-third-joint'), self.j('ear')
        other = self.joints['right-ear' if self.side == 'left' else 'left-ear']
        distal = palm - self.j('wrist')
        across = self.j('index-third-joint') - self.j('pinky-third-joint')
        inside = self.sign * unit(np.cross(distal, across))
        distance = np.linalg.norm(ear - palm, axis=1)
        call = np.clip((.205 - distance) / .055, 0, 1)[:, None]
        inward = unit(other - ear)
        # Allow for the curled fingers between the MCP and the case. Roll
        # toward the knuckle line, but keep the screen against the cheek.
        lower = palm + call * .033 * inward + (1 - call) * .023 * inside
        top = ear - .011 * inward
        direction = call * (top - lower) + (1 - call) * distal
        grip = self.sign * unit(np.cross(direction, across))
        basis = frame(direction, call * (.65 * inward + .35 * grip) + (1 - call) * grip)
        x, y, z = basis.transpose(2, 0, 1)
        # Infer one rigid device from visible (often partially occluded) boxes.
        # A full handset fitted to the visible rectangle alone would be too small.
        a, b = np.meshgrid(np.linspace(-.2425, .2425, 19), np.linspace(-.5, .5, 37))
        samples = np.stack([a.ravel(), b.ravel()], 1)
        lengths, lateral, lift = np.meshgrid(np.linspace(.135, .17, 8), np.arange(-.018, .013, .005),
                                              np.arange(.028, .063, .005))
        length, dx, dy = lengths.ravel(), lateral.ravel(), lift.ravel()
        losses = []
        for f, box in self.obs:
            origin = lower[f] + self.sign * dx[:, None] * x[f] + dy[:, None] * y[f]
            points = origin[:, None] + length[:, None, None] * (samples @ basis[f, :, :2].T) + .0045 * z[f]
            uv, depth = self.views.project(f, points)
            surface = self.views.body_depth(f)
            ix, iy = np.rint(uv / STEP).astype(int).transpose(2, 0, 1)
            visible = (ix >= 0) & (ix < surface.shape[1]) & (iy >= 0) & (iy < surface.shape[0]) & (depth > .05)
            visible[visible] &= depth[visible] < surface[iy[visible], ix[visible]]
            losses.append([np.mean(np.abs(bounds(p[m]) - box)) if m.any() else np.inf for p, m in zip(uv, visible)])
        cost = np.median(losses, axis=0) + 250 * abs(length - .15) + 150 * abs(dx) + 120 * abs(dy - .046)
        if not np.isfinite(cost).any():
            raise ValueError('No handset pose visible at the observed hand')
        i = np.argmin(cost)
        centre = lower + self.sign * dx[i] * x + dy[i] * y
        self.handset(centre, basis, float(length[i]))
        self.report.update(attachment='hand with ear proximity constraint', ear_constraint_frames=int((call >= .5).sum()),
                           palm_to_centre_m=typical(np.linalg.norm(centre - palm, axis=1)),
                           assumption='Rigid rounded handset; finger clearance, concealed edges and aspect ratio inferred.')
        near = call[:, 0] >= .5
        if near.any():
            local = np.einsum('fi,fij->fj', ear[near] - centre[near], basis[near])
            gap = np.linalg.norm(np.maximum(0, abs(local) - np.asarray(self.report['size_m']) / 2), axis=1)
            self.report['ear_landmark_to_case_median_m'] = typical(gap)

    def pocket_phone(self):
        # A pocket is not a hand. Fit an outward-facing tangent plane to the
        # pelvis, with its lower edge tucked into the hip rather than exposed.
        hip = self.j('hip')
        outward = unit(self.j('hip') - (self.joints['left-hip'] + self.joints['right-hip']) / 2)
        clouds = []
        for f, _ in self.obs:
            q = self.views.body[f] - hip[f]
            clouds.append(q[np.linalg.norm(q, axis=1) < .20])
        best = np.inf
        for theta in np.linspace(.15, 1.35, 21):
            pelvis = frame(self.up, np.cos(theta) * outward + np.sin(theta) * self.front)
            sections = [(q @ pelvis[f]).T for q, (f, _) in zip(clouds, self.obs)]
            normal = pelvis[:, :, 2]
            for rise in np.linspace(-.02, .15, 18):
                # The torso tapers above the hip. Measure the shell at this
                # pocket height instead of projecting the widest hip radius.
                slices = [z[(abs(x) < .06) & (abs(y - rise) < .024) & (z > 0)] for x, y, z in sections]
                support = [np.percentile(s, 92) for s in slices if len(s)]
                if not support:
                    continue
                proposed = hip + (typical(support) - .005) * normal + rise * self.up
                loss = self.miss(proposed + .017 * self.up)
                if loss < best:
                    best, centre, axis = loss, proposed, frame(self.up + .20 * normal, normal)
        if not np.isfinite(best):
            raise ValueError('No body surface at pocket')
        self.handset(centre, axis[:, :, [1, 0, 2]] * [-1, 1, 1], float(np.clip(self.span(centre, 0), .125, .17)))
        self.report['attachment'] = 'pelvis; pocket depth and concealed portion inferred'

    def shoulder(self):
        bag = self.kind == 'shoulder_bag'
        neck, acromion = self.joints['neck'], self.j('acromion')
        outward = self.sign * self.left
        breadth = typical(np.sum((acromion - neck) * outward, axis=1))
        # Fit how far across the shoulder the strap or cloth rests. Estimate
        # the drape's clearance from body sections, not from image-space depth.
        def location(offset):
            return acromion + (offset - breadth) * outward
        def score(offset):
            mid = location(offset) - .15 * self.up + (.075 if bag else .092) * self.front
            return typical([abs(self.views.project(f, mid[f])[0][0] - (b[0] + b[2]) / 2) for f, b in self.obs])
        offset = min(np.linspace(.60 * breadth, .98 * breadth, 20), key=score)
        shoulder = location(offset)
        width = .034 if bag else float(np.clip(self.span(shoulder, 0), .060, .125))
        profiles = []
        for f, _ in self.obs:
            local = (self.views.body[f] - shoulder[f]) @ np.stack([outward[f], self.up[f], self.front[f]], 1)
            section = local[(abs(local[:, 0]) < width * .5 + .01) & (abs(local[:, 2]) < .18) & (local[:, 1] < .075)]
            y, z = section[:, 1:].T
            top = np.percentile(y, 99)
            ridge = typical(z[y > top - .015])
            profiles.append([top, ridge, *[np.max(z[abs(y - h) < .025]) for h in (0, -.07, -.15)],
                             *[np.min(z[abs(y - h) < .025]) for h in (0, -.07, -.15)]])
        top, ridge, z0, z1, z2, back0, back1, back2 = np.median(profiles, axis=0)
        clear = .024 if bag else .016
        z2 += clear
        # Fit the lower edge in the source. A cropped bag only constrains its
        # visible handle; its volume below the picture is an explicit prior.
        def bottom_error(drop):
            end = shoulder - drop * self.up + z2 * self.front
            return typical([abs(self.views.project(f, end[f])[0][1] - b[3]) for f, b in self.obs])
        drop = min(np.linspace(.17, .52, 71), key=bottom_error)
        if bag:
            drop = max(.19, drop * .94)
        depth = max(.115, z2 + .02)
        path = [[-drop, depth - .036 if bag else z2 + .009], [-.15, z2], [-.07, z1 + clear], [0, z0 + clear],
                [top + clear, ridge], [0, back0 - clear], [-.07, back1 - clear], [-.15, back2 - clear],
                [-drop if bag else -.205, .036 - depth if bag else back2 - clear]]
        path = np.array(path)
        distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        curve = CubicSpline(distance, path, bc_type='natural')
        t = np.linspace(0, distance[-1], 49)
        yz, tangent = curve(t), unit(curve(t, 1))
        thick = .005 if bag else .016
        edge = rounded(width, thick, .42 * thick)
        # Add intermediate knots along the broad faces to give the towel folds.
        if not bag:
            flat = np.linspace(-width / 2 + thick / 2, width / 2 - thick / 2, 24)
            row = np.column_stack((flat[::-1], np.full_like(flat, thick / 2)))
            edge = np.concatenate((edge[:6], row, edge[6:18], -row, edge[18:]))
            edge[:, 1] += .003 * np.sin(edge[:, 0] * 6 * np.pi / width)
        normal = np.stack((tangent[:, 1], -tangent[:, 0]), 1)
        local = yz[:, None] + normal[:, None] * edge[:, 1, None]
        points = (shoulder[:, None, None] + self.left[:, None, None] * edge[:, 0, None]
                  + self.up[:, None, None] * local[..., :1] + self.front[:, None, None] * local[..., 1:])
        if bag:
            # A soft bag wraps around the sleeve. Both handle ends stay
            # inward at the gussets; the middle bows out past the elbow.
            reach = np.maximum(*[np.sum((self.j(bone)-shoulder)*outward,axis=1)
                                 for bone in ('elbow','wrist')])
            stand_off = float(np.percentile(reach,95)) + .106
            def wrap(z):
                u = np.clip((np.abs(z)-.043)/max(.03,depth-.079),0,1)
                return (stand_off-.067)*u*u*(3-2*u)
            flare = np.clip((-yz[:,0]-.09)/(drop-.09),0,1)
            flare = flare*flare*(3-2*flare)
            points += .033*flare[None,:,None,None]*outward[:,None,None]
            centre = shoulder - drop*self.up + stand_off*outward
            # Sew a hollow canvas tote rather than a solid block. The folded
            # gussets and sag at the lip share the handle's two stitch points.
            a = np.arange(48)*np.pi/24
            z = np.sign(np.cos(a))*abs(np.cos(a))**.63
            x = np.sign(np.sin(a))*abs(np.sin(a))**.51
            sag = np.clip(1 - (z*(depth+.032)/(depth-.036))**2, 0, 1)
            def section(h, size, fullness, inset=0):
                ripple = .005*np.sin(10*z + h*12)*np.sin(a)**2
                lateral = x*(fullness+ripple-inset) - .009*np.exp(-(x/.28)**2)*x
                front = z*((depth+.032)*size-inset)
                y = h - .027*sag*np.clip(1+h/.24, 0, 1) - .007*(1-z*z)
                return np.stack([lateral-self.sign*wrap(front),y,front],-1)
            def canvas(rows, shade):
                basis = np.stack((self.left, self.up, self.front), axis=2)
                self.mesh.loft(centre[:,None,None] + np.einsum('spk,fjk->fspj', rows, basis), shade)
            rim = [(-.25,.97,.052),(-.17,1.01,.055),(-.08,1.02,.046),(-.027,1.,.038),(.008,1.,.036)]
            canvas([section(-.276,.83,.034),section(-.273,.93,.047)] +
                   [section(*q) for q in rim] + [section(*q,.004) for q in reversed(rim)], 1.)
            canvas([section(-.02,1.,.038),section(-.019,1.01,.04),section(.008,1.01,.038),
                    section(.009,1.,.033),section(-.02,1.,.034)], .88)
            self.report['assumption'] = 'Only the visible strap and rim constrain the inferred bag below the crop.'
        self.mesh.loft(points)
        self.report.update(attachment='shoulder drape', width_m=width, front_drop_m=float(drop))

    def band(self):
        watch = self.kind == 'watch'
        wrist = self.j('wrist')
        across = self.j('index-third-joint') - self.j('pinky-third-joint')
        if watch:
            along = unit(wrist - self.j('elbow'))
            centre = min([wrist - d * along for d in np.linspace(.01, .065, 12)], key=self.miss)
            width, thickness = .021, .004
        else:
            # A ring is not necessarily on the ring finger. Choose one
            # phalanx for the whole shot, not a nearest joint per frame.
            candidates = []
            for digit in ('index','middle','ring','pinky'):
                base = self.j(digit+'-third-joint')
                axis = self.j(digit+'-second-joint') - base
                for fraction in np.linspace(.16,.72,9):
                    point = base + fraction*axis
                    candidates.append((self.miss(point), digit, point, axis))
            _, digit, centre, axis = min(candidates,key=lambda c:c[0])
            along = unit(axis)
            self.report['anchor'] = digit+'-third-joint'
            width, thickness = .007, .002
        basis = frame(along, self.sign * np.cross(across, along))
        sizes = []
        for f, _ in self.obs:
            x, y, z = ((self.views.body[f] - centre[f]) @ basis[f]).T
            r = np.hypot(x, z)
            sample = r[(abs(y) < width) & (r < (.055 if watch else .016))]
            if len(sample):
                sizes.append(np.percentile(sample, 85))
        radius = float(np.clip(typical(sizes), .023, .042) if watch else np.clip(typical(sizes), .008, .013))
        self.mesh.band(centre, basis, radius, width, thickness)
        if watch:
            dorsal = basis[:, :, 2]
            self.mesh.slab(centre + radius * dorsal, basis, (.039, .039, .010), .019, .002)
            self.mesh.slab(centre + (radius + .005) * dorsal, basis, (.032, .032, .002), .0159, .0006, .4)
        self.report.update(attachment='forearm' if watch else 'ring finger (inferred)', radius_m=radius)


def main():
    root = Path(os.environ['RETAKE_PROJECT']).resolve()
    raw = root / 'raw'
    evidence = raw / 'accessories.json'
    objects = json.loads(evidence.read_text())['objects'] if evidence.exists() else []
    result = dict(animated=[], report=[], skipped=[], validation={
        'method': 'Visible projected bounding boxes against the stabilized body, source camera only.',
        'pixel_spacing': STEP, 'limitations': 'No scene occlusion, collision simulation or independent held-out measurements.'})
    if objects:
        views = Views(root, json.loads((root / 'shot.json').read_text()))
        names = json.loads((raw / 'body_shot_000.json').read_text())['result']['metadata']['keypoint_names']
        tracks = np.load(root / 'assets/joints_shot.npy')
        if tracks.shape != (len(views.camera), len(names), 3) or len(views.body) != len(tracks):
            raise ValueError('Camera, stabilized joints and body must cover the same frames and joint order')
        joints = dict(zip(names, tracks.transpose(1, 0, 2)))
        directory = root / 'assets/attached_props'
        directory.mkdir(exist_ok=True)
    for n, obj in enumerate(objects):
        kind, text = obj['kind'], obj['description']
        if kind == 'phone' and re.search(r'\bpocket\b', text, re.I):
            kind = 'pocket_phone'
        if kind == 'other' and re.search(r'\bring\b', text, re.I) and re.search(r'\b(hand|finger)\b', text, re.I):
            kind = 'ring'
        build = {'phone': Attachment.phone, 'pocket_phone': Attachment.pocket_phone, 'watch': Attachment.band,
                 'ring': Attachment.band, 'shoulder_bag': Attachment.shoulder, 'towel': Attachment.shoulder}.get(kind)
        obs = []
        for item in obj['observations']:
            f, box = item['frame'], np.asarray(item['box'], float)
            if 0 <= f < len(tracks) and box.shape == (4,) and np.isfinite(box).all():
                box = np.clip(box, 0, np.tile(views.size, 2))
                if (box[:2] < box[2:]).all():
                    obs.append((f, box))
        if not build or not obs:
            result['skipped'].append(dict(id=obj['id'], reason='unsupported kind' if not build else 'no valid observations'))
            continue
        prop = Attachment(views, joints, kind, obj['side'], obs)
        build(prop)
        checks, colour = views.assess(prop.mesh, obs, text)
        overlap = typical([c['box_iou'] for c in checks])
        if overlap == 0:
            result['skipped'].append(dict(id=obj['id'], reason='insufficient agreement with the body attachment',
                                          observations=checks))
            continue
        name = f'prop_{n:02d}_{kind}'
        result['animated'].append(prop.mesh.save(directory, name, colour))
        result['report'].append(dict(id=obj['id'], name=name, kind=kind, frames=len(tracks), observations=checks,
                                     reconstruction='estimated solid from sparse boxes and stabilized anatomy',
                                     median_visible_box_iou=overlap, colour_source='source swatch' if colour is not None else 'clay',
                                     **prop.report))
    (raw / 'attached_props.json').write_text(json.dumps(result, indent=1, allow_nan=False))
    print(f"Attached {len(result['animated'])} estimated accessories; skipped {len(result['skipped'])}.")


if __name__ == '__main__':
    main()
