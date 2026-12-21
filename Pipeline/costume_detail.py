"""Tailoring on the 18,439-point SAM body. All patterns are in anatomical space.

A single material chart moves with the same vertex IDs on every pose. Never refit
from a view or look up nearest points per frame: a hand crossing the shirt must
not pull the placket off the chest. Pattern dimensions below are millimetres.
"""
import json
import re

import numpy as np

from _prop_mesh import Mesh, unit


# SAM surface landmarks: collar to hips, wearer's right to left. The numbers
# on the pattern are cloth coordinates, not distances in any particular pose.
DROP = [18, 53, 92, 136, 188, 246, 311, 389, 469, 551, 610]
FRONT = np.array([
    [7628, 7280, 3507, 2885, 1600, 6014, 6375],
    [7942, 7622, 7276, 5681, 6018, 6380, 6816],
    [8018, 7866, 7388, 5687, 6024, 6385, 6635],
    [7860, 7613, 7384, 7010, 6029, 6271, 6507],
    [7608, 7379, 7261, 7006, 6033, 6157, 6276],
    [7604, 7375, 7255, 5703, 5912, 6160, 6280],
    [7847, 7598, 7250, 5707, 5917, 6403, 6652],
    [7841, 7479, 7245, 5711, 5922, 6290, 6657],
    [7835, 7474, 7094, 5717, 5927, 6295, 6530],
    [7347, 7466, 7236, 5721, 6057, 6187, 6189],
    [7160, 7162, 7163, 5724, 5984, 5986, 5988],
])
BACK = [  # From left side seam around the back to right side seam.
    [6851, 6727, 6123, 5764, 7169, 7748, 7950],
    [6705, 6471, 5974, 5760, 7173, 7644, 7966],
    [6643, 6465, 6117, 5757, 7176, 7535, 7926],
    [6646, 6572, 6115, 5755, 7303, 7655, 7852],
    [6899, 6569, 6112, 5752, 7306, 7658, 7849],
    [6919, 6454, 6226, 5748, 7309, 7547, 7815],
    [6913, 6335, 6104, 5744, 7189, 7434, 7820],
    [6310, 6542, 6441, 5737, 7677, 7685, 7459],
    [6077, 6316, 6323, 5734, 7446, 7453, 7217],
]
# Shoulder seams run over the clavicles and down the shoulder blades.
YOKE = [
    [[6262, 5781, 5775, 6004, 6124, 5975], [6630, 6012, 5881, 6006, 6242, 6239],
     [6857, 6373, 6252, 6248, 6475, 6355], [6892, 6739, 6734, 6612, 6726, 6581],
     [6865, 6882, 6846, 6800, 6839, 6792]],
    [[7507, 5633, 7034, 7165, 7169, 7046], [7869, 7138, 7140, 7287, 7292, 7295],
     [8022, 7629, 7402, 7521, 7525, 7528], [8043, 7949, 7953, 7885, 7771, 7774],
     [8010, 8029, 7997, 7955, 7959, 7962]],
]

# Two skin loops per limb segment; opposing points average out muscle motion.
UPPER_ARM = [
    [[8104, 8108, 8110, 8095, 8096, 8100], [8283, 8255, 8229, 8206, 8210, 8245]],
    [[13272, 13274, 13278, 13281, 13285, 13268], [13418, 13421, 13423, 13459, 13404, 13384]],
]
FOREARM = [
    [[8451, 8487, 8494, 8468, 8414, 8417], [8659, 8663, 8695, 8646, 8651, 8684]],
    [[13619, 13654, 13661, 13637, 13611, 13585], [13841, 13873, 13824, 13855, 13859, 13863]],
]
THIGH = [
    [[11256, 11234, 11239, 11243, 11272, 11252], [11465, 11498, 11502, 11507, 11510, 11431]],
    [[16442, 16421, 16425, 16430, 16434, 16412], [16620, 16684, 16660, 16665, 16669, 16644]],
]
CALF = [
    [[11786, 11791, 11795, 11707, 11711, 11783], [12111, 12065, 12044, 12049, 12078, 12108]],
    [[16953, 16899, 16904, 16941, 16945, 16950], [17267, 17221, 17225, 17230, 17235, 17289]],
]


def _place(origin, axes, pattern):
    return origin[:, None, None] + np.einsum('fij,skj->fski', axes, np.asarray(pattern, np.float32) * .001)


def _circle(n):
    a = np.arange(n, dtype=np.float32) * (2 * np.pi / n)
    return np.cos(a), np.sin(a)


class Chest:
    def __init__(self, body):
        self.grid = body[:, FRONT]
        self.x = unit(self.grid[:, 2, 5] - self.grid[:, 2, 1])
        self.z = unit(np.cross(self.x, body[:, 5681] - body[:, 5707]))
        self.y = np.cross(self.z, self.x)
        self.axes = np.stack((self.x, self.y, self.z), axis=-1)

    def surface(self, x, drop, relief):
        """Bilinear bindings on adjacent sternum, rib and waist landmarks."""
        u, v, depth = np.broadcast_arrays(x / 45 + 3, np.interp(drop, DROP, np.arange(len(DROP))), relief)
        i = np.minimum(u.astype(int), 5)
        j = np.minimum(v.astype(int), len(DROP) - 2)
        a, b = (u - i)[..., None], (v - j)[..., None]
        top = self.grid[:, j, i] * (1 - a) + self.grid[:, j, i+1] * a
        bottom = self.grid[:, j+1, i] * (1 - a) + self.grid[:, j+1, i+1] * a
        normal = self.z.reshape((len(self.z),) + (1,) * u.ndim + (3,))
        return top * (1 - b) + bottom * b + normal * (depth[..., None] * .001)

    def panel(self, mesh, pattern, side=1, thickness=7, roll=2):
        # Each row: drop, inner and outer edges, height of the fold above skin.
        # Roll the two long edges back, retaining a crisp shadow at the seam.
        drop, left, right, relief = np.asarray(pattern, np.float32).T[:, :, None]
        if side < 0:
            left, right = -right, -left
        x = left + (right - left) * [0, .5, 1, 1, .88, .5, .12, 0]
        z = relief + [-thickness, -thickness, -thickness, -1, 0, roll, 0, -1]
        mesh.loft(self.surface(x, drop, z))

    def buttons(self, mesh, drops, radius, offset):
        # Turned rim and shallow recessed centre, aligned to the local shirt slope.
        c, s = _circle(10)
        profile = [(radius * .72, -3), (radius, .6), (radius * .93, 2.5), (radius * .58, 1.8)]
        pattern = [np.column_stack((r*c, r*s, np.full_like(s, z))) for r, z in profile]
        for drop in drops:
            point = self.surface(np.array([0., 0., 0.]), [drop, drop-14, drop+14], offset)
            z = unit(np.cross(self.x, point[:, 1] - point[:, 2]))
            mesh.loft(_place(point[:, 0], np.stack((self.x, np.cross(z, self.x), z), axis=-1), pattern))

    def stand(self, body, shirt):
        # Follow both the throat and nape. The upper front stops below the jaw;
        # the higher rear hugs the back of the neck rather than turning with the chin.
        c, s = _circle(20)
        a = ((1 - c) / 2)[None, :, None]
        rings = []
        for top, ease in [(False, 0), (True, 0), (True, 6), (False, 8)]:
            front = body[:, 1643 if top else 5681]
            back = body[:, 5769 if top else 5764]
            centre = front[:, None] * (1-a) + back[:, None] * a
            rings.append(centre + self.x[:, None] * (s[:, None] * (.072 + ease*.001))
                         + self.z[:, None] * (c[:, None] * (.006 + ease*.001)))
        shirt.loft(np.stack(rings, axis=2), loop=True)
        for side in (-1, 1):
            self.panel(shirt, [(18, 8, 70, 23), (39, 4, 82, 31), (57, 17, 78, 34),
                               (80, 33, 67, 37), (106, 49, 53, 39)], side, 18, 4)

    def shoulders(self, body, cloth, vest, bag_side):
        # The skin above a raised arm is often absent from the voted jacket mask.
        # Fit a separate yoke from the neck seam out to the top of the sleeve.
        offset = np.array([[0, 10], [10, 15], [16, 8], [16, -7], [7, -17], [0, -20]], np.float32)
        for side, anchors in enumerate(YOKE):
            short = vest or side == bag_side
            rings = body[:, anchors[:3 if short else 5]]
            rings += .001 * (self.y[:, None, None] * offset[:, :1] + self.z[:, None, None] * offset[:, 1:])
            rings[:, 0] += self.x[:, None] * (.009 if side else -.009)
            if not short:
                rings[:, -1] += self.x[:, None] * (-.018 if side else .018)
            elif side == bag_side:
                rings[:, -1] += self.x[:, None] * (.016 if side else -.016)
            # Continue the facing and shoulder blade cover into the armhole.
            back = rings[:, :, -1] - .069*self.y[:, None] + .006*self.z[:, None]
            # Keep the extension under the lapel and shoulder strap. Only the
            # outside of the armhole needs to project all the way to the sleeve.
            depth = np.array([.020, .032, .054, .076, .063], np.float32)[:rings.shape[1], None]
            front = rings[:, :, 0] - depth*self.y[:, None] + (depth*.42-.013)*self.z[:, None]
            if short:
                front[:, -1] += self.x * (.018 if side else -.018)
            else:
                front[:, -1] += self.z * .009 - self.y * .014
            rings = np.concatenate((rings, back[:, :, None], front[:, :, None]), axis=2)
            cloth.loft(rings if side else rings[:, :, ::-1])

    def coat(self, body, cloth):
        # Ease through the ribs and flare below the fastener; pad both shoulders.
        front = self.grid[:, [0, 2, 4, 5, 6, 7, 8, 9, 10]]
        back = body[:, BACK]
        ease = np.array([12, 12, 14, 16, 16, 16, 17, 19, 23], np.float32)[:, None, None] * .001
        front += ease * self.z[:, None, None]
        ease[:3] = .026
        back += ease * (self.x[:, None, None] * np.array([1, .8, .35, 0, -.35, -.8, -1])[:, None]
                        - self.z[:, None, None] * np.array([0, .65, 1, 1, 1, .65, 0])[:, None])
        rings = np.concatenate((front, back), axis=2)
        rings[:, 0] += self.y[:, None] * .015
        rings[:, -1] -= self.y[:, None] * .025
        # Below the fastener the skirt hangs from the waist. Attaching it
        # directly to the thighs would alternate its width with each stride.
        hem = rings[:, -2:].reshape(len(body), -1, 3)
        waist = rings[:, 6].mean(1)
        across = unit(body[:, 6335] - body[:, 7434])
        up = unit(np.cross(body[:, 5714] - body[:, 5744], across))
        frame = np.stack((across, up, np.cross(across, up)), axis=2)
        rest = np.median((hem - waist[:, None]) @ frame, axis=0)
        hem[:] = .3 * hem + .7 * (waist[:, None] + rest @ frame.transpose(0, 2, 1))
        cloth.loft(rings[:, :, ::-1])

    def waistcoat(self, body, cloth):
        # A continuous fitted lining closes the gaps that partial SAM votes
        # leave between the armhole, front panels and waistband.
        front = self.grid[:,[2,4,5,6,7,8,9]]
        back = body[:,BACK[1:8]]
        centre = .5*(front[:,:,3] + back[:,:,3])
        for side,i in [(-1,0),(1,-1)]:
            panel = front[:,:,[3,3+side,3+2*side,i]]
            panel += .016*self.z[:,None,None]
            panel[:,:,0] = self.surface(side*np.array([66,46,23,0,0,0,0]),
                                       [92,188,246,311,389,469,551], 11)
            panel[:,:,-1] += .022*side*self.x[:,None]
            flank = back[:,:,:4] if side==1 else back[:,:,3:][:,:,::-1]
            flank = flank + .018*(self.x[:,None,None]*side*np.array([1,.76,.28,0])[:,None] -
                                  self.z[:,None,None]*np.array([0,.85,1,1])[:,None])
            edge = np.concatenate((panel,flank),axis=2)
            inner = edge - .015*unit(edge-centre[:,:,None])
            section = np.concatenate((edge,inner[:,:,::-1]),axis=2)
            cloth.loft(section[:,:,::-1] if side>0 else section)

    def seat(self, body, cloth):
        # A continuous waistband and seat between the two independently
        # swinging thighs. The last loop turns back under the gluteal fold.
        loops = [[5739, 6442, 6552, 6671, 6427, 6307, 6304, 5721, 7581, 7462, 7574, 7686, 7675, 7559],
                 [5734, 6324, 6546, 6432, 6075, 5989, 5986, 5723, 7161, 7158, 7218, 7569, 7681, 7445],
                 [5840, 6322, 6318, 6080, 5994, 5990, 5985, 5724, 7163, 7157, 7153, 7152, 7451, 7447]]
        rings = body[:, loops]
        origin = rings.mean(axis=2, keepdims=True)
        rings += .026 * unit(rings-origin)
        rings[:, 0] += .034*self.y[:, None]
        rings[:, -1] -= .043*self.y[:, None]
        rings[:, -1, [0, 1, -1]] -= .018*self.z[:, None]
        # Share stride deformation with the pelvis rather than stretching
        # the fly fully between two moving legs.
        across = unit(body[:, 6427] - body[:, 7574])
        up = unit(np.cross(body[:, 5721] - body[:, 5739], across))
        frame = np.stack((across, up, np.cross(across, up)), axis=2)
        relative = (rings-origin) @ frame[:, None]
        rest = np.median(relative, axis=0)
        rings += .45 * ((rest-relative) @ frame[:, None].swapaxes(-1, -2))
        cloth.loft(rings)

    def tailoring(self, shirt, cloth, buttons, vest, tux):
        # The exposed shirt front follows the V. On a button-up the placket and
        # its rolled seam continue between the open jacket fronts to the waist.
        if vest:
            self.panel(shirt, [(18, -66, 66, 11), (90, -63, 63, 13), (150, -47, 47, 13),
                               (208, -29, 29, 13), (274, -4, 4, 14)], thickness=14)
            self.panel(cloth, [(244, -11, 11, 16), (300, -55, 55, 17), (365, -63, 63, 18),
                               (435, -65, 65, 18), (520, -61, 61, 17), (548, -40, 40, 15)], thickness=17)
            self.buttons(buttons, [298, 363, 428, 493], 8, 20)
        else:
            self.panel(shirt, [(18, -72, 72, 19), (85, -75, 75, 21), (137, -70, 70, 22),
                               (188, -61, 61, 22), (246, -46, 46, 21), (310, -28, 28, 22),
                               (360, -5, 5, 22)] if tux else [
                               (18, -70, 70, 12), (92, -75, 75, 13), (137, -70, 70, 13),
                               (188, -60, 60, 15), (246, -52, 52, 19), (310, -43, 43, 23),
                               (390, -36, 36, 24), (465, -30, 30, 24)], thickness=15)
            if tux:
                self.panel(shirt, [(401, -3, 3, 20), (450, -21, 21, 23), (482, -32, 32, 23)])
                self.buttons(buttons, [130, 193, 256, 319], 5, 24)
                self.buttons(cloth, [377], 11, 25)
            else:
                self.panel(shirt, [(d, -12, 12, h) for d, h in [(38, 18), (92, 19), (137, 19),
                           (188, 21), (246, 25), (310, 29), (390, 30), (465, 30)]], roll=1)
                self.buttons(buttons, [68, 143, 218], 6, 22)
                self.buttons(buttons, [293, 368, 443], 6, 32)
        for side in (-1, 1):
            if vest:
                self.panel(cloth, [(122, 61, 118, 14), (185, 51, 133, 15), (250, 44, 135, 17),
                                   (310, 40, 135, 17), (390, 40, 135, 18), (460, 47, 132, 17),
                                   (516, 52, 119, 14)], side, 18)
                edge = [(23, 69, 98, 17), (88, 56, 86, 21), (151, 40, 74, 22),
                        (211, 21, 67, 22), (275, 0, 63, 23), (319, 1, 61, 21), (350, 2, 57, 20)]
            else:
                # The return at the gorge cuts an actual notch into the front edge.
                edge = [(18, 65, 101, 28), (62, 70, 119, 31), (98, 68, 123, 33),
                        (111, 65, 97, 34), (126, 62, 131, 35), (188, 51, 113, 34),
                        (246, 35, 89, 33), (310, 20, 57, 33), (365, 3, 9, 32)] if tux else [
                        (18, 68, 98, 27), (72, 71, 116, 31), (119, 65, 124, 34),
                        (129, 63, 96, 34), (149, 61, 128, 36), (188, 54, 118, 36),
                        (246, 47, 100, 35), (311, 40, 81, 35), (389, 32, 59, 34), (480, 24, 28, 33)]
            self.panel(cloth, edge, side, 18, 4)
            seam = [(d, x+1, x+4, h+2) for d, x, _, h in edge[:-1]]
            self.panel(cloth, seam, side, 4, .6)

    def neckwear(self, tie, bow):
        if bow:
            centre = self.surface(np.asarray(0.), 60, 43)
            # Pinched, creased silk wings; their broad ends droop slightly.
            c, s = _circle(12)
            for sign in (-1, 1):
                profile = []
                for x, h, t in [(6, 11, 7), (20, 18, 11), (48, 31, 13), (58, 32, 11), (61, 26, 6)]:
                    profile.append(np.column_stack((np.full_like(s, x*sign), c*h - .11*x,
                                    sign*s*t*(1 - .55*np.exp(-18*c*c)) - .09*x)))
                tie.loft(_place(centre, self.axes, profile))
            self.panel(tie, [(42, -10, 10, 53), (52, -13, 13, 58), (71, -12, 12, 58),
                             (79, -10, 10, 52)], thickness=33, roll=4)
        else:
            self.panel(tie, [(85, -10, 10, 31), (108, -15, 15, 29), (150, -22, 22, 27),
                             (192, -25, 25, 25), (231, -16, 16, 20), (268, -4, 4, 16)], thickness=14, roll=5)
            self.panel(tie, [(30, -22, 22, 32), (54, -26, 26, 42), (83, -15, 15, 39),
                             (94, -11, 11, 34)], thickness=26, roll=6)


def _sleeve(mesh, body, anchors, profile, thigh=None, bias_y=0):
    points = body[:, anchors]
    start, end = points.mean(axis=2).transpose(1, 0, 2)
    axis = unit(end - start)
    across = points[:, 0, 0] - points[:, 0, 3]
    y = unit(np.cross(axis, across))
    x = np.cross(y, axis)
    c, s = _circle(12 if thigh is not None else 10)
    radial = x[:, None] * c[:, None] + y[:, None] * s[:, None]
    t, radius = np.asarray(profile, np.float32).T[:, :, None, None]
    centres = start[:, None, None] + (end-start)[:, None, None] * t
    if bias_y:
        centres += y[:, None, None] * (bias_y * .001)
    if thigh is not None:
        # Correct the medial bias of the two quadriceps loops and grade the
        # pattern once to the wearer's girth, not to each frame's pose.
        girth = np.linalg.norm(points[:, 0] - start[:, None], axis=2)
        radius = radius * (np.median(girth.mean(1)) / .099)
        bias = (.011*x if thigh else .003*x - .014*y)[:, None, None]
        centres += (1-t)*bias + t * (.005*(y-x))[:, None, None]
    mesh.loft(centres + radial[:, None] * (radius * .001))


def _limbs(body, shirt, cloth, rolled, jacket, trousers):
    for side in range(2):
        if rolled:
            # Turned-back shirt, leaving a strip of bare forearm before watch and wrist.
            _sleeve(shirt, body, FOREARM[side], [(-.18, 46), (-.1, 56), (.05, 59), (.12, 54),
                    (.15, 60), (.21, 61), (.51, 56), (.56, 58), (.61, 54), (.62, 43)])
        else:
            _sleeve(shirt, body, FOREARM[side], [(.95, 35), (1, 41), (1.28, 40), (1.31, 38), (1.32, 31)])
        if jacket:
            # Independent rounded elbow returns allow a deep bend without flipping a ring.
            _sleeve(cloth, body, UPPER_ARM[side], [(-1.42, 29), (-1.28, 64), (-1, 80), (-.7, 82),
                    (0, 73), (.68, 66), (.98, 67), (1.19, 63), (1.48, 62), (1.77, 42), (1.88, 21)],
                    bias_y=-9 if side else 2)
            _sleeve(cloth, body, FOREARM[side], [(-.62, 27), (-.5, 51), (-.26, 59), (-.14, 55),
                    (.02, 59), (.45, 53), (1.12, 50), (1.16, 49), (1.18, 41)])
        if trousers:
            _sleeve(cloth, body, THIGH[side], [(-.5, 83), (-.3, 112), (0, 120), (.32, 114),
                    (.58, 104), (.85, 92), (1.17, 84), (1.32, 83), (1.53, 69), (1.64, 35)], side)
            _sleeve(cloth, body, CALF[side], [(-.57, 36), (-.44, 69), (-.26, 74), (-.15, 69),
                    (.04, 72), (.4, 68), (.98, 57), (1.13, 56), (1.15, 54), (1.16, 43)])


def _shoes(body, leather, ground, surface):
    # Foot-local axes track toe-off, not the shin or ground. The last has a
    # flat stepped heel and raised toe box. Mirror the last, never its winding.
    profile = [(-17, -10, 22, -32, 29), (-7, -10, 35, -42, 48), (18, -10, 43, -43, 59),
               (49, -10, 47, -42, 62), (62, -9, 47, -35, 67), (92, -3, 50, -32, 75),
               (119, 0, 54, -34, 60), (156, 1, 57, -36, 43), (193, 1, 56, -36, 32),
               (221, -4, 48, -32, 25), (245, -6, 31, -24, 18), (254, -6, 14, -16, 10)]
    for sign, heel, big, small in [(1, 12340, 13183, 13168), (-1, 17484, 18421, 18349)]:
        origin = body[:, heel]
        z = unit(.55 * body[:, big] + .45 * body[:, small] - origin)
        y = unit(np.cross(z, sign * (body[:, small] - body[:, big])))
        axes = np.stack((np.cross(y, z), y, z), axis=-1)
        last = []
        for depth, offset, w, base, top in profile:
            side = base + (top-base)*.47
            outline = [(-.92*w, base), (.92*w, base), (w, base+3), (w, base+9), (.95*w, base+11),
                       (.96*w, side), (.77*w, top-8), (.36*w, top), (-.36*w, top), (-.77*w, top-8),
                       (-.96*w, side), (-.95*w, base+11), (-w, base+9), (-w, base+3)]
            last.append([(u + sign*offset, v, depth) for u, v in outline])
        shoe = _place(origin, axes, last)
        up = np.array(ground['normal'])
        low = ((shoe-np.array(ground['point'])) @ up).min(axis=(1,2)) - surface
        # Fit the sole, not an ankle joint. Do not glue a lifted foot or a
        # dancing stride to the floor when the shoe is genuinely in the air.
        contact = np.clip((.046-low)/.025, 0, 1)
        shoe += (contact*(.002-low))[:,None,None,None]*up
        leather.loft(shoe)


def _head(body, hair, shades):
    left, right = body[:, 1496], body[:, 4620]
    origin = (left + right) * .5
    x = unit(left - right)
    y = unit(np.cross(origin - (body[:, 234] + body[:, 3039])*.5, x))
    axes = np.stack((x, y, np.cross(x, y)), axis=-1)
    if hair is not None:
        # Swept crown with a high forehead, tapered temples and lower nape.
        c, s = _circle(20)
        edge = 27 + 54*c - 16*s*s
        rings = []
        for level, width, length in [(0, 78, 88), (.07, 87, 99), (.42, 88, 102),
                                     (.70, 81, 93), (.86, 67, 77), (.96, 47, 53), (1, 22, 24)]:
            height = edge + (144 - edge)*level + 6*s*level
            rings.append(np.column_stack((width*s - 7*level, height, length*c - 78)))
        hair.loft(_place(origin, axes, rings))
    if shades is None:
        return
    # Brow rims, inset lenses, bridge and temple arms share one rigid eye frame.
    c, s = _circle(16)
    u = np.sign(c) * abs(c)**.72
    v = np.sign(s) * abs(s)**.72
    for sign in (-1, 1):
        rims = []
        for w, h, d in [(29, 19, 14), (31, 21, 16), (31, 21, 20), (28, 18, 21), (27, 17, 19)]:
            rims.append(np.column_stack((sign*37 + w*u*(1+.09*v), h*v, d - sign*8*u)))
        shades.loft(_place(origin, axes, rims))
        arm = [[(sign*pos + dx, height + dy, depth) for dx, dy in [(-2, -3), (2, -3), (2, 3), (-2, 3)]]
               for pos, height, depth in [(81, -2, -122), (83, 11, -99), (80, 10, -51), (70, 10, 9), (65, 10, 12)]]
        shades.loft(_place(origin, axes, arm))
    bridge = [[(pos, height+dy, 24+dz) for dy, dz in [(-2, -2), (2, -2), (2, 2), (-2, 2)]]
              for pos, height in [(-10, 5), (0, 9), (10, 5)]]
    shades.loft(_place(origin, axes, bridge))


def _comb(body, shell, tucked):
    """Follow the fitted hair shell in a rigid eye/ear frame, never screen space."""
    from scipy.spatial import ConvexHull
    origin = (body[:,1496] + body[:,4620])*.5
    x = unit(body[:,1496] - body[:,4620])
    y = unit(np.cross(origin-.5*(body[:,234]+body[:,3039]),x))
    axes = np.stack([x,y,np.cross(x,y)],axis=-1)
    local = np.median((shell[::8]-origin[::8,None])@axes[::8],axis=0) * 1000
    hull = ConvexHull(local).equations
    normal, offset = hull[:,:3], hull[:,3]
    core = np.array([0,75,-75])
    if np.any(normal @ core + offset >= 0):
        return None
    locks = Mesh()
    if tucked:
        # The segmentation on the far side ends at the ear. Continue it
        # around the occiput with a tucked, under-curled neck silhouette.
        c,s = _circle(30)
        rings = []
        for h,w,depth,z in [(-63,45,19,-125),(-57,64,27,-124),(-42,74,34,-126),
                             (-20,80,42,-129),(16,83,51,-126),(42,81,52,-125),(74,66,37,-124)]:
            rings.append(np.column_stack((w*s,h+8*c+3*np.sin(6*s),z+depth*c)))
        locks.loft(_place(origin, axes, rings))
    # Intersect the actual convex envelope along sweeping meridians. Each
    # varying elliptical profile sits mostly below the surface, like relief.
    u = np.linspace(0,1,20)
    phase = np.linspace(0,2*np.pi,7,endpoint=False)
    for lane in range(-8,9):
        lateral = lane*.107 + (.17 if tucked else .05)*np.sin(np.pi*u)*(1-(lane/9)**2)
        theta = .48 + .025*np.cos(lane) + u*2.62
        direction = unit(np.column_stack((lateral,np.sqrt(1-lateral**2)*np.sin(theta),
                                           np.sqrt(1-lateral**2)*np.cos(theta))))
        denominator = direction @ normal.T
        radius = np.min(-(normal@core+offset)/np.maximum(denominator,1e-7),axis=1)
        surface = core + radius[:,None]*direction
        tangent = unit(np.gradient(surface,axis=0))
        across = unit(np.cross(direction,tangent))
        outward = np.cross(tangent,across)
        width = (.5 + np.sin(u*np.pi)**.6 * (5.5 if tucked else 4.2))[:,None,None]
        thickness = (.42 + 2.15*np.sin(u*np.pi)**.5)[:,None,None]
        sweep = surface[:,None] + across[:,None]*np.cos(phase)[:,None]*width
        sweep += outward[:,None]*(np.sin(phase)[:,None]*thickness-.76)
        locks.loft(_place(origin,axes,sweep))
    return locks


def dress_background(scene, job, survey):
    """Tailor static extras in their *installed* poses, including translated seats."""
    if 'aisle' not in survey.get('layout', {}):
        return
    from lib import read_ply
    guests = [m for m in scene.meshes if m['class']=='person']
    if not guests:
        return
    # These are anatomical vertex IDs on an indexed body, not screen positions.
    # Keep repeated garments in small batches below the worker's per-person
    # decimation threshold so folds and collars survive in distant views.
    bodies = []
    for guest in guests:
        xyz, _ = read_ply(guest['ply'])
        if xyz.shape != (18439,3):
            continue
        transform = np.asarray(guest.get('matrix',np.eye(4)))
        bodies.append(xyz @ transform[:3,:3].T + transform[:3,3])
    if not bodies:
        return
    body = np.asarray(bodies)
    # Scale each pattern around its neck so it also fits smaller or larger
    # figures; do not recalculate the pattern when the viewer changes camera.
    origin = body[:, [5681]]
    scale = np.linalg.norm(body[:,1496]-body[:,4620],axis=1)[:,None,None]/.065
    local = (body-origin)/scale
    hair, fabric, linen = Mesh(), Mesh(), Mesh()
    _head(local,hair,None)
    chest = Chest(local)
    chest.coat(local,fabric)
    chest.shoulders(local,fabric,False,None)
    chest.stand(local,linen)
    for side in (-1,1):
        chest.panel(linen,[(24,1,62,20),(100,1,48,22),(226,1,19,23),(316,1,3,23)],side,12)
        chest.panel(fabric,[(32,67,98,24),(95,57,114,31),(124,54,93,31),(132,55,118,33),
                            (202,38,96,32),(311,5,51,30),(361,1,6,28)],side,14)
    for side in range(2):
        _sleeve(fabric,local,UPPER_ARM[side],[(-1.25,38),(-1,69),(-.45,77),(.87,64),(1.53,57),(1.77,33)])
        _sleeve(fabric,local,FOREARM[side],[(-.55,32),(-.21,59),(.33,55),(1.08,44),(1.16,40)])
    # Silhouettes, not identities. Continue the observed formal wardrobe
    # family on the far bank without inventing a new pose or facial motion.
    for label,layer,shade in [('hair',hair,.33),('formalwear',fabric,.46),('collars',linen,.87)]:
        positions = np.concatenate(layer.vertices,axis=1)
        triangles = np.concatenate(layer.faces)
        if label=='hair':
            eyes = (local[:,1496]+local[:,4620])*.5
            x = unit(local[:,1496]-local[:,4620])
            y = unit(np.cross(eyes-.5*(local[:,234]+local[:,3039]),x))
            axes = np.stack((x,y,np.cross(x,y)),axis=-1)
            q = (positions-eyes[:,None]) @ axes
            # Continue short hair behind the ear, and longer cuts down
            # towards the shoulders, without covering eyes or raised hands.
            length = np.array([.0,.045,.012,.102,.022,.082,.038])[np.arange(len(q))%7]
            q[:,:,1] -= length[:,None]*np.clip((-q[:,:,2]-.071)/.052,0,1)*np.clip((.077-q[:,:,1])/.069,0,1)
            q[:,:,0] *= 1 + .11*np.clip(length[:,None]/.10,0,1)
            positions = eyes[:,None] + q @ axes.transpose(0,2,1)
        vertices = (positions*scale+origin-scene.origin) @ scene.axes
        stride = max(1, 9000//len(triangles))
        for first in range(0,len(body),stride):
            batch = vertices[first:first+stride]
            faces = triangles + layer.count*np.arange(len(batch))[:,None,None]
            scene.indexed(f'guest_{label}_{first:02d}',batch.reshape(-1,3),faces.reshape(-1,3),
                          'Fitted to the installed guest poses; individual hair and garment shapes inferred from the formal dress code.',
                          kind='person')
            scene.meshes[-1]['clay'] = shade
    survey['layout']['aisle']['dressed_guests'] = len(bodies)
def enrich(scene, job, survey):
    """Return additional actor vertex caches only; existing body and layers stay intact."""
    entries = {a['name']: a for a in job.get('animated', [])}
    project = scene.root / 'project.json'
    if 'dancer' not in entries or not project.is_file():
        return []
    look = json.loads(project.read_text()).get('look', '').lower()
    words = set(re.findall('[a-z]+', look))
    vest = bool(words & {'vest', 'waistcoat'})
    tux = 'tuxedo' in words
    if 'shirt' not in words or not (vest or tux or 'blazer' in words):
        return []
    body = np.load(entries['dancer']['vertices'], mmap_mode='r')
    if body.shape[1:] != (18439, 3):
        return []
    shirt, cloth, buttons, tie, hair, shades, leather = (Mesh() for _ in range(7))
    chest = Chest(body)
    jacket = tux and not entries.keys() & {'wardrobe_jacket', 'wardrobe_blazer'}
    if jacket:
        chest.coat(body, cloth)
    if vest:
        chest.waistcoat(body, cloth)
    # Do not build a second sleeve head through an existing shoulder strap.
    bag = next((a for name, a in entries.items() if name.endswith('_shoulder_bag')), None)
    bag_side = None
    if bag:
        centre = np.load(bag['vertices'], mmap_mode='r')[0].mean(0)
        bag_side = int((centre-body[0, 2853]) @ chest.x[0] < 0)
    chest.shoulders(body, cloth, vest, bag_side)
    chest.stand(body, shirt)
    chest.tailoring(shirt, cloth, buttons, vest, tux)
    if 'tie' in words or 'bowtie' in words:
        chest.neckwear(tie, 'bow' in words or 'bowtie' in words)
    if 'pocket square' in look:
        chest.panel(shirt, [(163, 128, 134, 32), (173, 111, 135, 33), (185, 93, 135, 32), (190, 92, 134, 27)])
        chest.panel(cloth, [(181, 89, 135, 35), (193, 89, 135, 34)], thickness=19)
    trousers = 'trousers' in words and 'wardrobe_trousers' not in entries
    if trousers:
        chest.seat(body, cloth)
    _limbs(body, shirt, cloth, 'rolled sleeves' in look, jacket, trousers)
    if 'loafers' in words or trousers and not any('shoe' in name for name in entries):
        _shoes(body, leather, job['ground'], .04 if 'aisle' in survey['layout'] else .0)
    _head(body, hair if 'hair' in words and 'wardrobe_hair' not in entries else None,
          shades if 'sunglasses' in words and not any('glasses' in name for name in entries) else None)
    extra = []
    for part, mesh, colour in [('shirt', shirt, (.86, .79, .69) if 'cream' in words else (.92, .90, .87)),
                               ('suiting', cloth, (.012, .022, .065) if 'navy' in words else (.016, .015, .018)),
                               ('buttons', buttons, (.025, .022, .021) if vest else (.91, .86, .79)),
                               ('neckwear', tie, (.021, .018, .022)), ('hair', hair, (.033, .018, .014)),
                               ('sunglasses', shades, (.015, .012, .011)), ('loafers', leather, (.012, .011, .014))]:
        if mesh.count:
            entry = mesh.save(scene.folder, 'costume_' + part, np.asarray(colour, np.float32))
            entry['class'] = 'dancer'
            extra.append(entry)
    base_hair = entries.get('wardrobe_hair') or next((m for m in extra if m['name']=='costume_hair'), None)
    if base_hair:
        locks = _comb(body, np.load(base_hair['vertices'],mmap_mode='r'), 'tucked' in words or 'bob' in words)
        if locks:
            item = locks.save(scene.folder,'costume_hair_sweep',np.array([.033,.018,.014]))
            item.update({'class':'dancer','clay':.38})
            extra.append(item)
    return extra
