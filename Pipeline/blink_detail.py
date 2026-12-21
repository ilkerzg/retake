"""Remove brief model-only closures, never invent an eye from a different view."""
import cv2
import numpy as np

import lib
from face_motion import face_coordinates, signals

EYES = ((33,133,468),(362,263,473))


def aperture(points):
    face, axes, _ = face_coordinates(points)
    state = signals(face)
    lids = np.stack([state['lid_left'],state['lid_right']],axis=1)
    if np.isfinite(lids).all(axis=1).sum() < .65*len(lids):
        return None
    baseline = np.nanpercentile(lids,75,axis=0)
    if min(baseline) < .065:
        return None
    return lids / baseline, axes[:,:,2]


def visible(points, direction):
    valid = np.isfinite(points).all(axis=(1,2)) & (direction[:,2] > .77)
    for low,high,_ in EYES:
        centre = .5*(points[:,low,:2]+points[:,high,:2])
        width = np.linalg.norm(points[:,low,:2]-points[:,high,:2],axis=1)
        margin = np.minimum(centre, [lib.W,lib.H]-centre).min(axis=1)
        valid &= (width >= 17) & (margin >= width)
    return valid


def plan(source, target, unobserved):
    """Find two-sided references with matching direction, size and gaze."""
    n = len(target)
    a, b = aperture(source[:n]), aperture(target)
    if a is None or b is None:
        return []
    actual, _ = a
    eyes, direction = b
    valid = visible(target, direction)
    gaze = []
    for low,high,pupil in EYES:
        width = np.linalg.norm(target[:,low,:2]-target[:,high,:2],axis=1)
        axis = target[:,pupil,:2] - .5*(target[:,low,:2]+target[:,high,:2])
        gaze.append(axis / np.maximum(width[:,None],1))
    observed = (actual.mean(axis=1) > .76) & (actual.min(axis=1) > .61)
    observed &= ~np.isin(np.arange(n), unobserved)
    opening = eyes.mean(axis=1)
    closed = np.flatnonzero((opening < .52) & (eyes.max(axis=1)<.66))
    usable = (opening >= .68) & (eyes.min(axis=1) > .55)
    repairs = []
    for event in np.split(closed, np.where(np.diff(closed)>1)[0]+1):
        if not 2 <= len(event) <= 6:
            continue
        first,last = map(int,event[[0,-1]])
        if first < 1 or last+1 >= n or not np.all(observed[first-1:last+2]):
            continue
        left = next((i for i in range(first-1,max(-1,first-7),-1) if usable[i]),None)
        right = next((i for i in range(last+1,min(n,last+7)) if usable[i]),None)
        if left is None or right is None or right-left>11 or not valid[left:right+1].all():
            continue
        if not observed[left:right+1].all() or np.min(direction[left:right+1]@direction[left]) < .975:
            continue
        if any(np.linalg.norm(g[left]-g[right]) > .15 for g in gaze):
            continue
        repairs.append((left,right))
    return repairs


def excess_frames(source, target, unobserved, intervals):
    """Trim the leading/trailing closed frames of otherwise genuine blinks.

    Use only an open donor on the same side of the blink. Never bridge
    across a real closure or modify the reference's closed frames.
    """
    actual = aperture(source[:len(target)])[0]
    eyes, direction = aperture(target)
    recorded = actual.mean(axis=1)
    opening = eyes.mean(axis=1)
    clear = visible(target, direction)
    clear &= ~np.isin(np.arange(len(target)),unobserved)
    clear &= (recorded > .79) & (actual.min(axis=1) > .65)
    for left,right in intervals:
        clear[left+1:right] = False
    closed = np.flatnonzero(recorded < .71)
    edits = {}
    for blink in np.split(closed,np.where(np.diff(closed)>1)[0]+1):
        if not 2 <= len(blink) <= 6 or not np.any(opening[blink]<.52):
            continue
        for edge,step in [(blink[0],-1),(blink[-1],1)]:
            frames = []
            for distance in range(1,7):
                i = int(edge)+distance*step
                if not 0 <= i < len(target) or not clear[i]:
                    break
                if opening[i] >= .64 and eyes[i].min() > .54:
                    for f in frames:
                        if direction[i]@direction[f] > .985:
                            edits[f] = i
                    break
                if opening[i] < .55:
                    frames.append(i)
    return edits


def timing(tracks, overlap):
    """Viewpoint and nods change apparent aperture even with both eyes open.
    Compare closures relative to nearby open eyes, without warping the clock.
    """
    radius = round(.42 * lib.PROJECT['framesPerSecond'])
    def normalized(t):
        lids = (t['lid_left']+t['lid_right'])*.5
        measured = np.where(overlap,lids,np.nan)
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(measured,radius,mode='edge'),2*radius+1)
        baseline = np.nanpercentile(windows[overlap],85,axis=1)
        return lids[overlap]/np.maximum(.01,baseline)
    source, raw, revised = map(normalized,tracks)
    closed = source < .72
    if not closed.any() or min(np.std(v) for v in (source,raw,revised)) < .01:
        return None
    def score(x):
        other = x < .72
        return float(2*np.sum(closed & other)/(closed.sum()+other.sum()))
    return {'correlation':[float(np.corrcoef(source,v)[0,1]) for v in (raw,revised)],
            'closure_f1':[score(v) for v in (raw,revised)]}


def restored(before, after, intervals, edges):
    """Every selected blink must be gone; nearby real closures must survive."""
    unedited = np.ones(len(before),bool)
    for start,end in intervals:
        region = slice(start+1,end)
        unedited[region] = False
        if not np.all(after[region].mean(axis=1) > .52):
            return False
    for i in edges:
        unedited[i] = False
        if not after[i].mean() > .52:
            return False
    protected = unedited & (before.mean(axis=1) < .48)
    return bool(np.all(after[protected].mean(axis=1) < .63))


def basis(q, low, high):
    pt, end = q[[low,high],:2]
    u,v = end-pt
    return (pt+end)*.5, np.array([[u,-v],[v,u]],dtype=np.float32)


def donors(movie, points, intervals, edges):
    """Keep only the small eye crops needed to look ahead across a blink."""
    capture = cv2.VideoCapture(str(movie))
    patches = {}
    needed = {i for interval in intervals for i in interval}.union(edges.values())
    try:
        for i in range(max(needed)+1):
            if not capture.grab():
                raise ValueError('Incomplete blink reference')
            if i not in needed:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                raise ValueError('Missing blink reference')
            for low, high, _ in EYES:
                centre, axes = basis(points[i],low,high)
                margin = np.ceil(np.linalg.norm(axes[0])*1.05)
                x,y = np.maximum(np.floor(centre-margin).astype(int),0)
                w,h = np.ceil(centre+margin).astype(int)
                patches[i,low] = (frame[y:h,x:w].copy(),centre-[x,y],axes)
    finally:
        capture.release()
    return patches


def restore(frame, points, i, left, right, patches):
    # Two nearby observations of the *same* rendered person. Move them by
    # their canthi, not by the pupil that disappears during a blink.
    progress = (i-left)/(right-left) if left != right else 0
    for low,high,_ in EYES:
        centre, axes = basis(points[i],low,high)
        width = np.linalg.norm(axes[0])
        x,y = np.maximum(np.floor(centre-.79*width).astype(int),0)
        x1,y1 = np.ceil(centre+.79*width).astype(int)
        region = frame[y:y1,x:x1]
        h,w = region.shape[:2]
        a,b = np.linalg.inv(axes)
        dx = np.arange(x,x+w,dtype=np.float32)-centre[0]
        dy = np.arange(y,y+h,dtype=np.float32)[:,None]-centre[1]
        u = dx*a[0]+dy*a[1]
        v = dx*b[0]+dy*b[1]
        radius = np.hypot(u/.69,(v+.035)/.40)
        mask = np.clip((1-radius)*2.5,0,1)
        def sample(index):
            image, anchor, rotation = patches[index,low]
            grid = u[:,:,None]*rotation[:,0]+v[:,:,None]*rotation[:,1]+anchor.astype(np.float32)
            return cv2.remap(image,grid,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        combined = sample(left)
        if left != right:
            combined = cv2.addWeighted(combined,1-progress,sample(right),progress,0)
        ring = (radius > .92) & (radius < 1.08)
        offset = np.median(region[ring].astype(np.float32)-combined[ring],axis=0)
        mask = (mask*mask*(3-2*mask))[:,:,None]
        region[:] = np.rint(region+mask*(np.clip(combined.astype(np.float32)+offset,0,255)-region))
