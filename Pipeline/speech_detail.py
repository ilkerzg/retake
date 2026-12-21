"""Recover flattened speech or spurious blinks using visible, same-time evidence.

Only for high-confidence, time-matched views of the same person. Reproject
in head coordinates and keep the generated head, camera, skin and lighting.
Do not composite across a profile, a detection gap or a hand occlusion.
"""
from pathlib import Path
import subprocess

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

import blink_detail
import lib
import take_media as media
from face_motion import camera_data, face_coordinates, signals

LIPS = [61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146,
        78,191,80,81,82,13,312,311,310,415,308,324,318,402,317,14,87,178,88,95]


def unobstructed(name, hands, points, scale):
    job, camera = camera_data(name)
    pose = camera[:len(points)]
    local = (hands[:len(points)] - pose[:,None,:3,3]) @ pose[:,:3,:3]
    xy = local[:,:,:2] * [1,-1] * job['focalPixels'] / -local[:,:,2:3] + np.asarray(job['size'])/2
    xy *= np.asarray([lib.W,lib.H]) / job['size']
    separation = np.linalg.norm(xy - points[:,13:14,:2], axis=-1).min(axis=1)
    return separation > .62 * scale


def plan(name, source, target):
    count = len(target)
    source = source[:count]
    if not count or len(source) != count:
        return None
    src, a, sa = face_coordinates(source)
    dst, b, sb = face_coordinates(target)
    good = (sa > 36) & (sb > 36) & (a[:,2,2] > .67) & (b[:,2,2] > .67)
    good &= (a[:,:,2] * b[:,:,2]).sum(axis=1) > .4
    good &= ~np.isin(np.arange(count), lib.raw('face_performance')['unobserved_frames'])
    if good.sum() < .55 * count:
        return None
    labels = lib.raw('body_shot_000')['result']['metadata']['keypoint_names']
    fingers = [i for i,s in enumerate(labels) if any(k in s for k in ('-thumb-', '-index-', '-middle-', '-ring-', '-pinky-', '-wrist'))]
    hands = np.load(media.ROOT/'assets/joints_shot.npy', mmap_mode='r')[:, fingers]
    good &= unobstructed('original',hands,source,sa) & unobstructed(name,hands,target,sb)
    if good.sum() < .5 * count:
        return None
    first, last = signals(src), signals(dst)
    before, returned = first['mouth'][good], last['mouth'][good]
    # Require strong speech in the original AND clear amplitude loss. A
    # different facial pose or a brief closed mouth is not a reason to edit.
    if (np.percentile(before,90) < .10 or np.mean(before > .07) < .3 or
            np.mean(returned > .07) >= .5 * np.mean(before > .07)):
        return None
    strength = np.minimum(distance_transform_edt(good)*.25,1.)
    # Preserve the subject's stable proportions, not each generated lip gap.
    width = np.clip(np.median(last['width'][good])/np.median(first['width'][good]),.90,1.1)
    projected = (src[:,LIPS] * [width,1,1] @ b.transpose(0,2,1))[:,:,:2] * [1,-1] * sb[:,None,None]
    def anchor(ring):
        return .5 * ring[:,5] + .25 * (ring[:,0]+ring[:,10])
    current = target[:,LIPS,:2]
    projected += (anchor(current) - anchor(projected))[:,None]
    return strength,source[:,LIPS,:2],current,projected,sb,target[:,2,:2]


def transfer(frame, original, record, i):
    strength, reference, current, projected, span, nose = record
    if not strength[i]:
        return False
    # Fit the inverse map of a curved patch. A single affine transform cannot
    # account for the change in visibility between opposite cheeks. Penalize
    # curvature to keep open and closed lips stable at the corners.
    centre = projected[i].mean(axis=0)
    u,v = ((projected[i]-centre)/span[i]).T
    design = np.column_stack((np.ones(len(u)),u,v,u*u,u*v,v*v))
    coefficients = np.linalg.solve(design.T@design + np.diag([0,0,0,.018,.018,.018]), design.T@reference[i])
    if np.linalg.det(coefficients[1:3]) <= 0:
        return False
    both = np.vstack((current[i],projected[i]))
    radius = max(2,round(.055*span[i]))
    start = np.floor(both.min(axis=0)).astype(int)-4*radius
    end = np.ceil(both.max(axis=0)).astype(int)+4*radius
    if (start<0).any() or (end>frame.shape[1::-1]).any():
        return False
    x,y = start
    w,h = end-start
    patch = frame[y:y+h,x:x+w]
    u = ((np.arange(x,x+w,dtype=np.float32)-centre[0])/span[i])[None,:,None]
    v = ((np.arange(y,y+h,dtype=np.float32)-centre[1])/span[i])[:,None,None]
    c = coefficients.astype(np.float32)
    grid = c[0]+u*(c[1]+u*c[3]+v*c[4])+v*(c[2]+v*c[5])
    sample = cv2.remap(original,grid.astype(np.float32,copy=False),None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    outline = cv2.convexHull(np.rint(both-start).astype(np.int32))
    mask = cv2.fillConvexPoly(np.zeros((h,w),np.uint8),outline,1)
    distance = cv2.distanceTransform(1-mask,cv2.DIST_L2,5)
    ring = (distance >= 1.4*radius) & (distance <= 2.8*radius)
    # Use nearby skin rather than matching teeth, stubble or the mouth cavity.
    offset = np.median(patch[ring].astype(np.float32)-sample[ring],axis=0)
    weight = np.clip(1-distance/(2.3*radius),0,1)
    # Keep the target nose in front of the upper lip on downward views.
    delta = centre - nose[i]
    length = np.linalg.norm(delta)
    if length <= radius:
        return False
    direction = delta/length
    below = ((np.arange(w)+x-nose[i,0])*direction[0] + (np.arange(h)[:,None]+y-nose[i,1])*direction[1])
    weight *= np.clip(below/(1.8*radius),0,1)
    weight = (weight*weight*(3-2*weight)*strength[i])[:,:,None]
    colour = np.clip(sample.astype(np.float32) + offset, 0,255)
    patch[:] = np.rint(patch + weight*(colour-patch))
    return True


def render(video, result, dst, mouth, blinks, edges):
    source = cv2.VideoCapture(str(media.ROOT/'segment.mp4')) if mouth else None
    if blinks:
        patches = blink_detail.donors(video,dst,blinks,edges)
        repairs = {i:(left,right) for left,right in blinks for i in range(left+1,right)}
        repairs.update((i,(j,j)) for i,j in edges.items())
    target = cv2.VideoCapture(str(video))
    cmd = ['ffmpeg','-v','error','-y','-nostdin','-f','rawvideo','-pix_fmt','bgr24','-s',f'{lib.W}x{lib.H}',
           '-framerate',str(lib.PROJECT['framesPerSecond']),'-i','-','-an','-c:v','libx264','-threads','3',
           '-pix_fmt','yuv420p','-crf','15','-movflags','+faststart',str(result)]
    changed = 0
    try:
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as writer:
            for i in range(len(dst)):
                valid,frame = target.read()
                if not valid or frame.shape[:2] != (lib.H,lib.W):
                    raise ValueError('Mismatched speaker frames')
                if mouth:
                    ok,reference = source.read()
                    if not ok or frame.shape != reference.shape:
                        raise ValueError('Mismatched speaker reference')
                    changed += transfer(frame,reference,mouth,i)
                elif i in repairs:
                    blink_detail.restore(frame,dst,i,*repairs[i],patches)
                    changed += 1
                writer.stdin.write(frame.data)
            writer.stdin.close()
            if writer.wait() or target.grab():
                raise ValueError('The speaker timeline does not match the rendered film.')
    finally:
        if source is not None:
            source.release()
        target.release()
    return changed


def quality(source, native, candidate, blinks=None, edges=()):
    # Re-detected independently on fal, not scored on the deformation field.
    tracks = [signals(face_coordinates(points)[0]) for points in (source[:len(native)], native, candidate)]
    valid = np.isfinite([t['mouth'] for t in tracks])
    overlap = valid.all(axis=0)
    overlap &= ~np.isin(np.arange(len(native)), lib.raw('face_performance')['unobserved_frames'])
    if overlap.sum() < .60*len(native) or valid[2].sum() < valid[1].sum() - 2:
        return {'accepted':False, 'reason':'Insufficient shared face tracking'}
    def scores(*channels):
        original, raw, revised = [np.mean([t[k][overlap] for k in channels], axis=0) for t in tracks]
        if np.std(original) < .003:
            return None
        return [float(np.corrcoef(original,x)[0,1]) if np.std(x) >= .003 else None for x in (raw,revised)]
    mouth = scores('mouth')
    lids = scores('lid_left','lid_right')
    checks = [scores(key) for key in ('brow_left','brow_right')]
    if blinks:
        checks.append(mouth)
        before = blink_detail.aperture(native)
        after = blink_detail.aperture(candidate)
        if before is None or after is None or not blink_detail.restored(before[0],after[0],blinks,edges):
            return {'accepted':False,'reason':'Eyelid event verification failed'}
        timing = blink_detail.timing(tracks,overlap)
        if (not timing or timing['closure_f1'][1] <= timing['closure_f1'][0] or not lids
                or None in lids or lids[1] <= lids[0]):
            return {'accepted':False,'reason':'No improvement in blink timing and closed frames'}
        improved = timing['correlation']
    else:
        timing = None
        checks.extend([scores('lid_left'),scores('lid_right')])
        improved = mouth
    accepted = (improved is not None and improved[1] is not None and improved[1] >= .5
                and (improved[0] is None or improved[1]-improved[0] >= .12)
                and all(not v or v[0] is None or (v[1] is not None and v[1]>=v[0]-.1) for v in checks))
    return {'accepted':accepted, 'mouth':mouth, 'blink':lids, 'timing':timing,'frames_compared':int(overlap.sum())}


def recover(name, raw, native_track, targets, upload, track):
    """Return a replacement only after scoring the actual encoded movie."""
    root = media.ROOT
    original = root/'raw/landmarks_source.npz'
    timed = raw.name == f'timed_{name}.mp4'
    with np.load(original) as a, np.load(native_track) as b:
        source, native = a['points'], b['points']
    if len(native) > len(source):
        return raw
    # Only one targeted intervention and one extra encode. Preserve the
    # measured time correction if adjacent eyes are the only thing needed.
    mouth = None if timed else plan(name,source,native)
    hidden = lib.raw('face_performance')['unobserved_frames']
    blinks = [] if mouth else blink_detail.plan(source,native,hidden)
    if not mouth and not blinks:
        return raw
    kind = 'speech' if mouth else 'eyes'
    report = root / f'raw/{kind}_{name}.json'
    dest = root / f'assets/{kind}_{name}.mp4'
    key = media.fingerprint([media.digest(p) for p in (raw,original,native_track,targets,Path(__file__),
        Path(blink_detail.__file__),root/'segment.mp4',root/'raw/face_performance.json',
        root/'assets/joints_shot.npy',root/f'takes/{name}.json')])
    if report.exists():
        earlier = lib.raw(kind+'_'+name)
        if earlier['key'] == key:
            if not earlier['accepted']:
                return raw
            if dest.exists() and media.digest(dest) == earlier['sha256']:
                return dest
    edges = blink_detail.excess_frames(source,native,hidden,blinks) if blinks else {}
    pending = dest.with_suffix('.new.mp4')
    try:
        changed = render(raw,pending,native,mouth,blinks,edges)
        if not changed:
            media.store(report,{'key':key,'accepted':False,'frames_changed':0})
            return raw
        pending.replace(dest)
    finally:
        pending.unlink(missing_ok=True)
    digest = media.digest(dest)
    url = upload(str(dest.relative_to(root)))
    track('face_track.py',name+'.'+kind,url,digest,targets)
    with np.load(root/f'raw/landmarks_{name}.{kind}.npz') as candidate:
        stats = quality(source,native,candidate['points'],blinks,edges)
    media.store(report,dict(stats,key=key,sha256=digest,frames_changed=changed,frames_total=len(native),
                            clock_matched=timed,blink_intervals=blinks,blink_edges=sorted(edges)))
    return dest if stats['accepted'] else raw
