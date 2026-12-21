"""Check requested vs. delivered viewpoint, independently of the generation prompt.

Use simultaneous pose observations in the source, the target camera transform,
and the final video. A small silhouette change alone is not a camera failure:
e.g. a shoulder-up shot can occupy the same area from many viewpoints.
"""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

import lib
from face_motion import face_coordinates, camera_data
from measure_classes import load_take, pictures, video_info
from take_media import store

ROOT = Path(lib.ROOT)


def angle(a, b):
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=1), -1, 1)))


def viewpoint(name, camera, original):
    src = ROOT / 'raw/landmarks_source.npz'
    dst = ROOT / f'raw/landmarks_{name}.npz'
    if not (src.exists() and dst.exists()):
        return None
    with np.load(src) as a, np.load(dst) as b:
        f = np.rint(np.arange(len(b['points'])) * float(a['fps']) / float(b['fps'])).astype(int)
        f = f[f < min(len(camera), len(original), len(a['points']))]
        source = a['points'][f]
        final = b['points'][:len(f)]
    valid = np.isfinite(source[:, 1, 0]) & np.isfinite(final[:, 1, 0])
    if (ROOT / 'raw/face_performance.json').exists():
        valid &= ~np.isin(f, lib.raw('face_performance').get('unobserved_frames', []))
    if valid.sum() < max(12, len(f) // 3):
        return None
    src_axis = face_coordinates(source[valid])[1][:, :, 2]
    dst_axis = face_coordinates(final[valid])[1][:, :, 2]
    g = f[valid]
    rotation = camera[g, :3, :3].transpose(0, 2, 1) @ original[g, :3, :3]
    expected = np.einsum('fij,fj->fi', rotation, src_axis)
    requested = angle(src_axis, expected)
    observed = angle(src_axis, dst_axis)
    error = angle(expected, dst_axis)
    # For an arc, score the part that is supposed to differ from the source.
    moved = requested >= 25
    return {'frames': int(len(g)), 'separated_frames': int(moved.sum()),
            'requested_change_degrees': float(np.median(requested)),
            'observed_change_degrees': float(np.median(observed)),
            'target_error_degrees': float(np.median(error)),
            'source_like_share': float(np.mean((observed[moved] < 12) & (error[moved] > 20))) if moved.any() else None}


def same_background(source, result, mask):
    """Count stationary, distinctive features outside the source performer.

    Near-identical framing is meaningful only with evidence across multiple
    image regions, not a cluster on one face, a logo, or a repeated texture.
    """
    h,w = source.shape[:2]
    scale = min(1.,600/max(h,w))
    size = (round(w*scale),round(h*scale))
    allowed = cv2.resize(mask,size,interpolation=cv2.INTER_NEAREST)
    allowed = cv2.bitwise_not(cv2.dilate(allowed,np.ones((15,15),np.uint8)))
    orb = cv2.ORB_create(1200,edgeThreshold=16)
    def features(image):
        grey = cv2.cvtColor(cv2.resize(image,size,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
        return orb.detectAndCompute(grey,allowed)
    left,a = features(source)
    right,b = features(result)
    if a is None or b is None or min(len(a),len(b)) < 30:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(a,b,k=2)
    near = total = 0
    regions = set()
    for match,other in matches:
        if match.distance >= .78*other.distance:
            continue
        total += 1
        x,y = left[match.queryIdx].pt
        u,v = right[match.trainIdx].pt
        if (u-x)**2+(v-y)**2 <= (.02*max(size))**2:
            near += 1
            regions.add((int(4*x/size[0]),int(4*y/size[1])))
    return {'near':near,'matches':total,'regions':len(regions),
            'copied':near >= 30 and near >= total*.5 and len(regions)>=4}


def background(name,camera,original):
    """An actor can fit two masks while the whole set is still the source."""
    film = ROOT/'shot'/f'retake_{name}.mp4'
    _,count,fps = video_info(film)
    rotation = camera[:,:3,:3].transpose(0,2,1) @ original[:,:3,:3]
    change = np.degrees(np.arccos(np.clip((np.trace(rotation,axis1=1,axis2=2)-1)/2,-1,1)))
    times = np.rint(np.linspace(.06,.91,7)*(count-1)).astype(int)
    frames = np.rint(times*lib.PROJECT['framesPerSecond']/fps).astype(int)
    samples = [(int(i),int(f)) for i,f in zip(times,frames) if f<len(change) and change[f]>=12]
    if len(samples)<3:
        return None
    results = []
    images = pictures(film,[i for i,_ in samples])
    for (_,f),(_,result) in zip(samples,images):
        mask = cv2.imread(str(ROOT/'shot/masks'/f'{f:03d}.png'),0)
        source = cv2.imread(str(ROOT/'shot/frames'/f'{f:03d}.jpg'))
        if source is None or mask is None:
            raise ValueError(f'Missing source or actor mask at frame {f}')
        evidence = same_background(source,result,mask)
        if evidence:
            results.append(dict(evidence,frame=f))
    return {'frames':results, 'requested_frames':len(samples),
            'copied_frames':sum(r['copied'] for r in results)}


def verdict(body, face, backdrop=None):
    if backdrop and backdrop['copied_frames'] >= max(3,.6*backdrop['requested_frames']):
        return 'Background features stayed at the original positions despite a substantial camera move.'
    requested = body.get('found_person_against_previz_iou_median')
    reference = body.get('found_person_against_original_iou_median')
    sufficient = body.get('person_frames_identified', 0) >= 4 and requested is not None and reference is not None
    if sufficient and reference >= .6 and reference - requested > .15:
        return 'The subject matches the original framing much more closely than the requested camera.'
    if (face and face['separated_frames'] >= max(24, body['frames_returned'] * .4)
            and face['source_like_share'] > .5 and face['observed_change_degrees'] < .4 * face['requested_change_degrees']
            and (not sufficient or requested - reference < .08)):
        return 'The face retained the source viewpoint through most of the requested camera move.'
    if sufficient and requested < .35 and reference < .35:
        return 'The subject does not align with either camera.'
    return None


def audit(name):
    body = lib.raw('measure_' + name)
    _, original = camera_data('original')
    _, pose = load_take(name)
    face = viewpoint(name, np.asarray(pose), original)
    backdrop = background(name,np.asarray(pose),original)
    result = {'take': name, 'face_direction': face, 'background':backdrop,
              'centre_residual': body.get('centre_residual'), 'warning': verdict(body, face, backdrop)}
    store(ROOT / f'raw/camera_audit_{name}.json', result)
    return result


if __name__ == '__main__':
    for name in sys.argv[1:]:
        print(json.dumps(audit(name), allow_nan=False))
