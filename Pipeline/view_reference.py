"""Create and validate a camera-matched still before a paid framing repair.

The still controls appearance only. It never enters scene fitting or scoring.
An independent person mask must agree with the projected actor at the same time.
"""
from math import log
import cv2
import numpy as np

import lib
import take_media as media
from camera_audit import same_background
from measure_classes import load_take, pictures

IMAGE_MODEL = 'google/nano-banana-3/edit'


def plate_ratio(w,h):
    # Auto can turn a nonstandard portrait into a landscape composition.
    ratios = [(9,16),(2,3),(3,4),(4,5),(1,1),(5,4),(4,3),(3,2),(16,9),(21,9)]
    x,y = min(ratios,key=lambda r:abs(log(r[0]*h/(r[1]*w))))
    return f'{x}:{y}'


def plate_request(inputs, prompt):
    params = {'image_urls': inputs, 'prompt': prompt, 'aspect_ratio': plate_ratio(lib.W, lib.H),
              'num_images': 1, 'resolution': '2K', 'output_format': 'jpeg'}
    return media.fingerprint([IMAGE_MODEL, params])[:20], params


def submitted_plate(name):
    """A submitted video is tied to its accepted pixels, not the current image model."""
    receipt = media.ROOT / f'raw/retake_{name}.json'
    if receipt.exists() or receipt.with_suffix('.json.pending').exists():
        return lib.raw('photo_check_' + name)
    return None


def pose_anchor(image, source, vertices, subject, focal, shape, reference, mask):
    """For nearby views, place the actual clothing in an editing reference.

    The original and target projections share vertex indices. A similarity
    fit must cover the target silhouette before it can condition the still.
    This image is never substituted for a Blender frame or the scoring mask.
    """
    original = (vertices - source[:3,3]) @ source[:3,:3]
    start,a = lib.project(original,focal)
    end,b = lib.project(subject,focal)
    usable = (a > .01) & (b > .01)
    if np.count_nonzero(usable) < 20:
        return False
    mapping, _ = cv2.estimateAffinePartial2D(start[usable],end[usable],method=cv2.LMEDS)
    if mapping is None:
        return False
    coverage = cv2.warpAffine(mask,mapping,(lib.W,lib.H))
    overlap = lib.iou(coverage>127,shape)
    if overlap < .60:
        return False
    if overlap < .75:
        # Body vertices do not include fitted clothing. Refine the small
        # remaining offset of the garment boundary without stretching limbs.
        try:
            _, inverse = cv2.findTransformECC(shape.view(np.uint8)*255,mask,
                cv2.invertAffineTransform(mapping).astype('f'),cv2.MOTION_AFFINE,
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,25,.0001),None,13)
        except cv2.error as error:
            if error.code == cv2.Error.StsNoConv:
                return False
            raise
        refined = cv2.invertAffineTransform(inverse)
        change = refined[:,:2] @ np.linalg.inv(mapping[:,:2])
        if np.linalg.norm(change - np.eye(2),ord=2) > .15:
            return False
        coverage = cv2.warpAffine(mask,refined,(lib.W,lib.H))
        if lib.iou(coverage>127,shape) < .75:
            return False
        mapping = refined
    # Only the masked actor contributes; source scenery cannot leak in.
    interior = cv2.erode(coverage,np.ones((3,3),np.uint8)) > 252
    sample = cv2.warpAffine(reference,mapping,(lib.W,lib.H))
    image[interior] = sample[interior]
    return True


def target(take, job):
    import run
    name = take['name']
    frame = lib.N // 2
    guide = media.SHOT / f'previz-{name}.mp4'
    saved = submitted_plate(name)
    if saved is not None:
        file = f"assets/photo_{saved['receipt']}.jpg"
        path = media.ROOT / file
        if (not saved['accepted'] or path.is_symlink() or path.resolve().parent != (media.ROOT/'assets').resolve()
                or saved['guide_sha256'] != media.digest(guide) or saved['sha256'] != media.digest(path)):
            raise ValueError('The accepted reference or camera changed after submission.')
        return run.url(file)
    sample = f'tmp/guide_{name}_{frame:03d}.png'
    _, image = next(pictures(guide, [frame]))
    if (media.ROOT / sample).is_symlink():
        raise ValueError('Refusing a linked reference image.')
    actor = next(p for p in job['animated'] if p['name'] == 'dancer')
    vertices = np.load(actor['vertices'], mmap_mode='r')[frame]
    camera = np.array(job['takes'][0]['path'][frame])
    subject = (vertices - camera[:3, 3]) @ camera[:3, :3]
    shape = lib.silhouette(subject.astype('f'), lib.read_ply(actor['ply'])[1], job['focalPixels'])
    x, y, width, height = cv2.boundingRect(shape.view(np.uint8))
    if min(width,height) < 5:
        raise ValueError('No subject in the midpoint of this camera move.')
    bounds = (f'The subject occupies {width/lib.W:.0%} of the image width and {height/lib.H:.0%} of its height. '
              f'The silhouette begins at {x/lib.W:.0%} from the left and {y/lib.H:.0%} from the top. ')
    if y > 0 and y + height < lib.H:
        bounds += (f'This is a FULL LENGTH photograph, including the head, both shoes and the ground below them. '
                   f'Keep {1-(y+height)/lib.H:.0%} of the frame as ground BELOW the shoe soles. Never crop the legs. ')
    mask = cv2.imread(str(media.SHOT / f'masks/{frame:03d}.png'), 0)
    reference = cv2.imread(str(media.ROOT / run.frame(frame)))
    _, source_path = load_take('original')
    original = np.asarray(source_path[frame])
    rotation = camera[:3,:3].T @ original[:3,:3]
    cosine = (np.trace(rotation)-1)/2
    anchored = cosine > np.cos(np.deg2rad(30)) and pose_anchor(
        image,original,vertices,subject,job['focalPixels'],shape,reference,mask)
    if not cv2.imwrite(str(media.ROOT / sample), image):
        raise IOError('Could not save the camera reference frame.')
    contact = (' Keep arms outside carried objects; no elbow or hand passes through a bag.'
               if any('bag' in p['name'] for p in job['animated']) else '')
    prompt = ('Re-light and texture IMAGE 1 in place. One real photograph, identical composition to image 1. '
              'Preserve this exact instant, including which way the face points, the feet and the pose of every arm and leg. '
              + bounds + 'Use images 2 and 3 to restore the actual person, face, hair, clothes, materials and light. '
              'Do not copy their camera or background perspective. Keep the horizon and every silhouette in image 1 in place. '
              'Replace the mannequin with natural human proportions, real skin and garment folds.' + contact +
              ' The camera in image 1 is ' + take['camera'] + '. ' + lib.PROJECT['look'] +
              ' ' + job.get('set_detail', {}).get('lock','') + ' No text, no mannequins, no inserts or borders.')
    inputs = [run.url(sample)]
    if anchored:
        # The original performer is already in this plate. Passing a second
        # picture of the same instant can cause the entire set to be copied.
        prompt = ('Edit the gray surfaces only. Preserve the full-color subject exactly in place. '
                  'Do not move, enlarge, rotate, replace or re-pose this person. Keep the legs, shoes and hands exactly as they are. '
                  + bounds + 'Match the direction of light on this person. Preserve the perspective, horizon and amount of '
                  'open ground at the bottom edge. Render the gray surroundings realistically, including everyone in the '
                  'background. Camera: ' + take['camera'] + '. ' + lib.PROJECT['look'] + ' ' +
                  job.get('set_detail',{}).get('lock','') + ' No text, no clay, no split screens.')
    else:
        inputs.extend([run.url(run.frame(frame)),run.url(run.frame(0))])
    key, params = plate_request(inputs, prompt)
    plate = run.result('photo_' + key, IMAGE_MODEL, params)['images'][0]
    file = f'assets/photo_{key}.jpg'
    if (media.ROOT / file).is_symlink():
        raise ValueError('Refusing a linked reference image.')
    run.fetch([(plate['url'], file)])
    photo = cv2.imread(str(media.ROOT / file))
    h, w = photo.shape[:2]
    if abs(w / h * lib.H / lib.W - 1) > .05:
        raise ValueError('Photographic reference changed the camera aspect ratio.')
    detection = run.result('photo_mask_' + key, 'fal-ai/sam-3-1/image-rle', {
        'image_url': run.url(file), 'prompt': 'person', 'apply_mask': False,
        'return_multiple_masks': True, 'max_masks': 32})
    source = mask > 0
    copied_view = False
    if cosine <= np.cos(np.deg2rad(12)):
        backdrop = same_background(reference,photo,mask)
        copied_view = bool(backdrop and backdrop['copied'])
    masks = detection['rle'] or []
    scores = []
    for code in [masks] if isinstance(masks,str) else masks:
        candidate = cv2.resize(lib.rle_decode(code,w,h).view(np.uint8), (lib.W,lib.H), interpolation=cv2.INTER_NEAREST) > 0
        scores.append((float(lib.iou(shape,candidate)), float(lib.iou(source,candidate))))
    matched, copied = max(scores, default=(0.,0.))
    check = {'frame':frame, 'guide_iou':matched, 'source_iou':copied, 'image':file, 'receipt':key, 'model_id':IMAGE_MODEL,
             'guide_sha256': media.digest(guide), 'sha256':media.digest(media.ROOT / file),
             'actor_projected':bool(anchored), 'source_background_copied':copied_view,
             'accepted':matched >= .60 and matched + .08 >= copied and not copied_view}
    media.store(media.ROOT/f'raw/photo_check_{name}.json',check)
    if not check['accepted']:
        raise ValueError(f'Camera reference rejected before video generation (guide {matched:.2f}, original {copied:.2f}).')
    return run.url(file)
