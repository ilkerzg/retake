"""Write an offline review of the project's declared takes, using one comparison player."""
import json
import math
import os
from html import escape
from pathlib import Path
from urllib.parse import quote


TITLES = {'side_right': 'Right side', 'side_left': 'Left side', 'arc_right': 'Arc to the side',
          'high_right': 'High angle', 'orbit': 'Orbit', 'behind': 'From behind', 'wide': 'Wide',
          'top': 'Top down', 'low_left': 'Low angle'}
REFERENCES = {'segment': 'Same-moment source video and three original stills',
              'frames': 'Three original stills, no reference video',
              'later': 'Later footage and three stills from the original moment',
              'performance': 'Synchronized face video and three original stills'}


def title(take):
    name = take['name']
    return take.get('title') or TITLES.get(name, name.replace('_', ' ').capitalize())


def group(take):
    return (take.get('group') or '').strip() or ('Archived' if take.get('archived') else '')


def takes(project):
    seen = set()
    for take in project.get('takes', []):
        name = take['name']
        if name and Path(name).name == name and name not in seen:
            seen.add(name)
            yield take


def stamp(path):
    try:
        info = path.stat()
    except FileNotFoundError:
        return 0
    return info.st_mtime_ns if info.st_size else 0


def review_warning(root, name):
    since = stamp(root / 'shot' / f'retake_{name}.mp4')
    return report(root / 'raw' / f'camera_audit_{name}.json', since).get('warning')


def primary_finals(root, project):
    source = stamp(root / 'segment.mp4')
    for take in takes(project):
        if group(take) or review_warning(root, take['name']):
            continue
        final = root / 'shot' / f'retake_{take["name"]}.mp4'
        updated = stamp(final)
        if updated and updated >= max(source, stamp(root / 'shot' / f'previz-{take["name"]}.mp4')):
            yield title(take), final


def scene_grids(root, project):
    """Publish only comparisons assembled from the current shot and cameras."""
    current = [t for t in takes(project) if not group(t)]
    source = max(stamp(root/'segment.mp4'),stamp(root/'project.json'),stamp(root/'shot.json'))
    names = [t['name'] for t in current]
    guides = [stamp(root/'shot'/f'previz-{n}.mp4') for n in names]
    if guides and min(guides) and stamp(root/'shot/guides_grid.mp4') >= max(source,max(guides)):
        yield 'White scene', 'guides_grid'
    pair = project.get('detail_comparison') or {}
    new, old = pair.get('current'), pair.get('previous')
    if new in names and old in {t['name'] for t in takes(project) if group(t)} and not review_warning(root,new):
        dates = [stamp(root/'shot'/name) for name in (f'previz-{old}.mp4', f'previz-{new}.mp4', f'retake_{new}.mp4')]
        if min(dates) and stamp(root/'shot/rebuild_grid.mp4') >= max(source,max(dates)):
            yield 'Before and after', 'rebuild_grid'


def grid_current(root, project):
    grid = stamp(root / 'shot/takes_grid.mp4')
    if not grid or grid < stamp(root / 'project.json'):
        return False
    if grid < stamp(root / 'segment.mp4'):
        return False
    found = False
    for take in takes(project):
        if group(take):
            continue
        name = take['name']
        previz = stamp(root / 'shot' / f'previz-{name}.mp4')
        final = stamp(root / 'shot' / f'retake_{name}.mp4')
        if max(previz, final, stamp(root / 'raw' / f'camera_audit_{name}.json')) > grid:
            return False
        if final and final >= previz and not review_warning(root, name):
            found = True
    return found


def report(path, since=0):
    """Optional reports can be absent or still being written during a render."""
    updated = stamp(path)
    if not updated or updated < since:
        return {}
    try:
        data = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def metric(data, key, fmt='.2f', unit=''):
    value = data.get(key)
    if number(value):
        return format(value, fmt) + unit


def facts(rows):
    items = ''.join(f'<div><dt>{escape(key)}</dt><dd>{escape(value)}</dd></div>'
                    for key, value in rows if value is not None)
    return f'<dl>{items}</dl>' if items else ''


def camera_notes(camera, take):
    keys = []
    for key in camera.get('keys') or take.get('keys') or []:
        if len(key) < 3 or not all(map(number, key[:3])):
            continue
        text = f'F{key[0]:g} · {key[1]:g}° around, {abs(key[2]):g}° ' + ('up' if key[2] >= 0 else 'down')
        if len(key) > 3 and number(key[3]):
            text += f', {key[3]:g} m away'
        keys.append(text)
    height = camera.get('height_above_ground_m')
    if height and len(height) == 2 and all(map(number, height)):
        keys.append(f'Height {height[0]:.2f}–{height[1]:.2f} m')
    if not keys:
        return ''
    return '<details><summary>Previz camera</summary>' + '<br>'.join(keys) + '</details>'


def diagnostics(raw, take, since):
    name = take['name']
    body = report(raw / f'measure_{name}.json', since)
    classes = report(raw / f'classes_{name}.json', since)
    people = classes.get('people') or {}
    face = report(raw / f'performance_{name}.json', since)
    scores = facts([
        ('Final vs. previz', metric(body, 'found_person_against_previz_iou_median')),
        ('Final vs. original', metric(body, 'found_person_against_original_iou_median')),
        ('Previz vs. original', metric(body, 'previz_against_original_person_iou_median')),
    ])
    tracking = facts([
        ('Tracked vs. previz · IoU', metric(body, 'iou_median')),
        ('Best alignment · frames', metric(body, 'time_shift_frames', '+g')),
        ('Frames without a track', metric(body, 'frames_without_person', 'g')),
        ('Tracker', str(body['tracker_status']).replace('_', ' ') if body.get('tracker_status') else None),
        ('Extra person area in final', metric(people, 'invented_share_median', '.1%')),
        ('Missing previz person area', metric(people, 'missing_share_median', '.1%')),
    ])
    expression = ''
    if face or take.get('references') == 'performance':
        expression = '<h3>Face motion</h3>'
        if face:
            expression += facts([('Mouth correlation', metric(face, 'mouth_correlation') or 'Unavailable'),
                                 ('Blink correlation', metric(face, 'blink_correlation') or 'Unavailable'),
                                 ('Brow correlation', metric(face, 'brow_correlation') or 'Unavailable'),
                                 ('Smile correlation', metric(face, 'smile_correlation') or 'Unavailable'),
                                 ('Frame coverage', metric(face, 'coverage', '.1%') or 'Unavailable')])
            expression += '<p>Compared with the original at the same moments. Correlations range from −1 to 1; they do not establish identity or lip sync.</p>'
        else:
            expression += '<p>No face comparison available.</p>'
    result = '<h3>Person overlap · median IoU</h3>' + (scores or '<p>No silhouette comparison available.</p>')
    if scores:
        result += '<p>1 means perfect overlap. Similar outlines can come from different cameras.</p>'
    if tracking:
        result += '<details><summary>Tracking and person masks</summary>' + tracking + '</details>'
    audit = report(raw / f'camera_audit_{name}.json', since)
    angle = audit.get('face_direction') or {}
    residual = audit.get('centre_residual') or {}
    stats = facts([('Requested face direction change', metric(angle, 'requested_change_degrees', '.1f', '°')),
                   ('Observed face direction change', metric(angle, 'observed_change_degrees', '.1f', '°')),
                   ('3D body · short-term RMS', metric(residual, 'guide_combined_rms_px', '.2f', ' px')),
                   ('Final subject · short-term RMS', metric(residual, 'combined_rms_px', '.2f', ' px'))])
    if stats:
        result += '<details><summary>Motion measurements</summary>' + stats + '<p>Direction comes from visible facial landmarks. Motion compares the centre of the projected body with the final silhouette on the same frames. It includes fast gestures and changes in clothing or bag position.</p></details>'
    warning = '<p role="note"><strong>Check framing:</strong> ' + escape(audit['warning']) + '</p>' if audit.get('warning') else ''
    return warning + expression + result + camera_notes(report(raw / f'take_{name}.json'), take)


def scene_report(root, project, primary):
    raw = root / 'raw'
    world = report(root / 'world.json')
    scene = report(raw / 'scene_detail.json')
    props = report(raw / 'attached_props.json')
    face = report(raw / 'face_performance.json')
    wardrobe = report(raw / 'wardrobe.json')
    ground = report(raw / 'world_metrics.json').get('ground') or {}
    shot = report(raw / 'shot_metrics.json')
    camera = shot.get('original_camera') or {}
    fit, steady = shot.get('dancer_against_mask') or {}, shot.get('steadying') or {}
    rows = [('Source clip', Path(project['source']).name if project.get('source') else None),
            ('Start time', metric(project, 'start_seconds', 'g', ' s'))]
    registration = report(raw / 'registered_stage.json')
    if registration:
        rows += [('Stage registration · body vs. source IoU', metric(registration, 'median_iou')),
                 ('Registration samples', str(len(registration.get('sample_frames', []))))]
    finished = report(raw / 'set_detail.json')
    summary = finished.get('summary', {})
    inventory = ''
    if summary:
        rows += [(label, f'{summary[key]:,}') for key,label in (
            ('source_views','Source views surveyed'), ('observations','Observations across views'),
            ('segmented','Observations with a mask'), ('registered','Observations placed in 3D'),
            ('multi_view_tracks','Groups seen in multiple views'), ('static_parts','Static scene parts'),
            ('animated_parts','Animated layers'), ('new_static_triangles','Triangles added to the set'),
            ('supported_guests','Guest poses fitted to supports'), ('inferred_seats','Inferred seats with stand-ins'))
                 if summary.get(key)]
        aisle = finished.get('layout',{}).get('aisle',{})
        if aisle.get('seating_floor',0) < 0:
            rows += [('Seating below runway datum', f"{-aisle['seating_floor']:.2f} m"),
                     ('Inferred palms beyond the recorded view', metric(aisle,'inferred_palms','g')),
                     ('Guests with fitted clothing',metric(aisle,'dressed_guests','g'))]
        details = []
        assumptions = set()
        for d in finished.get('details',[]):
            if d.get('assumption') and 'displacement_ground_m' not in d and d['assumption'] not in assumptions:
                details.append(d)
                assumptions.add(d['assumption'])
        if details:
            entries = ''.join(f'<li><strong>{escape(d["name"].removeprefix("detail_").replace("_"," ").capitalize())}</strong> · {escape(d["assumption"])}</li>' for d in details)
            inventory = f'<details><summary>What was measured and what was inferred</summary><ul>{entries}</ul></details>'
    elif 'models' in world:
        replaced = set(scene.get('replace_models', []))
        rows.append(('Base objects retained', str(sum('left_out' not in model and model['name'] not in replaced for model in world['models']))))
    for data, key, label in [(props, 'animated', 'Animated props'), (wardrobe, 'animated', 'Hair and clothing layers')]:
        if isinstance(data.get(key), list):
            rows.append((label, str(len(data[key]))))
    if number(face.get('frames_detected')) and number(face.get('frames_total')):
        rows.append(('Source face detected', f"{face['frames_detected']} of {face['frames_total']} frames"))
    rows.extend([('Source camera turn', metric(camera, 'turns_degrees', '.1f', '°')),
                 ('End distance from start', metric(camera, 'ends_m_from_start', '.2f', ' m')),
                 ('Median reprojection error', metric(camera, 'miss_px_median', '.2f', ' px')),
                 ('Ground estimate', ground.get('method')),
                 ('Estimated camera height', metric(ground, 'camera_height_m', '.2f', ' m')),
                 ('Body vs. source mask · IoU', metric(fit, 'iou_median')),
                 ('Body inside source mask', metric(fit, 'body_inside_mask_median', '.1%')),
                 ('Frames fitted', metric(fit, 'frames_fitted', 'g')),
                 ('Body never visible', metric(steady, 'share_of_body_never_in_the_picture', '.1%')),
                 ('Visible body smoothing', metric(steady, 'seen_parts_smoothed_over_frames', 'g', ' frames')),
                 ('Unseen body smoothing', metric(steady, 'unseen_parts_smoothed_over_frames', 'g', ' frames'))])
    for key, label in [('in_the_picture_cm', 'Visible'), ('outside_the_picture_cm', 'Unseen')]:
        before = metric(steady.get('shake_before') or {}, key)
        after = metric(steady.get('shake_after') or {}, key)
        if before and after:
            rows.append((label + ' body shake · RMS', f'{before} → {after} cm'))
    if len(primary) > 1:
        consistency = report(raw / 'consistency.json', max(stamp(root / 'shot' / f'retake_{n}.mp4') for n in primary))
        if set(consistency.get('takes') or []) == primary:
            baseline = (consistency.get('for_scale') or {}).get('two_different_things_of_one_kind_same_take') or {}
            rows += [('Same object across takes · median ΔE', metric(consistency.get('between_takes_delta_e') or {}, 'median', '.1f')),
                     ('Different objects of the same kind · median ΔE', metric(baseline, 'median', '.1f'))]
    data = facts(rows)
    if not data:
        return ''
    return f'''<details class="card scene"><summary>Current scene and source tracking</summary>
<p>These estimates describe the current reconstruction. Observations can repeat across views. Hidden surfaces and body parts are inferred.</p>{data}{inventory}</details>'''


BASE_CSS = '''
:root { color-scheme: light dark; --bg:#f5f5f7; --surface:white; --ink:#1d1d1f; --muted:#62626a;
  --line:#dedee3; --accent:#0063c4; --wash:#f0f0f4; font:15px/1.45 -apple-system,BlinkMacSystemFont,system-ui,sans-serif; }
@media(prefers-color-scheme:dark){ :root { --bg:#151517; --surface:#222226; --ink:#f5f5f7; --muted:#b2b2bb;
  --line:#414146; --accent:#75bcff; --wash:#303035; } }
* { box-sizing:border-box; }
[hidden] { display:none !important; }
body { background:var(--bg); color:var(--ink); margin:0 auto; max-width:1500px; padding:24px clamp(14px,3vw,44px); overflow-wrap:anywhere; }
h1,h2,h3,p { margin:0; }
h1 { font-size:clamp(23px,2.3vw,32px); letter-spacing:-.03em; line-height:1.2; }
h2 { font-size:20px; letter-spacing:-.02em; }
h3 { font-size:15px; margin:18px 0 6px; }
p { color:var(--muted); font-size:14px; margin:5px 0; }
a { color:var(--accent); text-decoration:none; }
a:hover { text-decoration:underline; }
:focus-visible { outline:3px solid var(--accent); outline-offset:3px; }
header,.bar { display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; }
header { margin-bottom:20px; }
.card { background:var(--surface); border:1px solid var(--line); border-radius:18px; padding:18px; min-width:0; }
video { display:block; width:100%; background:#000; border-radius:12px; }
.tag { color:var(--muted); font-size:12px; font-weight:650; text-transform:uppercase; letter-spacing:.06em; margin-bottom:4px; }
.button,button,select { background:var(--surface); color:var(--ink); border:1px solid var(--line); border-radius:10px;
  font:inherit; font-weight:550; cursor:pointer; min-height:40px; padding:8px 12px; }
.button { color:var(--accent); display:inline-block; }
button:hover:not(:disabled),.button:hover,select:hover { background:var(--wash); text-decoration:none; }
button:disabled { opacity:.38; cursor:default; }
'''

GALLERY_CSS = '''
.picker { display:flex; gap:6px; flex:1 1 330px; min-width:0; max-width:530px; }
select { flex:1; min-width:0; text-overflow:ellipsis; }
button { font-size:21px; line-height:1; width:42px; }
main { display:grid; grid-template-columns:minmax(0,1fr) clamp(300px,26vw,360px); align-items:start; gap:20px; }
.viewer { width:100%; max-width:max(540px,calc((100svh - 205px) * var(--ratio))); justify-self:center; padding:0 10px 8px; }
.clips { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); text-align:center; align-items:center; font-size:clamp(12px,1.2vw,15px); font-weight:600; }
.clips>* { padding:12px 1px; }
.viewer .bar { margin:6px 4px 0; font-size:14px; gap:6px; }
.viewer p,.panel p { font-size:13px; }
.panel h2+p { margin-top:8px; }
summary { font-weight:600; cursor:pointer; color:var(--ink); }
details { margin-top:16px; font-size:14px; color:var(--muted); }
details[open] summary { margin-bottom:8px; }
dl { margin:0; font-size:14px; font-variant-numeric:tabular-nums; }
dl div { display:flex; justify-content:space-between; gap:8px; padding:6px 0; border-bottom:1px solid var(--line); }
dt { color:var(--muted); }
dd { color:var(--ink); text-align:right; font-weight:600; margin:0; }
.scene dl { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr)); gap:0 32px; }
.scene li { margin:8px 0; }
.exports { display:flex; flex-wrap:wrap; gap:8px; }
@media(max-width:900px){ main { grid-template-columns:1fr; gap:14px; } .viewer { max-width:none; } }
@media(max-width:600px){ body { padding:14px 10px; } header { margin:0 4px 12px; gap:8px; } .picker { max-width:none; flex-basis:100%; } .viewer { padding:0 4px 6px; } .viewer .bar { margin:6px; } }
'''

PLAYER = '''
const picker = document.getElementById('picker');
const video = document.querySelector('video');
const panels = document.querySelectorAll('.panel');
const clips = document.querySelectorAll('.clips');
const prev = document.getElementById('prev');
const next = document.getElementById('next');
const error = document.getElementById('error');
let current = -1, position = 0;
function show() {
  const name = new URLSearchParams(location.hash.slice(1)).get('take');
  picker.value = name || '';
  if (picker.selectedIndex < 0) picker.selectedIndex = 0;
  const i = picker.selectedIndex;
  if (i === current) return;
  if (current >= 0) panels[current].hidden = clips[current].hidden = true;
  current = i;
  panels[i].hidden = clips[i].hidden = false;
  prev.disabled = i === 0;
  next.disabled = i === panels.length - 1;
  const playing = !video.paused;
  if (video.readyState >= 1) position = video.currentTime;
  error.hidden = true;
  video.setAttribute('aria-label', picker.options[i].text + ': original, previz and HappyWan');
  video.src = picker.options[i].dataset.src;
  document.getElementById('open').href = video.src;
  if (playing) video.play().catch(reason => {
    if (reason.name !== 'AbortError' && !video.error) {
      error.textContent = 'Playback paused. Press play to resume.';
      error.hidden = false;
    }
  });
}
function choose(i) {
  if (i < 0 || i >= panels.length) return;
  location.hash = 'take=' + encodeURIComponent(picker.options[i].value);
  show();
}
video.addEventListener('loadedmetadata', () => {
  if (position > 0) video.currentTime = Math.min(position, Math.max(0, video.duration - .05));
});
video.addEventListener('playing', () => { error.hidden = true; });
video.addEventListener('error', () => {
  error.textContent = 'Cannot play this comparison. Open an individual clip above.';
  error.hidden = false;
});
picker.addEventListener('change', () => choose(picker.selectedIndex));
prev.addEventListener('click', () => choose(current - 1));
next.addEventListener('click', () => choose(current + 1));
window.addEventListener('hashchange', show);
window.addEventListener('pageshow', show);
show();
'''


def clip_links(paths):
    return ''.join(f'<a href="{quote(path)}">{label}</a>' if exists else f'<span>{label}</span>'
                   for label, path, exists in paths)


def gallery(root):
    project = json.loads((root / 'project.json').read_text())
    shot = root / 'shot'
    shot.mkdir(exist_ok=True)
    groups = {'': []}
    pending = []
    source = stamp(root / 'segment.mp4')
    for take in takes(project):
        name = take['name']
        previz, final, comparison = f'previz-{name}.mp4', f'retake_{name}.mp4', f'compare_{name}.mp4'
        preview_time, final_time = stamp(shot / previz), stamp(shot / final)
        label = 'Painted previz' if take.get('paint') else 'White previz'
        clips = [('Original', '../segment.mp4', source), (label, previz, preview_time),
                 ('HappyWan', final, final_time and final_time >= max(preview_time, source))]
        comparison_time = stamp(shot / comparison)
        if (not comparison_time or comparison_time < max(source, preview_time, final_time)
                or not group(take) and (not preview_time or not final_time or final_time < max(source, preview_time))):
            if not group(take):
                links = ' · '.join(clip_links([item]) for item in clips[1:] if item[2])
                pending.append(f'<p>{escape(title(take))}{" · " + links if links else ""}</p>')
            continue
        category = group(take) or ('Review needed' if review_warning(root, name) else '')
        groups.setdefault(category, []).append((take, comparison, clips, final_time))

    options, panels, rows = [], [], []
    for category, items in groups.items():
        if not items:
            continue
        heading = ('Previous tests · ' + category if category != 'Review needed' else category) if category else 'Primary takes'
        options.append(f'<optgroup label="{escape(heading)}">')
        for i, (take, comparison, clips, since) in enumerate(items, 1):
            name, text = escape(take['name']), escape(title(take))
            options.append(f'<option value="{name}" data-src="{quote(comparison)}">{text}</option>')
            rows.append(f'<nav class="clips" aria-label="Open individual clips" hidden>{clip_links(clips)}</nav>')
            status = heading if category else f'Primary take {i} of {len(items)}'
            reference = REFERENCES.get(take.get('references', 'segment'), 'Reference not recorded')
            if take.get('match_view'):
                reference = {'segment': 'Same-moment source video', 'performance': 'Synchronized face video',
                             'frames': 'No reference video'}[take['references']] + ' + one camera-matched still'
            guide = 'Painted previz' if take.get('paint') else 'White previz'
            if take.get('detailed'):
                guide += ' with scene detail'
            params = report(root / 'raw' / f'retake_{take["name"]}.json').get('params', {})
            if params.get('reference_audio_urls'):
                reference += ' + same-moment source audio'
            timing = report(root / 'raw' / f'timing_{take["name"]}.json')
            delivery = report(root / 'raw' / f'assembled_{take["name"]}.json')
            note = ''
            if delivery.get('clock_matched') and timing:
                note = (f'<p>Playback aligned to the source: {int(timing["input_frames"])} → '
                        f'{int(timing["source_frames"])} frames with motion interpolation. Original audio speed.</p>')
            if delivery.get('eyes_refined'):
                eyes = report(root / 'raw' / f'eyes_{take["name"]}.json')
                if eyes.get('accepted'):
                    note += (f'<p>Removed extra blinks: {len(eyes["blink_intervals"])}. Used adjacent frames '
                             'from the same angle only where the original eyes stayed open.</p>')
                    if eyes.get('timing'):
                        before, after = eyes['timing']['closure_f1']
                        note += (f'<p>Closed-frame agreement (F1): {before:.2f} → {after:.2f}. '
                                 'Measured relative to nearby open eyes to account for head tilt.</p>')
            if delivery.get('speech_refined'):
                speech = report(root / 'raw' / f'speech_{take["name"]}.json')
                if speech.get('accepted'):
                    note += (f'<p>Reprojected the original mouth movement on {speech["frames_changed"]} of '
                             f'{speech["frames_total"]} frames. Skipped occluded or unreliable views.</p>')
            panels.append(f'''<article class="card panel" hidden>
<div class="tag">{escape(status)}</div><h2>{text}</h2>
<h3>HappyWan inputs</h3><p>{guide} + {reference}.</p>{note}
{diagnostics(root / 'raw', take, since)}
<h3>Check visually</h3><p>Watch the lips, hand contact and background motion. Silhouette overlap alone cannot confirm the camera angle or the speaker.</p></article>''')
        options.append('</optgroup>')

    project_name = escape(project.get('title') or project.get('name') or root.name)
    review = len(groups.get('Review needed', []))
    info = [f'{len(groups[""])} primary', f'{len(panels) - len(groups[""]) - review} previous tests']
    if review:
        info.append(f'{review} to review')
    fps, frames = project.get('framesPerSecond'), project.get('frames')
    if fps and frames:
        info.append(f'Source: {frames / fps:g} s at {fps:g} fps')
    dimensions = ratio = ''
    if project.get('size'):
        w, h = project['size']
        dimensions = f'width="{3 * w:d}" height="{h:d}"'
        ratio = f'style="--ratio:{3 * w / h:.5f}"'
    grid = '<a class="button" href="takes_grid.mp4">Open grid</a>' if grid_current(root, project) else ''
    if str(project.get('source_url', '')).startswith('https://'):
        grid = f'<a class="button" href="{escape(project["source_url"])}" target="_blank" rel="noopener noreferrer">Source post</a>' + grid
    grid += ''.join(f'<a class="button" href="{file}.mp4">{label}</a>' for label,file in scene_grids(root,project))
    if grid:
        grid = f'<nav class="exports" aria-label="Scene videos">{grid}</nav>'
    controls = viewer = ''
    if panels:
        controls = f'''<div class="picker"><button id="prev" aria-label="Previous take">‹</button>
<select id="picker" aria-label="Choose a take">{''.join(options)}</select>
<button id="next" aria-label="Next take">›</button></div>'''
        viewer = f'''<main><div class="card viewer" {ratio}>{''.join(rows)}
<video controls playsinline loop preload="auto" {dimensions} style="height:auto"></video>
<p id="error" role="alert" hidden></p>
<div class="bar"><p>Scrub all three together. Select a label to open a clip.</p><a id="open">Open comparison</a></div></div>
<aside aria-live="polite">{''.join(panels)}</aside></main><script>{PLAYER}</script>'''
    else:
        viewer = '<div class="card">No finished comparisons yet.</div>'
    waiting = f'<details class="card"><summary>Awaiting comparison · {len(pending)}</summary>{"".join(pending)}</details>' if pending else ''
    scene = scene_report(root, project, {t['name'] for t, *_ in groups['']})
    page = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Retake — {project_name}</title><style>{BASE_CSS}{GALLERY_CSS}</style></head><body>
<header><div><div class="tag">Retake · Review</div><h1>{project_name}</h1><p>{' · '.join(info)}</p></div>{controls}{grid}</header>
{viewer}{waiting}{scene}</body></html>'''
    (shot / 'gallery.html').write_text(page, encoding='utf-8')
    print(len(panels), 'takes in the gallery')


if __name__ == '__main__':
    gallery(Path(os.environ['RETAKE_PROJECT']))
