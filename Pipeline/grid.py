#!/usr/bin/env python3
"""Render the original and current primary finals on a shared clock, with readable labels."""
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

from gallery import primary_finals, takes, title, group, review_warning, report


def layout(count, aspect):
    """Maximize tile area in a 1080p player, accounting for the title strip."""
    best = None
    for columns in range(1, count + 1):
        rows = math.ceil(count / columns)
        band = min(48, 2 * (1080 // rows // 12))
        height = 2 * int(min(1080 / rows - band, 1920 / columns / aspect) / 2)
        width = 2 * round(height * aspect / 2)
        size = (width * height, -rows, columns, width, height, band)
        if best is None or size > best:
            best = size
    _, neg_rows, columns, width, height, band = best
    return columns, -neg_rows, width, height, band


def draw_label(draw, text, x, y, width, band, font):
    margin = band // 3
    if draw.textlength(text, font=font) > width - margin * 2:
        while text and draw.textlength(text + '…', font=font) > width - margin * 2:
            text = text[:-1]
        text += '…'
    draw.text((x + width // 2, y + band // 2), text, font=font, anchor='mm', fill='white')


def encode(root, project, tiles, stem):
    w, h = project['size']
    rate = project['framesPerSecond']
    cols, rows, width, height, band = layout(len(tiles), w / h)
    row_height = height + band
    labels = Image.new('RGBA', (cols * width, rows * row_height))
    draw = ImageDraw.Draw(labels)
    font = ImageFont.load_default(size=round(band * .54))
    inputs, filters, positions = [], [], []
    duration = math.inf
    for index, (text, path) in enumerate(tiles):
        # Terminate on the last shared picture, not the PTS of the last AAC
        # packet. -shortest with copied audio can discard reordered frames.
        stream = cv2.VideoCapture(str(path))
        try:
            frames = stream.get(cv2.CAP_PROP_FRAME_COUNT)
            fps = stream.get(cv2.CAP_PROP_FPS)
            if frames <= 0 or fps <= 0:
                raise ValueError(f'Cannot read grid input: {path.name}')
            duration = min(duration,frames/fps)
        finally:
            stream.release()
        row, col = divmod(index, cols)
        gap = cols - min(cols, len(tiles) - row * cols)
        x, y = col * width + 2 * (gap * width // 4), row * row_height
        draw_label(draw, text, x, y, width, band, font)
        inputs += ['-threads', '2', '-i', str(path)]
        positions.append(f'{x}_{y}')
        filters.append(f'[{index}:v]setpts=PTS-STARTPTS,fps={rate},scale={width}:{height}:force_original_aspect_ratio=decrease:out_color_matrix=bt709:out_range=tv,'
                       f'pad={width}:{row_height}:(ow-iw)/2:{band}+({height}-ih)/2:color=0x151517,setsar=1,format=yuv420p[t{index}]')
    cells = ''.join(f'[t{i}]' for i in range(len(tiles)))
    filters += [f'{cells}xstack=inputs={len(tiles)}:layout={"|".join(positions)}:shortest=1:fill=0x151517[grid]',
                f'[grid][{len(tiles)}:v]overlay=0:0,split=2[out][still]',
                '[still]scale=out_range=pc,format=yuvj420p[poster]']
    shot = root / 'shot'
    output, poster = shot / f'{stem}.mp4', shot / f'{stem}_poster.jpg'
    audio = ['-map', '1:a:0?', '-c:a', 'copy']
    sound = shot/'source_audio.wav'
    mix_source = report(root/'raw/sound.json').get('available') and sound.is_file()
    if mix_source:
        audio = ['-map', f'{len(tiles)+1}:a:0', '-c:a', 'aac', '-b:a', '160k']
    elif stem == 'rebuild_grid':
        audio = ['-map', '3:a:0?', '-c:a', 'copy']
    with tempfile.TemporaryDirectory(dir=shot) as tmp:
        work = Path(tmp)
        labels.save(work / 'labels.png')
        inputs += ['-i', str(work/'labels.png')]
        if mix_source:
            inputs += ['-i', str(sound)]
        subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', *inputs,
                        '-filter_complex', ';'.join(filters), '-map', '[out]', '-c:v', 'libx264', '-crf', '19',
                        '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-movflags', '+faststart', *audio,
                        '-t', str(duration), str(work / output.name),
                        '-map', '[poster]', '-frames:v', '1', '-q:v', '3', '-update', '1', str(work / poster.name)], check=True)
        (work / output.name).replace(output)
        (work / poster.name).replace(poster)
    print(len(tiles) - 1, 'takes in', output)


def grid(root):
    project = json.loads((root / 'project.json').read_text())
    original = ('Original', root/'segment.mp4')
    finals = list(primary_finals(root, project))
    if finals:
        encode(root,project,[original,*finals],'takes_grid')
    else:
        print('No primary finals available for a grid.')
    current = {t['name']:t for t in takes(project) if not group(t)}
    def guide(name):
        return root/'shot'/f'previz-{name}.mp4'
    if current and all(guide(n).is_file() and not t.get('paint') for n,t in current.items()):
        encode(root,project,[original,*[(title(t),guide(n)) for n,t in current.items()]],'guides_grid')
    pair = project.get('detail_comparison') or {}
    new,old = pair.get('current'),pair.get('previous')
    if new in current and old in {t['name'] for t in takes(project) if group(t)} and not review_warning(root,new):
        final = root/'shot'/f'retake_{new}.mp4'
        if guide(old).is_file() and guide(new).is_file() and any(path==final for _,path in finals):
            encode(root,project,[original,('Earlier previz',guide(old)),('New previz',guide(new)),('HappyWan',final)],'rebuild_grid')


if __name__ == '__main__':
    grid(Path(os.environ['RETAKE_PROJECT']))
