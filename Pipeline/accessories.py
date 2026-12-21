"""A separate inventory of things moving with the subject, not static scene objects."""


def prompt(width, height, frames):
    return f'''The images show the same main speaker at frames {', '.join(map(str, frames))}, in that order. Each image is {width} × {height} pixels, x right and y down from the top left. Track only separate physical accessories worn or held by the main speaker. Describe each item once. Return JSON only with this shape:
{{"objects":[{{"id":"short_unique_name", "kind":"phone|shoulder_bag|towel|watch|glasses|other", "side":"left|right|unknown", "description":"material, colour, orientation, and occlusions", "observations":[{{"frame":0,"box":[x_min,y_min,x_max,y_max]}}]}}]}}
Use exactly one of the listed strings per kind and side. Side is anatomical, the speaker's own hand, ear or shoulder, not screen side. Only report observed items, not clothes or background furnishings. Do not guess an item in a frame where it cannot be seen. For each observed frame give a tight box around the visible part, in the original pixel coordinates, including fractional or cropped parts. For a shoulder bag include the visible strap. The phone box must exclude the hand and the head. Use empty objects if there are none.'''
