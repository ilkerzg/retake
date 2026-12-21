"""The public tool contract. Both the JSON CLI and MCP use these exact schemas."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Name = Annotated[str, Field(pattern=r'^[a-z0-9][a-z0-9_-]{0,63}$')]


class Input(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)


class Doctor(Input):
    """Check local dependencies and whether paid actions are enabled. Does not contact fal."""


class Project(Input):
    project: Name = Field(description='A directory name within the host workspace, not a path.')


class Prepare(Project):
    """Locally cut 144 frames at 24 fps into a new project. Never overwrite an existing cut."""
    source: str = Field(min_length=1, description='Local movie or pinned preset JSON, relative to the workspace.')
    start_seconds: float | None = Field(default=None, ge=0, description='Default 0. Omit for a pinned preset.')


class Status(Project):
    """Inspect checkpoints, available takes, audit warnings and outstanding receipts without submitting work."""


class Paid(Project):
    approve: bool = Field(description='Set true only after explicit human approval for this operation and its costs.')


class Reconstruct(Paid):
    """Paid: upload the cut and resume reconstruction through the chosen stage. Never submit a video edit."""
    until: Literal['inventory', 'subject', 'depth', 'bodies', 'camera', 'world', 'scene', 'shot',
                   'look', 'detail', 'survey', 'finish'] = Field(description='Inclusive checkpoint. Start with subject to check tracking; finish makes the camera-ready set.')


class Key(Input):
    frame: int = Field(ge=0, le=143, description='Zero-based frame on the 24 fps cut.')
    orbit: float = Field(ge=-180, le=180, description='Degrees around the subject relative to the source. Right is positive.')
    elevation: float = Field(ge=-80, le=85, description='Degrees above the original camera. Up is positive.')
    distance: float | None = Field(default=None, ge=.3, le=25, description='Metres to the moving pivot. Null preserves the original framing.')


class Take(Project):
    take: Name = Field(description='One camera name. Use a new name for any change to a reviewed shot.')

    @field_validator('take')
    @classmethod
    def distinct(cls, name):
        if name in {'original', 'source', 'scene'}:
            raise ValueError('That name is reserved for source data or the scene export.')
        return name


class Preview(Take):
    """Local Blender preview with optional Gaussian scenery. Choose a preset or keys, or omit both to reopen a take. Inspect the guide and input plan before render."""
    preset: Literal['side_left', 'side_right', 'high', 'arc'] | None = None
    keys: list[Key] | None = Field(default=None, min_length=1, max_length=144,
                                   description='Increasing frames. Set distance on all keys or none. Do not also set preset.')
    references: Literal['frames', 'segment', 'performance'] | None = Field(default=None, description='New takes default to frames. Segment adds the same cut; performance adds a synchronized face crop and available voice.')
    match_view: bool | None = Field(default=None, description='If true, render will also pay for a Nano Banana 3 camera-matched image and mask check instead of using three stills.')
    splats: bool | None = Field(default=None, description='Opt in to local Gaussian splatting of observed static scenery. Off for new takes. Unsupported areas and people stay in Blender. Check splat_coverage before render.')

    @model_validator(mode='after')
    def path(self):
        if self.keys is not None:
            if self.preset is not None:
                raise ValueError('Supply either a preset or keys, not both.')
            if any(a.frame >= b.frame for a, b in zip(self.keys, self.keys[1:])):
                raise ValueError('Keyframes must be strictly increasing.')
            if len({k.distance is None for k in self.keys}) != 1:
                raise ValueError('Use numeric distances for every key or omit all distances.')
        return self


class Render(Take, Paid):
    """Paid: edit one explicitly reviewed guide with HappyWan and assemble it. Never preview or render sibling takes."""
    review_id: str = Field(pattern='^[0-9a-f]{64}$', description='Exact ID from preview after reviewing the guide and its reference plan.')


class Measure(Take, Paid):
    """Paid: check one finished take against the source and guide, including camera, tracking and applicable facial motion."""


class ExportScene(Project):
    """Export the reconstructed scene and all active, previewed cameras to a local .blend with relative .pc2 caches."""


class Gallery(Project):
    """Build the local HTML comparison and eligible grids. Does not publish anything or call a model."""


TOOLS = {'doctor': Doctor, 'prepare': Prepare, 'status': Status, 'reconstruct': Reconstruct,
         'preview': Preview, 'render': Render, 'measure': Measure, 'export_scene': ExportScene, 'gallery': Gallery}


def catalog(allow_paid):
    for name, model in TOOLS.items():
        paid = issubclass(model, Paid)
        disabled = ' Disabled by this host.' if paid and not allow_paid else ''
        yield {'name': name, 'description': model.__doc__ + disabled, 'inputSchema': model.model_json_schema(),
               'annotations': {'readOnlyHint': model in (Doctor, Status), 'destructiveHint': False,
                               'openWorldHint': paid}}
