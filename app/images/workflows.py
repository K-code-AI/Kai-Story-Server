"""The graphs Kai submits, and the looks they carry.

A ComfyUI workflow is a program, and nobody playing a story should have to read
one. So Kai owns its graphs and treats a player's choices as values inside them:
a scene illustration, a cover strip, a face. The graphs are plain SD1.5/SDXL —
loader, two text encoders, latent, sampler, decode, save — because that is what
runs on a stock install with no custom nodes to lose.

Import is deliberately narrower than ComfyUI's own file format. A graph saved
with "Save (API Format)" *is* the JSON we send, and is accepted after being
validated against the target instance. A UI export (`{"nodes": [...], "links":
[...]}`) is refused with instructions rather than half-converted: a converter
that rewires one link quietly produces a picture of something else, which is a
worse outcome than an error naming the button to press.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from typing import Any

from app.runtime.comfyui import ComfyError

MAX_PROMPT_CHARS = 4000
MIN_EDGE = 256
MAX_EDGE = 2048

# Shape is a request about composition, not about pixels: what the slot on the
# screen looks like decides the aspect ratio, and the numbers are SD-safe.
SHAPE_PRESETS: dict[str, tuple[int, int]] = {
    "portrait": (768, 1024),  # a face, tall, for a cast list
    "cover": (1216, 704),  # a strip across the top of a story tile
    "scene": (1216, 832),  # the wide illustration above the prose
    "square": (1024, 1024),
}

# A style is a sentence added to the request and a sentence about what to avoid.
# Both matter: the negative is where "hands" goes to die.
STYLE_PRESETS: dict[str, dict[str, str]] = {
    "anime": {
        "label": "Anime key art",
        # "clean lineart" alone let the checkpoint drift to beige line art: the
        # preset has to ask for colour out loud, and the negative has to refuse
        # the grey versions, or every picture comes back monochrome.
        "prompt": "anime key art, full colour, vibrant colours, cel shading, detailed illustration, painted background",
        "negative": "3d render, photorealistic, grayscale, monochrome, desaturated, line art only",
    },
    "painting": {
        "label": "Concept painting",
        "prompt": "concept art, matte painting, textured brushwork, dramatic lighting",
        "negative": "photo, watermark",
    },
    "cinematic": {
        "label": "Cinematic",
        "prompt": "cinematic still, shallow depth of field, film grain, natural light",
        "negative": "cartoon, oversaturated",
    },
    "ink": {
        "label": "Ink and wash",
        "prompt": "ink illustration, crosshatching, limited palette, strong silhouettes",
        "negative": "color gradient, 3d",
    },
}

# Shared by every style. This list is the accumulated wisdom of "why does the
# picture have seven fingers": the things a checkpoint will happily draw if not
# told otherwise, plus the debris of the datasets it learned from.
BASE_NEGATIVE = (
    "lowres, worst quality, jpeg artifacts, watermark, text, signature, username, "
    "extra fingers, fused fingers, too many fingers, deformed hands, bad anatomy, "
    "missing limbs, cropped, out of frame, blurry"
)


@dataclass
class ArtRequest:
    """What someone asked for, before it becomes a graph."""

    prompt: str
    style: str = "anime"
    shape: str = "scene"
    negative: str = ""
    width: int | None = None
    height: int | None = None
    steps: int = 22
    cfg: float = 5.5
    sampler: str = "dpmpp_2m"
    scheduler: str = "karras"
    seed: int | None = None
    checkpoint: str | None = None
    prefix: str = "kai/art"

    def __post_init__(self) -> None:
        text = str(self.prompt or "").strip()
        if not text:
            raise ComfyError("prompt_required", "There is nothing to draw — the prompt is empty.", 400)
        if len(text) > MAX_PROMPT_CHARS:
            raise ComfyError(
                "prompt_too_long",
                f"That prompt is {len(text)} characters; Kai sends {MAX_PROMPT_CHARS}.",
                400,
            )
        self.prompt = text
        if self.style not in STYLE_PRESETS:
            raise ComfyError(
                "unknown_style",
                f"Unknown style '{self.style}'. Kai can do "
                f"{', '.join(sorted(STYLE_PRESETS))}.",
                400,
            )
        self.width, self.height = self._size()
        self.steps = max(1, min(int(self.steps), 100))
        self.cfg = max(0.0, min(float(self.cfg), 20.0))
        if self.seed is None:
            self.seed = secrets.randbelow(2**63 - 1)
        self.prefix = _safe_prefix(self.prefix)

    def _size(self) -> tuple[int, int]:
        """Requested pixels, or the shape's, always on the multiple-of-8 grid."""
        if self.width or self.height:
            base_w, base_h = SHAPE_PRESETS.get(self.shape, SHAPE_PRESETS["scene"])
            w = int(self.width or base_w)
            h = int(self.height or base_h)
        else:
            if self.shape not in SHAPE_PRESETS:
                raise ComfyError(
                    "unknown_shape",
                    f"Unknown shape '{self.shape}'. Kai can do "
                    f"{', '.join(sorted(SHAPE_PRESETS))}.",
                    400,
                )
            w, h = SHAPE_PRESETS[self.shape]
        return _snap(w), _snap(h)

    @property
    def final_prompt(self) -> str:
        style = STYLE_PRESETS[self.style]["prompt"]
        return f"{self.prompt}, {style}" if style else self.prompt

    @property
    def final_negative(self) -> str:
        parts = [BASE_NEGATIVE, STYLE_PRESETS[self.style]["negative"], str(self.negative or "").strip()]
        return ", ".join(p for p in parts if p)


def build(req: ArtRequest, checkpoint: str) -> dict[str, Any]:
    """The text-to-image graph: seven nodes, no custom requirements.

    Node ids are strings because that is what ComfyUI's `/prompt` wants, and
    every node carries a `_meta.title` so that a progress frame saying node "5"
    can be reported to a person as *Sampling*.
    """
    return {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "_meta": {"title": "Checkpoint"},
            "inputs": {"ckpt_name": checkpoint},
        },
        "2": {
            "class_type": "CLIPTextEncode",
            "_meta": {"title": "What to draw"},
            "inputs": {"text": req.final_prompt, "clip": ["1", 1]},
        },
        "3": {
            "class_type": "CLIPTextEncode",
            "_meta": {"title": "What to avoid"},
            "inputs": {"text": req.final_negative, "clip": ["1", 1]},
        },
        "4": {
            "class_type": "EmptyLatentImage",
            "_meta": {"title": "Canvas"},
            "inputs": {"width": req.width, "height": req.height, "batch_size": 1},
        },
        "5": {
            "class_type": "KSampler",
            "_meta": {"title": "Sampling"},
            "inputs": {
                "seed": int(req.seed or 0),
                "steps": req.steps,
                "cfg": req.cfg,
                "sampler_name": req.sampler,
                "scheduler": req.scheduler,
                "denoise": 1.0,
                "model": ["1", 0],
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": ["4", 0],
            },
        },
        "6": {
            "class_type": "VAEDecode",
            "_meta": {"title": "Develop"},
            "inputs": {"samples": ["5", 0], "vae": ["1", 2]},
        },
        "7": {
            "class_type": "SaveImage",
            "_meta": {"title": "Save"},
            "inputs": {"images": ["6", 0], "filename_prefix": req.prefix},
        },
    }


def validate_imported(workflow: Any) -> dict[str, Any]:
    """Accept a graph a person brought, or say exactly why it cannot be used.

    ComfyUI writes two files that both look like workflows. Only the API form is
    usable here, and saying so is cheaper than guessing: a UI export has a
    `nodes` array and a `links` array that only make sense together, and the
    conversion is the kind that fails by drawing the wrong thing.
    """
    if not isinstance(workflow, dict):
        raise ComfyError("bad_workflow", "A workflow has to be a JSON object.", 400)
    if isinstance(workflow.get("nodes"), list):
        raise ComfyError(
            "ui_workflow_not_supported",
            "That is a ComfyUI interface export. Use 'Save (API Format)' and upload that file.",
            400,
        )
    nodes = {
        key: node
        for key, node in workflow.items()
        if not key.startswith("_") and isinstance(node, dict) and node.get("class_type")
    }
    if not nodes:
        raise ComfyError(
            "bad_workflow",
            "No nodes with a 'class_type' in here — this is not a ComfyUI API workflow.",
            400,
        )
    return nodes


def _snap(value: int) -> int:
    """Nearest multiple of 8 inside the sane range.

    Latent sizes are exact divisions; a width of 767 does not fail loudly, it
    fails by producing a picture that is subtly stretched, so the request is
    moved to the grid instead of refused over a pixel.
    """
    rounded = max(MIN_EDGE, min(int(value), MAX_EDGE))
    rounded -= rounded % 8
    return max(MIN_EDGE, rounded)


def _safe_prefix(raw: Any) -> str:
    """ComfyUI writes this into its output folder, so it is not free text.

    A subfolder is the point — `kai/art` is the default, and Kai's pictures
    sitting beside someone's own experiments is what the field is for. What is
    not allowed is leaving that tree: no `..`, no absolute path, no characters
    outside ordinary name ones. The engine gets a label, not a path to decide.
    """
    text = str(raw or "kai/art")
    kept = "".join(c for c in text if c.isalnum() or c in "-_./")
    kept = kept.replace("..", "-").strip("/.")
    if not kept:
        kept = "kai/art"
    return kept[:80]
