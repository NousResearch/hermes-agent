---
sidebar_position: 12
title: "Video Generation Provider Plugins"
description: "How to build a video-generation backend plugin for Hermes Agent"
---

# Building a Video Generation Provider Plugin

Video-gen provider plugins register a backend that services every `video_generate` tool call. Built-in providers (xAI, FAL, OpenRouter, DeepInfra) ship as plugins. Add a new one, or override a bundled one, by dropping a directory into `plugins/video_gen/<name>/`.

:::tip
Video-gen mirrors [Image Generation Provider Plugins](./image-gen-provider-plugin.md) almost line-for-line — if you've built an image-gen backend, you already know the shape. The main differences: a `capabilities()` method advertising modalities/aspect-ratios/durations, and a routing convention (pass `image_url` to use image-to-video, omit it to use text-to-video — the provider picks the right endpoint internally).
:::

## The unified surface (one tool, two modalities)

The `video_generate` tool exposes two modalities through one parameter:

- **Text-to-video** — call with `prompt` only. The provider routes to its text-to-video endpoint.
- **Image-to-video** — call with `prompt` + `image_url`. The provider routes to its image-to-video endpoint.

Edit and extend are intentionally out of scope. Most backends don't support them and the inconsistency would force per-backend prose into the agent's tool description.

## How discovery works

Hermes scans for video-gen backends in three places:

1. **Bundled** — `<repo>/plugins/video_gen/<name>/` (auto-loaded with `kind: backend`)
2. **User** — `~/.hermes/plugins/video_gen/<name>/` (opt-in via `plugins.enabled`)
3. **Pip** — packages declaring a `hermes_agent.plugins` entry point

Each plugin's `register(ctx)` function calls `ctx.register_video_gen_provider(...)`. The active provider is picked by `video_gen.provider` in `config.yaml`; `hermes tools` → Video Generation walks users through selection. Unlike `image_generate`, there is no in-tree legacy backend — every provider is a plugin.

## Directory structure

```
plugins/video_gen/my-backend/
├── __init__.py      # VideoGenProvider subclass + register()
└── plugin.yaml      # Manifest with kind: backend
```

## The VideoGenProvider ABC

Subclass `agent.video_gen_provider.VideoGenProvider`. Required: `name` property and `generate()` method.

```python
# plugins/video_gen/my-backend/__init__.py
from typing import Any, Dict, List, Optional
import os

from agent.video_gen_provider import (
    VideoGenProvider,
    error_response,
    success_response,
)


class MyVideoGenProvider(VideoGenProvider):
    @property
    def name(self) -> str:
        return "my-backend"

    @property
    def display_name(self) -> str:
        return "My Backend"

    def is_available(self) -> bool:
        return bool(os.environ.get("MY_API_KEY"))

    def list_models(self) -> List[Dict[str, Any]]:
        # Each entry is a model FAMILY — a name the user picks once.
        # Your provider's generate() routes within the family based on
        # whether image_url was passed.
        return [
            {
                "id": "fast",
                "display": "Fast",
                "speed": "~30s",
                "strengths": "Cheapest tier",
                "price": "$0.05/s",
                "modalities": ["text", "image"],  # advisory
            },
        ]

    def default_model(self) -> Optional[str]:
        return "fast"

    def capabilities(self) -> Dict[str, Any]:
        return {
            "modalities": ["text", "image"],
            "aspect_ratios": ["16:9", "9:16"],
            "resolutions": ["720p", "1080p"],
            "min_duration": 1,
            "max_duration": 10,
            "supports_audio": False,
            "supports_negative_prompt": True,
            "max_reference_images": 0,
        }

    def get_setup_schema(self) -> Dict[str, Any]:
        return {
            "name": "My Backend",
            "badge": "paid",
            "tag": "Short description shown in `hermes tools`",
            "env_vars": [
                {
                    "key": "MY_API_KEY",
                    "prompt": "My Backend API key",
                    "url": "https://mybackend.example.com/keys",
                },
            ],
        }

    def generate(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        image_url: Optional[str] = None,
        reference_image_urls: Optional[List[str]] = None,
        duration: Optional[int] = None,
        aspect_ratio: str = "16:9",
        resolution: str = "720p",
        negative_prompt: Optional[str] = None,
        audio: Optional[bool] = None,
        seed: Optional[int] = None,
        **kwargs: Any,  # always ignore unknown kwargs for forward-compat
    ) -> Dict[str, Any]:
        # ROUTE: image_url presence picks the endpoint.
        if image_url:
            endpoint = "my-backend/image-to-video"
            modality_used = "image"
        else:
            endpoint = "my-backend/text-to-video"
            modality_used = "text"

        # ... call your API ...

        return success_response(
            video="https://your-cdn/output.mp4",
            model=model or "fast",
            prompt=prompt,
            modality=modality_used,
            aspect_ratio=aspect_ratio,
            duration=duration or 5,
            provider=self.name,
        )


def register(ctx) -> None:
    ctx.register_video_gen_provider(MyVideoGenProvider())
```

## The plugin manifest

```yaml
# plugins/video_gen/my-backend/plugin.yaml
name: my-backend
version: 1.0.0
description: "My video generation backend"
author: Your Name
kind: backend
requires_env:
  - MY_API_KEY
```

## The `video_generate` schema

The tool exposes one schema across every backend. Optional parameters appear only when the configured model's `capabilities()` declares them.

| Parameter | What it does |
|---|---|
| `prompt` | Text instruction (required) |
| `image_url` | When set → image-to-video; when omitted → text-to-video |
| `end_image_url` | Last frame of an image-to-video job (`supports_end_image`) |
| `camera_motion` | One camera-move preset from the model's enum (`camera_motions`) |
| `reference_image_urls` | Reference images, up to `max_reference_images` (at least `min_reference_images` when set) |
| `reference_video_urls` | Reference video clips, up to `max_reference_videos` |
| `reference_audio_urls` | Reference audio clips, up to `max_reference_audios` |
| `duration` | Seconds — provider clamps |
| `aspect_ratio` | `"16:9"`, `"9:16"`, `"1:1"`, ... — provider clamps |
| `resolution` | `"480p"` / `"540p"` / `"720p"` / `"1080p"` — provider clamps |
| `negative_prompt` | Content to avoid (Pixverse/Kling only) |
| `audio` | Native audio (Veo3 / Pixverse pricing tier) |
| `seed` | Reproducibility |

There is deliberately no `model` parameter: the backend and model are user configuration (`video_gen.provider` / `video_gen.model`), never an agent choice. Your `generate()` still receives `model=` — it is the configured model, resolved by the tool layer.

The provider's `capabilities()` advertises which of these are honored. The agent sees the active backend's capabilities in the tool description, dynamically rebuilt when the user changes backend via `hermes tools`.

By default, local image paths never reach your `generate()`: the tool layer reads them through Hermes' guarded resolver and passes `data:image/...;base64,...` URLs (HTTPS URLs and existing `data:` URLs arrive unchanged). If your API caps the request body, return `"max_inline_image_chars": N` from `capabilities()` and the tool layer downscales inlined images until they fit N characters in total; without it, images are sent at full size. A provider that handles local files itself (FAL uploads them to fal's CDN through the Nous tool gateway) returns `"accepts_local_image_paths": True` and receives the paths unchanged. Shared helper for any FAL input: `tools.fal_media_inputs.prepare_media_input(value, kind="image"|"video"|"audio", managed=...)`. It type-checks the file's content and names uploads neutrally. For a job with several inputs, `prepare_media_batch([(value, kind), ...], managed=...)` validates all of them, of any mix of kinds, before uploading any, and stages each one in an anonymous temporary file so only one input is in memory at a time. Gateway uploads are public to anyone with the link for 24 hours. Callers that use the provider directly, such as the media studio, may pass local paths too.

Advertise the end frame and camera moves with `"supports_end_image": True` and `"camera_motions": [...]`, and reference lists with `"max_reference_images"`, `"max_reference_videos"` and `"max_reference_audios"` (0 or absent = not taken) in `capabilities()`. Repeat them per model in `list_models()` entries when support differs by model, as callers like the media studio read those. `video_generate` refuses an input the configured model does not advertise, or a list longer than its limit, before calling `generate()`; a provider that still receives one it cannot honour returns an error instead of dropping it. Reference videos and audio reach `generate()` as given (HTTPS URL, `data:` URL or a local path, which the tool layer confines under a sandboxed terminal backend), so a provider advertising them resolves local files itself.

### Reference-to-video on FAL

Passing any reference list routes the FAL job to the family's reference-to-video endpoint. It cannot be combined with `image_url`, `end_image_url` or `camera_motion`. Limits differ by route: direct `FAL_KEY` calls send the endpoint's own field names and get fal's published limits, while the Nous managed route sends the tool's field names (the gateway maps them to the endpoint's fields) and takes only what the gateway admits for that endpoint. Reference video is never sent on the managed route: the gateway cannot bound the input seconds fal bills for it. Counts below come from fal's live schemas (December 2026).

| Family | Direct FAL: images / videos / audio | Nous managed route |
|---|---|---|
| `wan-3.0`, `wan-3.0-prime` | 10 / 5 / 5 | 10 images |
| `wan-2.6` | 0 / 3 / 0 (at least 1 video; 5 or 10 s) | not yet |
| `happy-wan`, `happy-wan-prime` | 50 / 10 / 10 | 50 images, 10 audio clips (owned PCM WAV, see below) |
| `minimax-h3` | 9 / 3 / 3 (12 files in all) | 9 images |
| `minimax-h3-max`, `minimax-h3-max-turbo` | 9 / 3 / 3 (12 files in all) | not yet |
| `gemini-omni-flash` | 10 / 3 / 0 | 10 images |
| `kling-o3` | 7 / 0 / 0 | 7 images |
| `grok-imagine` | 7 / 0 / 0 (at least 1 image; 480p or 720p; 1-10 s) | 7 images (at least 1) |
| `grok-imagine-1.5` | 7 / 0 / 0 (at least 1 image; 480p or 720p) | behind `grok_15_reference_billing` |
| `happy-horse` | 9 / 0 / 0 (at least 1 image) | 9 images (at least 1) |
| `seedance-2.0`, `seedance-2.0-mini`, `seedance-2.0-fast` | 9 / 3 / 3 (12 files; audio needs an image or video) | not yet |
| `seedance-2.5` | 30 / 10 / 10 (50 files in all) | not yet |

"Not yet" means the managed gateway has no rule for that reference endpoint, so the route refuses the request. A reference kind outside these limits is refused with the reason; nothing is dropped. Blank or non-string list entries, and a blank `end_image_url` or `camera_motion`, are refused rather than ignored. Local files and `data:` URLs are uploaded first (fal storage on the direct route, the gateway's fal CDN route on the managed one), and every file of every kind is read and checked before the first upload.

#### Managed rollout switches

Some managed inputs depend on a tool gateway update. Each one sits behind a switch in `plugins/video_gen/fal/references.py` (`MANAGED_ROLLOUT`). While a switch is off, the managed route does not advertise the input; a caller that passes it anyway gets an error saying it is waiting on a gateway update and that a direct `FAL_KEY` runs it today. Direct FAL is unaffected. Turn a switch on only after the gateway change is live in production.

| Switch | State | Unlocks on the managed route | Rules |
|---|---|---|---|
| `happy_wan_reference_audio` | on (gateway live) | `reference_audio_urls` on `happy-wan` / `happy-wan-prime` (up to 10 clips) | Local files or `data:` URLs only (the gateway takes only audio uploaded through it), each a 16-bit PCM WAV (mono or stereo; 16, 22.05, 24, 32, 44.1 or 48 kHz) of 2-45 s and at most 15 MB, 45 s in all, and an explicit `duration`. Each clip uses two uploads from the daily upload allowance (yours plus the gateway's canonical copy). Convert with `ffmpeg -i in.mp3 -ac 2 -ar 44100 -c:a pcm_s16le -map_metadata -1 out.wav`. |
| `kling_45_end_frame` | on (gateway live) | `end_image_url` on `kling-v4.5-preview` | Needs `image_url` too. An omitted `duration` sends 10 s. |
| `grok_15_reference_billing` | off (no price row yet) | reference images on `grok-imagine-1.5` | Same limits as direct FAL. |

Reference video stays direct-only on every family; no switch turns it on.

## Source video and driving audio

Two more inputs exist for backends that can edit a clip or animate a face from speech:

| Parameter | What it does |
|---|---|
| `video_url` | Source clip to edit (HTTPS URL, local file path, or the `video` of an earlier result) |
| `source_request_id` | The `request_id` of the earlier result whose `video` is passed as `video_url` |
| `audio_url` | Speech that drives a talking avatar, together with `image_url` (the face) |

They are opt-in per model. Declare a spec in `capabilities()` and the tool advertises the input for that model only:

```python
"video_input": {"operation": "edit", "params": ["resolution"], "resolutions": ["auto", "480p", "720p"],
                "note": "edit a clip: pass `video_url` ..."},
"audio_input": {"operation": "avatar", "params": ["resolution", "duration", "seed"], "resolutions": ["480p", "720p"],
                "requires_image": True, "note": "talking avatar: ..."},
```

`params` lists the optional arguments the operation honours; `resolutions`, `min_duration` / `max_duration` and `default_resolution` bound them. `agent.video_gen_provider.check_media_request(caps, args)` judges a call against those specs: blank or non-string media, mixing with references / end frames / camera moves, params outside the spec, and out-of-range numbers are refused. `video_generate` runs it before anything is read or uploaded; run it in `generate()` too so direct callers get the same refusals. `generate()` receives the validated `video_url` / `audio_url` / `source_request_id` / `resolution` / `duration` / `seed` and no text-path defaults. Return the id of the job that produced `video` as `request_id` in `extra`, and `duration_seconds` only when the length is known.

Local video and audio paths reach `generate()` as paths; upload them through `tools.fal_media_inputs.prepare_media_input(value, kind=..., managed=..., task_id=...)`, or `prepare_media_batch([(value, kind), ...], ...)` when one job mixes kinds (every input is validated before the first upload) (guarded read, inside the agent's sandbox when there is one, then FAL storage or the Nous managed upload route).

## Model families and endpoint routing (the FAL pattern)

When your backend has multiple endpoints per "model" — like FAL, where every family (Veo 3.1, Pixverse v6, Kling O3) has both a `/text-to-video` and an `/image-to-video` URL — represent each **family** as one catalog entry. Your `generate()` picks the right endpoint based on whether `image_url` was passed:

```python
FAMILIES = {
    "veo3.1": {
        "text_endpoint": "fal-ai/veo3.1",
        "image_endpoint": "fal-ai/veo3.1/image-to-video",
        # ... family-specific capability flags ...
    },
}

def generate(self, prompt, *, image_url=None, model=None, **kwargs):
    family_id, family = _resolve_family(model)
    endpoint = family["image_endpoint"] if image_url else family["text_endpoint"]
    # ... build payload from family's declared capability flags, call endpoint ...
```

The user picks `veo3.1` once in `hermes tools`. The agent never thinks about endpoints — it just passes (or doesn't pass) `image_url`.

## Selection precedence

The tool uses a nonblank `video_gen.model` from `config.yaml`, or asks the active provider for its `default_model()`. A `model` in the agent's tool call is ignored, so the LLM cannot switch backends or billing tiers on its own.

For FAL, when the tool has no `video_gen.model`, `default_model()` preserves the first nonblank selection from:

1. `FAL_VIDEO_MODEL` env var
2. `video_gen.fal.model` in `config.yaml`
3. The built-in default family

The FAL provider ranks the same sources the same way everywhere: an explicit `generate(model=...)`, then `video_gen.model`, then `FAL_VIDEO_MODEL`, then `video_gen.fal.model`. Dispatch, the tool schema and `capabilities()` therefore always describe the same family. A selection resolves only when it is one of these, tried in this order:

1. a family ID (`seedance-2.0-mini`)
2. a declared endpoint (`bytedance/seedance-2.0/mini/text-to-video`)
3. `<vendor>/<family ID>` (`lightricks/ltx-2.5`, even though LTX 2.5 Pro shares that path)
4. an endpoint stem without its modality leaf (`bytedance/seedance-2.0/mini`), only when exactly one family owns it; a stem shared by two tiers (`fal-ai/wan/v2.2-a14b`) is refused

Trailing slashes are ignored. A misspelled path such as `bytedance/seedance-2.0/mni/text-to-video` is unknown: it is never matched by a family name inside it. An unknown nonblank selection returns `invalid_model`, naming the requested value and known families, without submitting a job. It never falls through to another family; only blank or absent selections use the next source or default.

## Response shape

`success_response()` and `error_response()` produce the dict shape every backend returns. Use them — don't hand-roll the dict.

Success keys: `success`, `video` (URL or absolute path), `model`, `prompt`, `modality` (`"text"` or `"image"`), `aspect_ratio`, `duration`, `provider`, plus `extra`.

Error keys: `success`, `video` (None), `error`, `error_type`, `model`, `prompt`, `aspect_ratio`, `provider`.

## Where to save artifacts

If your backend returns base64, use `save_b64_video()` to write under `$HERMES_HOME/cache/videos/`. For raw bytes from a follow-up HTTP fetch, use `save_bytes_video()`. Otherwise return the upstream URL directly — the gateway resolves remote URLs on delivery.

## Testing

Drop a smoke test under `tests/plugins/video_gen/test_<name>_plugin.py`. The xAI and FAL tests show the pattern — register, verify catalog, exercise routing both with and without `image_url`, assert clean error responses on missing auth.
