---
sidebar_position: 12
title: "Video Generation Provider Plugins"
description: "How to build a video-generation backend plugin for Hermes Agent"
---

# Building a Video Generation Provider Plugin

:::caution[Legacy native API]
`ctx.register_video_gen_provider` is deprecated for Python plugins. Use `plugin.provider(...)` with [`VideoGenProvider`](./plugins/sdk/providers.md#video-gen-provider); start with the [Python SDK guide](./plugins/sdk-guide.md).
Starting January 31, 2027, plugin catalog CI rejects Python plugins that still use it. [Migrate now](./plugins/sdk-guide.md#migrate-a-native-plugin).
:::

Video-gen provider plugins register a backend that services every `video_generate` tool call. Built-in providers (xAI, FAL, OpenRouter, DeepInfra) ship as plugins. Add a new one, or override a bundled one, by dropping a directory into `plugins/video_gen/<name>/`.

:::tip
Video-gen mirrors [Image Generation Provider Plugins](./image-gen-provider-plugin.md) almost line-for-line — if you've built an image-gen backend, you already know the shape. The main differences: a `capabilities()` method advertising modalities/aspect-ratios/durations, and a routing convention (pass `image_url` to use image-to-video, omit it to use text-to-video — the provider picks the right endpoint internally).
:::

## The unified surface

The `video_generate` tool selects an operation from the media you provide:

- **Text-to-video** — call with `prompt` only. The provider routes to its text-to-video endpoint.
- **Image-to-video** — call with `prompt` + `image_url`. The provider routes to its image-to-video endpoint.

- **Reference-to-video** — supply one or more reference lists. Unlike a first frame, these can guide identity, style, motion, or sound without fixing the opening composition.
- **Edit or extend** — pass `video_url` with `model_options.operation` on supported families. Seedance 2.5 and 2.6 instead use a reference clip and `model_options.task` (see below). Muse Video 2 edits the first clip in `reference_video_urls`.
- **Talking avatar** — pass an image and a speech track on an avatar model.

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
| `prompt` | Text instruction (required; use `""` when supplying a Kling storyboard) |
| `model_options` | Model-specific controls, advertised as a closed object by `capabilities()` |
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

Return `"aspect_ratio_follows_input": True` when a start image sets your model's framing, or the model picks a ratio itself beside a reference clip. `generate()` then receives no `aspect_ratio` when the caller omits it, rather than the tool's 16:9 default.

By default the tool rounds or drops a control it cannot read. Return `"strict_duration": True` to refuse a `duration` that is not a whole number, such as `30.9` or `"4.5"`, or falls outside your `min_duration`–`max_duration`, before any file is read; integer strings and omissions still work. `"strict_controls": True` does the same for an `audio`, `upscale`, `seed`, `aspect_ratio`, `resolution` or `negative_prompt` it cannot read. A blank string counts as unreadable, except a blank `negative_prompt`, which asks for nothing; only an absent or null setting is an omission. Repeat the range check and check choices in `generate()`, which callers can use directly; `agent.video_gen_provider.whole_number(name, value)` reads a raw number the same way.

Advertise the end frame and camera moves with `"supports_end_image": True` and `"camera_motions": [...]`, and reference lists with `"max_reference_images"`, `"max_reference_videos"` and `"max_reference_audios"` (0 or absent = not taken) in `capabilities()`. Repeat them per model in `list_models()` entries when support differs by model, as callers like the media studio read those. `video_generate` refuses an input the configured model does not advertise, or a list longer than its limit, before calling `generate()`; a provider that still receives one it cannot honour returns an error instead of dropping it. Reference videos and audio reach `generate()` as given (HTTPS URL, `data:` URL or a local path, which the tool layer confines under a sandboxed terminal backend), so a provider advertising them resolves local files itself.

### Reference-to-video on FAL

Both direct FAL and Nous pass native reference fields to the selected endpoint. Managed access requires a price on the gateway; a published schema alone does not guarantee billing availability. Seedance 2.0 base references are direct-only because fal does not publish a price for that endpoint. Hermes never silently changes the selected tier.

| Family | Images / video clips / audio clips | Constraints |
|---|---|---|
| `seedance-2.5`, `seedance-2.6` | 30 / 10 / 10 | 50 files total; audio alone is allowed; reference video is billed alongside output |
| `seedance-2.6-flash` | 10 / 5 / 5 | Audio alone is allowed; reference video is billed alongside output |
| `seedance-2.0`, `seedance-2.0-mini`, `seedance-2.0-fast` | 9 / 3 / 3 | 12 total; audio needs an image or video |
| `wan-3.0`, `wan-3.0-prime` | 10 / 5 / 5 | |
| `wan-2.6` | 0 / 3 / 0 | At least one video; 5 or 10 s |
| `happy-wan`, `happy-wan-prime` | 50 / 10 / 10 | |
| `minimax-h3`, `minimax-h3-max`, `minimax-h3-max-turbo` | 9 / 3 / 3 | 12 total |
| `gemini-omni-flash` | 10 / 3 / 0 | |
| `muse-video-2` | 20 / 5 / 5 | Any kind works alone, including audio; clips at least 4 s each, 30 s combined |
| `kling-o3` | 7 / 0 / 0 | For character elements see below |
| `grok-imagine`, `grok-imagine-1.5` | 7 / 0 / 0 | At least one image; 480p or 720p |
| `happy-horse` | 9 / 0 / 0 | At least one image |
| `veo3.1` | 3 / 0 / 0 | 8 seconds only |
| `wan-2.7` | 3 / 3 / 0 | 3 total; 2–10 seconds |
| `flux-3` | 10 / 0 / 0 | One frame index per image, explicitly timed |

Use local files, data URLs or fetchable HTTPS URLs. Local files are staged together before upload; uploaded media can be accessible by link. Remote URLs pass through to the vendor. Media format, combined duration and size limits still apply. Do not combine ordinary references with a start frame, end frame or camera preset.

#### Swap a person or object in a clip (Seedance 2.5 and 2.6)

```json
{
  "prompt": "Replace the mug in @Video1 with the blue cup in @Image1. Keep the camera motion.",
  "reference_video_urls": ["desk.mp4"],
  "reference_image_urls": ["cup.png"],
  "resolution": "720p",
  "model_options": {"task": "editing", "return_last_frame": true}
}
```

`editing` follows the source framing and duration. Use `extension` to continue a clip, `reference` for visual guidance, or `auto` for model selection of the task. Ordinary reference clips are MP4/MOV, 1.8–30.2 s each, up to 200 MB each and 30.2 s combined. A single extension source may run up to 120 s; only the last 30.2 s guide generation. Both input and output video count toward the charge. Current limits and pricing: [2.5](https://fal.ai/models/bytedance/seedance-2.5/reference-to-video/api), [2.6](https://fal.ai/models/bytedance/seedance-2.6/reference-to-video/api).

For Seedance 2.5 `draft` omit resolution or specify 480p. Seedance 2.6 runs at 720p, 1080p or 4k and has no drafts; 2.6 Flash takes the same settings at 720p or 1080p. It refuses a setting it cannot run as given (480p, 45 seconds, a seed without references) rather than adjusting it. Its `aspect_ratio` also takes `auto`; a start image always sets the framing, and with ordinary reference clips an omitted ratio means `auto`: the model decides, which may not match the clip. Omit duration for editing and aspect ratio for both editing and extension. `codec`, `output_format` and `bitrate_mode` select the encoding. When available, the result includes `last_frame_url`, `draft_id` and `seed`.

#### Edit, restyle or swap in a clip (Muse Video 2)

```json
{
  "prompt": "Replace the person in @Video1 with the woman in @Image1, speaking with the voice in @Audio1. Keep the camera move.",
  "reference_video_urls": ["street.mp4"],
  "reference_image_urls": ["woman.png"],
  "reference_audio_urls": ["voice.mp3"],
  "duration": 8
}
```

Put the clip to edit first. `@Image1`, `@Video1` and `@Audio1` number each list in order, and further clips act as references. There is no task switch: the prompt says what changes, and the same call covers object swaps, person swaps and style edits. Any `reference_video_urls` entry selects the video-to-video endpoint; images or audio without a clip select reference-to-video.

- **Length:** 4–30 whole seconds. When omitted, fal renders 5 seconds, not the source length.
- **Framing:** when `aspect_ratio` is omitted, fal uses the supported ratio closest to the start image or first clip. Without either it is 16:9.
- **Output:** 720p with generated audio, always. There is no seed, negative prompt, end frame or audio switch. Hermes refuses these, and out-of-range values, instead of adjusting them.
- **Audio references:** the first 30 seconds of each are used.
- **Price:** $0.08 per output second, plus $0.08 per second of every input clip. [Current limits and pricing](https://fal.ai/models/meta/muse-video-2/video-to-video/api).

Hermes does not measure clip length, so fal reports clips that are too short or too long.

#### Reuse a character and direct the shots (Kling O3)

```json
{
  "prompt": "",
  "reference_image_urls": ["front.png", "profile.png", "harbour.png"],
  "model_options": {
    "elements": [{"frontal_image": 0, "reference_images": [1]}],
    "multi_prompt": [
      {"prompt": "@Element1 steps onto the pier in @Image1", "duration": 3},
      {"prompt": "Close up as @Element1 looks up", "duration": 4}
    ]
  }
}
```

Direct FAL uploads original character views to fal storage when the batch exceeds the inline limit, rather than shrinking them below the required dimensions. On plans without uploads, use smaller files or HTTPS links.

Indices start at zero in the input lists; prompt tags start at one. Unused O3 images become the style list, so `@Image1` above means `harbour.png`. Each character takes a front view plus 1–3 additional views or a video index (`{"video": 0}`); only one video element is allowed. Voice IDs are tied to the direct FAL account. Kling 3.0 Standard, Pro and 4K require `image_url` for elements and do not accept leftover style images. Turbo models take storyboards but not elements. Kling 4.5 Preview takes start and end frames, not elements or shot lists.

#### Time keyframes (FLUX 3)

For a five-second clip set `duration: 5`, `reference_image_urls: ["start.png", "middle.png", "end.png"]` and `model_options: {"frame_indices": [0, 60, 120]}`. Positions must be distinct and within `0` through `duration × 24`.

## Source video and driving audio

For an existing clip, use `video_url` with `model_options: {"operation": "edit"}` or `{"operation": "extend"}`. A single available operation is implied. If both exist, choose explicitly; Grok Imagine 1.5 keeps its existing edit default.

| Operation | Families |
|---|---|
| Both | Grok Imagine and 1.5, FLUX 3, Happy Wan and Prime, LTX 2.3 (22B) |
| Edit | Kling O3, Wan 2.7, Gemini Omni Flash, Happy Horse, Luma Ray 3.2 |
| Extend | MiniMax H3 Max and Max Turbo, PixVerse v6, Veo 3.1 (Veo clip only) |

For Kling 3.0 Standard/Pro and 2.6 Pro motion transfer, provide the movement clip as `video_url`, one subject in `reference_image_urls`, and `model_options: {"operation": "motion", "character_orientation": "video"}`. Choose `image` orientation to follow the reference image (up to 10 seconds) or `video` to follow the clip (up to 30 seconds).

Clip operations have their own limits. For example, Kling O3 editing accepts up to four reference images alongside the clip, while Veo extends by seven seconds and takes no duration argument.

| Parameter | What it does |
|---|---|
| `video_url` | Source clip to edit or extend (HTTPS URL, local file path, or the `video` of an earlier result) |
| `source_request_id` | The `request_id` of the earlier result whose `video` is passed as `video_url` |
| `audio_url` | Speech that drives a talking avatar, together with `image_url` (the face) |

They are opt-in per model. Declare a spec in `capabilities()` and the tool advertises the input for that model only:

```python
"video_input": {"operation": "edit", "params": ["resolution"], "resolutions": ["auto", "480p", "720p"],
                "note": "edit a clip: pass `video_url` ..."},
"audio_input": {"operation": "avatar", "params": ["resolution", "duration", "seed"], "resolutions": ["480p", "720p"],
                "requires_image": True, "note": "talking avatar: ..."},
```

`params` lists the optional arguments the operation honours; `resolutions`, `min_duration` / `max_duration` and `default_resolution` bound them. `agent.video_gen_provider.check_media_request(caps, args)` judges a call against those specs: blank or non-string media, mixing with undeclared references / end frames / camera moves, params outside the spec, and out-of-range numbers are refused. `video_generate` runs it before anything is read or uploaded; run it in `generate()` too so direct callers get the same refusals. `generate()` receives the validated `video_url` / `audio_url` / `source_request_id` / `resolution` / `duration` / `seed` and no text-path defaults. Return the id of the job that produced `video` as `request_id` in `extra`, and `duration_seconds` only when the length is known.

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