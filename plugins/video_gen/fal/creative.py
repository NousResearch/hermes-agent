"""Simple model-specific creative controls for FAL video families (``model_options``).

Scalar, fal-native fields only (booleans, bounded numbers, enums) taken from each endpoint's live OpenAPI schema
(audit 2026-12-20). Keyed by family and generation modality (``text``/``image``/``reference``/``avatar``); a field is
sent under its own fal name, unchanged. Deliberately absent: moderation switches, media URLs, model/billing/routing
knobs, ``end_user_id``, fields the core tool already owns (prompt, duration, aspect, resolution, seed, audio), and
anything already handled by ``controls.py``/``kling.py``/``video_ops.py``.
"""
from __future__ import annotations

import math
from typing import Any

MODALITIES = ("text", "image", "reference", "avatar")

# family_id -> modality -> field -> JSON-schema subset (type, enum | minimum/maximum, default, description)
_CONTROLS: dict[str, dict[str, dict[str, dict[str, Any]]]] = {'hailuo-02': {'image': {'prompt_optimizer': {'default': True,
                                              'description': "Whether to use the model's prompt optimizer",
                                              'type': 'boolean'}},
               'text': {'prompt_optimizer': {'default': True,
                                             'description': "Whether to use the model's prompt optimizer",
                                             'type': 'boolean'}}},
 'hailuo-02-pro': {'image': {'prompt_optimizer': {'default': True,
                                                  'description': "Whether to use the model's prompt optimizer",
                                                  'type': 'boolean'}},
                   'text': {'prompt_optimizer': {'default': True,
                                                 'description': "Whether to use the model's prompt optimizer",
                                                 'type': 'boolean'}}},
 'hailuo-2.3': {'image': {'prompt_optimizer': {'default': True,
                                               'description': "Whether to use the model's prompt optimizer",
                                               'type': 'boolean'}},
                'text': {'prompt_optimizer': {'default': True,
                                              'description': "Whether to use the model's prompt optimizer",
                                              'type': 'boolean'}}},
 'hailuo-2.3-pro': {'image': {'prompt_optimizer': {'default': True,
                                                   'description': "Whether to use the model's prompt optimizer",
                                                   'type': 'boolean'}},
                    'text': {'prompt_optimizer': {'default': True,
                                                  'description': "Whether to use the model's prompt optimizer",
                                                  'type': 'boolean'}}},
 'happy-wan-prime': {'image': {'hdr': {'default': False,
                                       'description': 'Output HDR video. Requires 4k resolution.',
                                       'type': 'boolean'}},
                     'reference': {'hdr': {'default': False,
                                           'description': 'Output HDR video. Requires 4k resolution.',
                                           'type': 'boolean'}},
                     'text': {'hdr': {'default': False,
                                      'description': 'Output HDR video. Requires 4k resolution.',
                                      'type': 'boolean'}}},
 'infinitalk': {'avatar': {'acceleration': {'default': 'regular',
                                            'description': 'The acceleration level to use for generation.',
                                            'enum': ['none', 'regular', 'high'],
                                            'type': 'string'}}},
 'kling-v2.5-turbo-pro': {'image': {'cfg_scale': {'default': 0.5,
                                                  'description': 'The CFG (Classifier Free Guidance) scale is a '
                                                                 'measure of how close you want             the '
                                                                 'model to stick to your prompt.',
                                                  'maximum': 1,
                                                  'minimum': 0,
                                                  'type': 'number'}},
                          'text': {'cfg_scale': {'default': 0.5,
                                                 'description': 'The CFG (Classifier Free Guidance) scale is a '
                                                                'measure of how close you want             the model '
                                                                'to stick to your prompt.',
                                                 'maximum': 1,
                                                 'minimum': 0,
                                                 'type': 'number'}}},
 'kling-v2.6-pro': {'text': {'cfg_scale': {'default': 0.5,
                                           'description': 'The CFG (Classifier Free Guidance) scale is a measure of '
                                                          'how close you want             the model to stick to your '
                                                          'prompt.',
                                           'maximum': 1,
                                           'minimum': 0,
                                           'type': 'number'}}},
 'kling-v3': {'image': {'cfg_scale': {'default': 0.5,
                                      'description': 'The CFG (Classifier Free Guidance) scale is a measure of how '
                                                     'close you want             the model to stick to your prompt.',
                                      'maximum': 1,
                                      'minimum': 0,
                                      'type': 'number'}},
              'text': {'cfg_scale': {'default': 0.5,
                                     'description': 'The CFG (Classifier Free Guidance) scale is a measure of how '
                                                    'close you want             the model to stick to your prompt.',
                                     'maximum': 1,
                                     'minimum': 0,
                                     'type': 'number'}}},
 'kling-v3-4k': {'image': {'cfg_scale': {'default': 0.5,
                                         'description': 'The CFG (Classifier Free Guidance) scale is a measure of '
                                                        'how close you want             the model to stick to your '
                                                        'prompt.',
                                         'maximum': 1,
                                         'minimum': 0,
                                         'type': 'number'}},
                 'text': {'cfg_scale': {'default': 0.5,
                                        'description': 'The CFG (Classifier Free Guidance) scale is a measure of how '
                                                       'close you want             the model to stick to your '
                                                       'prompt.',
                                        'maximum': 1,
                                        'minimum': 0,
                                        'type': 'number'}}},
 'kling-v3-pro': {'image': {'cfg_scale': {'default': 0.5,
                                          'description': 'The CFG (Classifier Free Guidance) scale is a measure of '
                                                         'how close you want             the model to stick to your '
                                                         'prompt.',
                                          'maximum': 1,
                                          'minimum': 0,
                                          'type': 'number'}},
                  'text': {'cfg_scale': {'default': 0.5,
                                         'description': 'The CFG (Classifier Free Guidance) scale is a measure of '
                                                        'how close you want             the model to stick to your '
                                                        'prompt.',
                                         'maximum': 1,
                                         'minimum': 0,
                                         'type': 'number'}}},
 'ltx-2.3': {'image': {'acceleration': {'default': 'regular',
                                        'description': 'The acceleration level to use.',
                                        'enum': ['none', 'regular', 'high', 'full'],
                                        'type': 'string'},
                       'audio_cfg_scale': {'default': 7,
                                           'description': 'The Classifier-Free Guidance (CFG) scale for the audio. '
                                                          'Higher values result in more consistent and focused audio '
                                                          'content.',
                                           'maximum': 20,
                                           'minimum': 1,
                                           'type': 'number'},
                       'audio_modality_scale': {'default': 3,
                                                'description': 'The modality scale for the audio. Controls the ratio '
                                                               'between video and audio modalities.',
                                                'maximum': 10,
                                                'minimum': 0,
                                                'type': 'number'},
                       'audio_rescaling_scale': {'default': 0.7,
                                                 'description': 'The rescaling scale for the audio. Controls the '
                                                                'ratio between classifier-free guidance and '
                                                                'spatiotemporal guidance.',
                                                 'maximum': 1,
                                                 'minimum': 0,
                                                 'type': 'number'},
                       'audio_stg_scale': {'default': 0,
                                           'description': 'The Spatiotemporal Guidance (STG) scale for the audio. '
                                                          'Higher values result in more consistent and focused audio '
                                                          'content.',
                                           'maximum': 20,
                                           'minimum': 0,
                                           'type': 'number'},
                       'camera_lora': {'default': 'none',
                                       'description': 'The camera LoRA to use. This allows you to control the camera '
                                                      'movement of the generated video more accurately than just '
                                                      'prompting the model to move the camera.',
                                       'enum': ['dolly_in',
                                                'dolly_out',
                                                'dolly_left',
                                                'dolly_right',
                                                'jib_up',
                                                'jib_down',
                                                'static',
                                                'none'],
                                       'type': 'string'},
                       'camera_lora_scale': {'default': 1,
                                             'description': 'The scale of the camera LoRA to use. This allows you to '
                                                            'control the camera movement of the generated video more '
                                                            'accurately than just prompting the model to move',
                                             'maximum': 1,
                                             'minimum': 0,
                                             'type': 'number'},
                       'distill_lora_first_pass_scale': {'default': 0.2,
                                                         'description': 'The scale of the distill LoRA to use for '
                                                                        'the first pass. Set to 0 to disable.',
                                                         'maximum': 1,
                                                         'minimum': 0,
                                                         'type': 'number'},
                       'distill_lora_second_pass_scale': {'default': 0.5,
                                                          'description': 'The scale of the distill LoRA to use for '
                                                                         'the second and subsequent passes.',
                                                          'maximum': 1,
                                                          'minimum': 0,
                                                          'type': 'number'},
                       'enable_prompt_expansion': {'default': True,
                                                   'description': 'Whether to enable prompt expansion.',
                                                   'type': 'boolean'},
                       'end_image_strength': {'default': 1,
                                              'description': 'The strength of the end image to use for the video '
                                                             'generation.',
                                              'maximum': 1,
                                              'minimum': 0,
                                              'type': 'number'},
                       'fps': {'default': 24,
                               'description': 'The frames per second of the generated video.',
                               'maximum': 60,
                               'minimum': 1,
                               'type': 'number'},
                       'gradient_estimation_gamma': {'default': 2,
                                                     'description': 'The gamma of gradient estimation during '
                                                                    'denoising. Set to 0 to disable.',
                                                     'maximum': 10,
                                                     'minimum': 0,
                                                     'type': 'number'},
                       'image_strength': {'default': 1,
                                          'description': 'The strength of the image to use for the video generation.',
                                          'maximum': 1,
                                          'minimum': 0,
                                          'type': 'number'},
                       'interpolation_direction': {'default': 'forward',
                                                   'description': 'The direction to interpolate the image sequence '
                                                                  "in. 'Forward' goes from the start image to the "
                                                                  "end image, 'Backward' goes from the end image to "
                                                                  'the start image.',
                                                   'enum': ['forward', 'backward'],
                                                   'type': 'string'},
                       'num_inference_steps': {'default': 40,
                                               'description': 'The number of inference steps to use.',
                                               'maximum': 50,
                                               'minimum': 8,
                                               'type': 'integer'},
                       'scheduler': {'default': 'ltx2',
                                     'description': 'The scheduler to use.',
                                     'enum': ['ltx2', 'linear_quadratic', 'beta'],
                                     'type': 'string'},
                       'use_multiscale': {'default': True,
                                          'description': 'Whether to use multi-scale generation. If True, the model '
                                                         'will generate the video at a smaller scale first, then use '
                                                         'the smaller video to guide the generation o',
                                          'type': 'boolean'},
                       'use_restart_sampling': {'default': False,
                                                'description': 'Whether to use restart sampling. This will inject a '
                                                               'small amount of noise during each denoising step, '
                                                               'which can help improve the quality of the generated '
                                                               'video.',
                                                'type': 'boolean'},
                       'video_cfg_scale': {'default': 3,
                                           'description': 'The Classifier-Free Guidance (CFG) scale for the video. '
                                                          'Higher values result in more consistent and focused video '
                                                          'content.',
                                           'maximum': 20,
                                           'minimum': 1,
                                           'type': 'number'},
                       'video_modality_scale': {'default': 3,
                                                'description': 'The modality scale for the video. Controls the ratio '
                                                               'between video and audio modalities.',
                                                'maximum': 10,
                                                'minimum': 0,
                                                'type': 'number'},
                       'video_quality': {'default': 'high',
                                         'description': 'The quality of the generated video.',
                                         'enum': ['low', 'medium', 'high', 'maximum'],
                                         'type': 'string'},
                       'video_rescaling_scale': {'default': 0.7,
                                                 'description': 'The rescaling scale for the video. Controls the '
                                                                'ratio between classifier-free guidance and '
                                                                'spatiotemporal guidance.',
                                                 'maximum': 1,
                                                 'minimum': 0,
                                                 'type': 'number'},
                       'video_stg_scale': {'default': 0,
                                           'description': 'The Spatiotemporal Guidance (STG) scale for the video. '
                                                          'Higher values result in more consistent and focused video '
                                                          'content.',
                                           'maximum': 20,
                                           'minimum': 0,
                                           'type': 'number'},
                       'video_write_mode': {'default': 'balanced',
                                            'description': 'The write mode of the generated video.',
                                            'enum': ['fast', 'balanced', 'small'],
                                            'type': 'string'}},
             'text': {'acceleration': {'default': 'regular',
                                       'description': 'The acceleration level to use.',
                                       'enum': ['none', 'regular', 'high', 'full'],
                                       'type': 'string'},
                      'audio_cfg_scale': {'default': 7,
                                          'description': 'The Classifier-Free Guidance (CFG) scale for the audio. '
                                                         'Higher values result in more consistent and focused audio '
                                                         'content.',
                                          'maximum': 20,
                                          'minimum': 1,
                                          'type': 'number'},
                      'audio_modality_scale': {'default': 3,
                                               'description': 'The modality scale for the audio. Controls the ratio '
                                                              'between video and audio modalities.',
                                               'maximum': 10,
                                               'minimum': 0,
                                               'type': 'number'},
                      'audio_rescaling_scale': {'default': 0.7,
                                                'description': 'The rescaling scale for the audio. Controls the '
                                                               'ratio between classifier-free guidance and '
                                                               'spatiotemporal guidance.',
                                                'maximum': 1,
                                                'minimum': 0,
                                                'type': 'number'},
                      'audio_stg_scale': {'default': 0,
                                          'description': 'The Spatiotemporal Guidance (STG) scale for the audio. '
                                                         'Higher values result in more consistent and focused audio '
                                                         'content.',
                                          'maximum': 20,
                                          'minimum': 0,
                                          'type': 'number'},
                      'camera_lora': {'default': 'none',
                                      'description': 'The camera LoRA to use. This allows you to control the camera '
                                                     'movement of the generated video more accurately than just '
                                                     'prompting the model to move the camera.',
                                      'enum': ['dolly_in',
                                               'dolly_out',
                                               'dolly_left',
                                               'dolly_right',
                                               'jib_up',
                                               'jib_down',
                                               'static',
                                               'none'],
                                      'type': 'string'},
                      'camera_lora_scale': {'default': 1,
                                            'description': 'The scale of the camera LoRA to use. This allows you to '
                                                           'control the camera movement of the generated video more '
                                                           'accurately than just prompting the model to move',
                                            'maximum': 1,
                                            'minimum': 0,
                                            'type': 'number'},
                      'distill_lora_first_pass_scale': {'default': 0.2,
                                                        'description': 'The scale of the distill LoRA to use for the '
                                                                       'first pass. Set to 0 to disable.',
                                                        'maximum': 1,
                                                        'minimum': 0,
                                                        'type': 'number'},
                      'distill_lora_second_pass_scale': {'default': 0.5,
                                                         'description': 'The scale of the distill LoRA to use for '
                                                                        'the second and subsequent passes.',
                                                         'maximum': 1,
                                                         'minimum': 0,
                                                         'type': 'number'},
                      'enable_prompt_expansion': {'default': True,
                                                  'description': 'Whether to enable prompt expansion.',
                                                  'type': 'boolean'},
                      'fps': {'default': 24,
                              'description': 'The frames per second of the generated video.',
                              'maximum': 60,
                              'minimum': 1,
                              'type': 'number'},
                      'gradient_estimation_gamma': {'default': 2,
                                                    'description': 'The gamma of gradient estimation during '
                                                                   'denoising. Set to 0 to disable.',
                                                    'maximum': 10,
                                                    'minimum': 0,
                                                    'type': 'number'},
                      'num_inference_steps': {'default': 40,
                                              'description': 'The number of inference steps to use.',
                                              'maximum': 50,
                                              'minimum': 8,
                                              'type': 'integer'},
                      'scheduler': {'default': 'ltx2',
                                    'description': 'The scheduler to use.',
                                    'enum': ['ltx2', 'linear_quadratic', 'beta'],
                                    'type': 'string'},
                      'use_multiscale': {'default': True,
                                         'description': 'Whether to use multi-scale generation. If True, the model '
                                                        'will generate the video at a smaller scale first, then use '
                                                        'the smaller video to guide the generation o',
                                         'type': 'boolean'},
                      'use_restart_sampling': {'default': False,
                                               'description': 'Whether to use restart sampling. This will inject a '
                                                              'small amount of noise during each denoising step, '
                                                              'which can help improve the quality of the generated '
                                                              'video.',
                                               'type': 'boolean'},
                      'video_cfg_scale': {'default': 3,
                                          'description': 'The Classifier-Free Guidance (CFG) scale for the video. '
                                                         'Higher values result in more consistent and focused video '
                                                         'content.',
                                          'maximum': 20,
                                          'minimum': 1,
                                          'type': 'number'},
                      'video_modality_scale': {'default': 3,
                                               'description': 'The modality scale for the video. Controls the ratio '
                                                              'between video and audio modalities.',
                                               'maximum': 10,
                                               'minimum': 0,
                                               'type': 'number'},
                      'video_quality': {'default': 'high',
                                        'description': 'The quality of the generated video.',
                                        'enum': ['low', 'medium', 'high', 'maximum'],
                                        'type': 'string'},
                      'video_rescaling_scale': {'default': 0.7,
                                                'description': 'The rescaling scale for the video. Controls the '
                                                               'ratio between classifier-free guidance and '
                                                               'spatiotemporal guidance.',
                                                'maximum': 1,
                                                'minimum': 0,
                                                'type': 'number'},
                      'video_stg_scale': {'default': 0,
                                          'description': 'The Spatiotemporal Guidance (STG) scale for the video. '
                                                         'Higher values result in more consistent and focused video '
                                                         'content.',
                                          'maximum': 20,
                                          'minimum': 0,
                                          'type': 'number'},
                      'video_write_mode': {'default': 'balanced',
                                           'description': 'The write mode of the generated video.',
                                           'enum': ['fast', 'balanced', 'small'],
                                           'type': 'string'}}},
 'ltx-2.3-fast': {'image': {'fps': {'default': 25,
                                    'description': 'The frames per second of the generated video',
                                    'enum': [24, 25, 48, 50],
                                    'type': 'integer'}},
                  'text': {'fps': {'default': 25,
                                   'description': 'The frames per second of the generated video',
                                   'enum': [24, 25, 48, 50],
                                   'type': 'integer'}}},
 'ltx-2.5': {'image': {'fps': {'default': 25,
                               'description': 'The frames per second of the generated video.',
                               'enum': [24, 25, 48, 50],
                               'type': 'integer'}},
             'text': {'fps': {'default': 25,
                              'description': 'The frames per second of the generated video.',
                              'enum': [24, 25, 48, 50],
                              'type': 'integer'}}},
 'ltx-2.5-pro': {'image': {'fps': {'default': 25,
                                   'description': 'The frames per second of the generated video.',
                                   'enum': [24, 25, 50],
                                   'type': 'integer'}},
                 'text': {'fps': {'default': 25,
                                  'description': 'The frames per second of the generated video.',
                                  'enum': [24, 25, 50],
                                  'type': 'integer'}}},
 'luma-ray-3.2': {'image': {'hdr': {'default': False,
                                    'description': 'Generate an HDR-encoded MP4. Requires HDR access on the account '
                                                   'and a resolution of 720p or 1080p; not supported with loop.',
                                    'type': 'boolean'},
                            'loop': {'default': False,
                                     'description': 'Generate a seamless loop. Only valid for standard-dynamic-range '
                                                    'generations without an end frame or keyframes.',
                                     'type': 'boolean'}},
                  'text': {'hdr': {'default': False,
                                   'description': 'Generate an HDR-encoded MP4. Requires HDR access on the account '
                                                  'and a resolution of 720p or 1080p; not supported with 10s or '
                                                  'loop.',
                                   'type': 'boolean'},
                           'loop': {'default': False,
                                    'description': 'Generate a seamless loop. Only valid for 5s, '
                                                   'standard-dynamic-range generations without an end frame.',
                                    'type': 'boolean'}}},
 'minimax-h3': {'image': {'prompt_expansion_mode': {'default': 'balanced',
                                                    'description': 'How much effort to spend rewriting the prompt '
                                                                   "before generation. 'disabled' skips prompt "
                                                                   "expansion. 'fast' returns in about a second. "
                                                                   "'balanced' picks per reque",
                                                    'enum': ['disabled', 'fast', 'balanced', 'quality'],
                                                    'type': 'string'}},
                'reference': {'prompt_expansion_mode': {'default': 'balanced',
                                                        'description': 'How much effort to spend rewriting the '
                                                                       "prompt before generation. 'disabled' skips "
                                                                       "prompt expansion. 'fast' returns in about a "
                                                                       "second. 'balanced' picks per reque",
                                                        'enum': ['disabled', 'fast', 'balanced', 'quality'],
                                                        'type': 'string'}},
                'text': {'prompt_expansion_mode': {'default': 'balanced',
                                                   'description': 'How much effort to spend rewriting the prompt '
                                                                  "before generation. 'disabled' skips prompt "
                                                                  "expansion. 'fast' returns in about a second. "
                                                                  "'balanced' picks per reque",
                                                   'enum': ['disabled', 'fast', 'balanced', 'quality'],
                                                   'type': 'string'}}},
 'pixverse-v6': {'image': {'generate_multi_clip_switch': {'default': False,
                                                          'description': 'Enable multi-clip generation with dynamic '
                                                                         'camera changes',
                                                          'type': 'boolean'},
                           'style': {'description': 'The style of the generated video',
                                     'enum': ['anime', '3d_animation', 'clay', 'comic', 'cyberpunk'],
                                     'type': 'string'},
                           'thinking_type': {'description': "Prompt optimization mode: 'enabled' to optimize, "
                                                            "'disabled' to turn off, 'auto' for model decision",
                                             'enum': ['enabled', 'disabled', 'auto'],
                                             'type': 'string'}},
                 'text': {'generate_multi_clip_switch': {'default': False,
                                                         'description': 'Enable multi-clip generation with dynamic '
                                                                        'camera changes',
                                                         'type': 'boolean'},
                          'style': {'description': 'The style of the generated video',
                                    'enum': ['anime', '3d_animation', 'clay', 'comic', 'cyberpunk'],
                                    'type': 'string'},
                          'thinking_type': {'description': "Prompt optimization mode: 'enabled' to optimize, "
                                                           "'disabled' to turn off, 'auto' for model decision",
                                            'enum': ['enabled', 'disabled', 'auto'],
                                            'type': 'string'}}},
 'seedance-1.0-pro': {'image': {'camera_fixed': {'default': False,
                                                 'description': 'Whether to fix the camera position',
                                                 'type': 'boolean'}},
                      'text': {'camera_fixed': {'default': False,
                                                'description': 'Whether to fix the camera position',
                                                'type': 'boolean'}}},
 'seedance-1.0-pro-fast': {'image': {'camera_fixed': {'default': False,
                                                      'description': 'Whether to fix the camera position',
                                                      'type': 'boolean'}},
                           'text': {'camera_fixed': {'default': False,
                                                     'description': 'Whether to fix the camera position',
                                                     'type': 'boolean'}}},
 'seedance-1.5-pro': {'image': {'camera_fixed': {'default': False,
                                                 'description': 'Whether to fix the camera position',
                                                 'type': 'boolean'}},
                      'text': {'camera_fixed': {'default': False,
                                                'description': 'Whether to fix the camera position',
                                                'type': 'boolean'}}},
 'veo3.1': {'image': {'auto_fix': {'default': False,
                                   'description': 'Whether to automatically attempt to fix prompts that fail content '
                                                  'policy or other validation checks by rewriting them.',
                                   'type': 'boolean'}},
            'text': {'auto_fix': {'default': True,
                                  'description': 'Whether to automatically attempt to fix prompts that fail content '
                                                 'policy or other validation checks by rewriting them.',
                                  'type': 'boolean'}}},
 'wan-2.2': {'image': {'acceleration': {'default': 'regular',
                                        'description': 'Acceleration level to use. The more acceleration, the faster '
                                                       'the generation, but with lower quality. The recommended '
                                                       "value is 'regular'.",
                                        'enum': ['none', 'regular'],
                                        'type': 'string'},
                       'adjust_fps_for_interpolation': {'default': True,
                                                        'description': 'If true, the number of frames per second '
                                                                       'will be multiplied by the number of '
                                                                       'interpolated frames plus one. For example, '
                                                                       'if the generated frames per second is 16',
                                                        'type': 'boolean'},
                       'enable_prompt_expansion': {'default': False,
                                                   'description': 'Whether to enable prompt expansion. This will use '
                                                                  'a large language model to expand the prompt with '
                                                                  'additional details while maintaining the original '
                                                                  'meaning.',
                                                   'type': 'boolean'},
                       'frames_per_second': {'default': 16,
                                             'description': 'Frames per second of the generated video. Must be '
                                                            'between 4 to 60. When using interpolation and '
                                                            '`adjust_fps_for_interpolation` is set to true (default '
                                                            'true,) th',
                                             'maximum': 60,
                                             'minimum': 4,
                                             'type': 'integer'},
                       'guidance_scale': {'default': 3.5,
                                          'description': 'Classifier-free guidance scale. Higher values give better '
                                                         'adherence to the prompt but may decrease quality.',
                                          'maximum': 10,
                                          'minimum': 1,
                                          'type': 'number'},
                       'guidance_scale_2': {'default': 3.5,
                                            'description': 'Guidance scale for the second stage of the model. This '
                                                           'is used to control the adherence to the prompt in the '
                                                           'second stage of the model.',
                                            'maximum': 10,
                                            'minimum': 1,
                                            'type': 'number'},
                       'interpolator_model': {'default': 'film',
                                              'description': 'The model to use for frame interpolation. If None, no '
                                                             'interpolation is applied.',
                                              'enum': ['none', 'film', 'rife'],
                                              'type': 'string'},
                       'num_inference_steps': {'default': 27,
                                               'description': 'Number of inference steps for sampling. Higher values '
                                                              'give better quality but take longer.',
                                               'maximum': 40,
                                               'minimum': 2,
                                               'type': 'integer'},
                       'num_interpolated_frames': {'default': 1,
                                                   'description': 'Number of frames to interpolate between each pair '
                                                                  'of generated frames. Must be between 0 and 4.',
                                                   'maximum': 4,
                                                   'minimum': 0,
                                                   'type': 'integer'},
                       'shift': {'default': 5,
                                 'description': 'Shift value for the video. Must be between 1.0 and 10.0.',
                                 'maximum': 10,
                                 'minimum': 1,
                                 'type': 'number'},
                       'video_quality': {'default': 'high',
                                         'description': 'The quality of the output video. Higher quality means '
                                                        'better visual quality but larger file size.',
                                         'enum': ['low', 'medium', 'high', 'maximum'],
                                         'type': 'string'},
                       'video_write_mode': {'default': 'balanced',
                                            'description': 'The write mode of the output video. Faster write mode '
                                                           'means faster results but larger file size, balanced '
                                                           'write mode is a good compromise between speed and qual',
                                            'enum': ['fast', 'balanced', 'small'],
                                            'type': 'string'}},
             'text': {'acceleration': {'default': 'regular',
                                       'description': 'Acceleration level to use. The more acceleration, the faster '
                                                      'the generation, but with lower quality. The recommended value '
                                                      "is 'regular'.",
                                       'enum': ['none', 'regular'],
                                       'type': 'string'},
                      'adjust_fps_for_interpolation': {'default': True,
                                                       'description': 'If true, the number of frames per second will '
                                                                      'be multiplied by the number of interpolated '
                                                                      'frames plus one. For example, if the '
                                                                      'generated frames per second is 16',
                                                       'type': 'boolean'},
                      'enable_prompt_expansion': {'default': False,
                                                  'description': 'Whether to enable prompt expansion. This will use '
                                                                 'a large language model to expand the prompt with '
                                                                 'additional details while maintaining the original '
                                                                 'meaning.',
                                                  'type': 'boolean'},
                      'frames_per_second': {'default': 16,
                                            'description': 'Frames per second of the generated video. Must be '
                                                           'between 4 to 60. When using interpolation and '
                                                           '`adjust_fps_for_interpolation` is set to true (default '
                                                           'true,) th',
                                            'maximum': 60,
                                            'minimum': 4,
                                            'type': 'integer'},
                      'guidance_scale': {'default': 3.5,
                                         'description': 'Classifier-free guidance scale. Higher values give better '
                                                        'adherence to the prompt but may decrease quality.',
                                         'maximum': 10,
                                         'minimum': 1,
                                         'type': 'number'},
                      'guidance_scale_2': {'default': 4,
                                           'description': 'Guidance scale for the second stage of the model. This is '
                                                          'used to control the adherence to the prompt in the second '
                                                          'stage of the model.',
                                           'maximum': 10,
                                           'minimum': 1,
                                           'type': 'number'},
                      'interpolator_model': {'default': 'film',
                                             'description': 'The model to use for frame interpolation. If None, no '
                                                            'interpolation is applied.',
                                             'enum': ['none', 'film', 'rife'],
                                             'type': 'string'},
                      'num_inference_steps': {'default': 27,
                                              'description': 'Number of inference steps for sampling. Higher values '
                                                             'give better quality but take longer.',
                                              'maximum': 40,
                                              'minimum': 2,
                                              'type': 'integer'},
                      'num_interpolated_frames': {'default': 1,
                                                  'description': 'Number of frames to interpolate between each pair '
                                                                 'of generated frames. Must be between 0 and 4.',
                                                  'maximum': 4,
                                                  'minimum': 0,
                                                  'type': 'integer'},
                      'shift': {'default': 5,
                                'description': 'Shift value for the video. Must be between 1.0 and 10.0.',
                                'maximum': 10,
                                'minimum': 1,
                                'type': 'number'},
                      'video_quality': {'default': 'high',
                                        'description': 'The quality of the output video. Higher quality means better '
                                                       'visual quality but larger file size.',
                                        'enum': ['low', 'medium', 'high', 'maximum'],
                                        'type': 'string'},
                      'video_write_mode': {'default': 'balanced',
                                           'description': 'The write mode of the output video. Faster write mode '
                                                          'means faster results but larger file size, balanced write '
                                                          'mode is a good compromise between speed and qual',
                                           'enum': ['fast', 'balanced', 'small'],
                                           'type': 'string'}}},
 'wan-2.2-5b': {'image': {'adjust_fps_for_interpolation': {'default': True,
                                                           'description': 'If true, the number of frames per second '
                                                                          'will be multiplied by the number of '
                                                                          'interpolated frames plus one. For '
                                                                          'example, if the generated frames per '
                                                                          'second is 16',
                                                           'type': 'boolean'},
                          'enable_prompt_expansion': {'default': False,
                                                      'description': 'Whether to enable prompt expansion. This will '
                                                                     'use a large language model to expand the '
                                                                     'prompt with additional details while '
                                                                     'maintaining the original meaning.',
                                                      'type': 'boolean'},
                          'frames_per_second': {'default': 24,
                                                'description': 'Frames per second of the generated video. Must be '
                                                               'between 4 to 60. When using interpolation and '
                                                               '`adjust_fps_for_interpolation` is set to true '
                                                               '(default true,) th',
                                                'maximum': 60,
                                                'minimum': 4,
                                                'type': 'integer'},
                          'guidance_scale': {'default': 3.5,
                                             'description': 'Classifier-free guidance scale. Higher values give '
                                                            'better adherence to the prompt but may decrease '
                                                            'quality.',
                                             'maximum': 10,
                                             'minimum': 1,
                                             'type': 'number'},
                          'interpolator_model': {'default': 'film',
                                                 'description': 'The model to use for frame interpolation. If None, '
                                                                'no interpolation is applied.',
                                                 'enum': ['none', 'film', 'rife'],
                                                 'type': 'string'},
                          'num_inference_steps': {'default': 40,
                                                  'description': 'Number of inference steps for sampling. Higher '
                                                                 'values give better quality but take longer.',
                                                  'maximum': 50,
                                                  'minimum': 2,
                                                  'type': 'integer'},
                          'num_interpolated_frames': {'default': 0,
                                                      'description': 'Number of frames to interpolate between each '
                                                                     'pair of generated frames. Must be between 0 '
                                                                     'and 4.',
                                                      'maximum': 4,
                                                      'minimum': 0,
                                                      'type': 'integer'},
                          'shift': {'default': 5,
                                    'description': 'Shift value for the video. Must be between 1.0 and 10.0.',
                                    'maximum': 10,
                                    'minimum': 1,
                                    'type': 'number'},
                          'video_quality': {'default': 'high',
                                            'description': 'The quality of the output video. Higher quality means '
                                                           'better visual quality but larger file size.',
                                            'enum': ['low', 'medium', 'high', 'maximum'],
                                            'type': 'string'},
                          'video_write_mode': {'default': 'balanced',
                                               'description': 'The write mode of the output video. Faster write mode '
                                                              'means faster results but larger file size, balanced '
                                                              'write mode is a good compromise between speed and '
                                                              'qual',
                                               'enum': ['fast', 'balanced', 'small'],
                                               'type': 'string'}},
                'text': {'adjust_fps_for_interpolation': {'default': True,
                                                          'description': 'If true, the number of frames per second '
                                                                         'will be multiplied by the number of '
                                                                         'interpolated frames plus one. For example, '
                                                                         'if the generated frames per second is 16',
                                                          'type': 'boolean'},
                         'enable_prompt_expansion': {'default': False,
                                                     'description': 'Whether to enable prompt expansion. This will '
                                                                    'use a large language model to expand the prompt '
                                                                    'with additional details while maintaining the '
                                                                    'original meaning.',
                                                     'type': 'boolean'},
                         'frames_per_second': {'default': 24,
                                               'description': 'Frames per second of the generated video. Must be '
                                                              'between 4 to 60. When using interpolation and '
                                                              '`adjust_fps_for_interpolation` is set to true '
                                                              '(default true,) th',
                                               'maximum': 60,
                                               'minimum': 4,
                                               'type': 'integer'},
                         'guidance_scale': {'default': 3.5,
                                            'description': 'Classifier-free guidance scale. Higher values give '
                                                           'better adherence to the prompt but may decrease quality.',
                                            'maximum': 10,
                                            'minimum': 1,
                                            'type': 'number'},
                         'interpolator_model': {'default': 'film',
                                                'description': 'The model to use for frame interpolation. If None, '
                                                               'no interpolation is applied.',
                                                'enum': ['none', 'film', 'rife'],
                                                'type': 'string'},
                         'num_inference_steps': {'default': 40,
                                                 'description': 'Number of inference steps for sampling. Higher '
                                                                'values give better quality but take longer.',
                                                 'maximum': 50,
                                                 'minimum': 2,
                                                 'type': 'integer'},
                         'num_interpolated_frames': {'default': 0,
                                                     'description': 'Number of frames to interpolate between each '
                                                                    'pair of generated frames. Must be between 0 and '
                                                                    '4.',
                                                     'maximum': 4,
                                                     'minimum': 0,
                                                     'type': 'integer'},
                         'shift': {'default': 5,
                                   'description': 'Shift value for the video. Must be between 1.0 and 10.0.',
                                   'maximum': 10,
                                   'minimum': 1,
                                   'type': 'number'},
                         'video_quality': {'default': 'high',
                                           'description': 'The quality of the output video. Higher quality means '
                                                          'better visual quality but larger file size.',
                                           'enum': ['low', 'medium', 'high', 'maximum'],
                                           'type': 'string'},
                         'video_write_mode': {'default': 'balanced',
                                              'description': 'The write mode of the output video. Faster write mode '
                                                             'means faster results but larger file size, balanced '
                                                             'write mode is a good compromise between speed and qual',
                                              'enum': ['fast', 'balanced', 'small'],
                                              'type': 'string'}}},
 'wan-2.2-turbo': {'image': {'acceleration': {'default': 'regular',
                                              'description': 'Acceleration level to use. The more acceleration, the '
                                                             'faster the generation, but with lower quality. The '
                                                             "recommended value is 'regular'.",
                                              'enum': ['none', 'regular'],
                                              'type': 'string'},
                             'enable_prompt_expansion': {'default': False,
                                                         'description': 'Whether to enable prompt expansion. This '
                                                                        'will use a large language model to expand '
                                                                        'the prompt with additional details while '
                                                                        'maintaining the original meaning.',
                                                         'type': 'boolean'},
                             'video_quality': {'default': 'high',
                                               'description': 'The quality of the output video. Higher quality means '
                                                              'better visual quality but larger file size.',
                                               'enum': ['low', 'medium', 'high', 'maximum'],
                                               'type': 'string'},
                             'video_write_mode': {'default': 'balanced',
                                                  'description': 'The write mode of the output video. Faster write '
                                                                 'mode means faster results but larger file size, '
                                                                 'balanced write mode is a good compromise between '
                                                                 'speed and qual',
                                                  'enum': ['fast', 'balanced', 'small'],
                                                  'type': 'string'}},
                   'text': {'acceleration': {'default': 'regular',
                                             'description': 'Acceleration level to use. The more acceleration, the '
                                                            'faster the generation, but with lower quality. The '
                                                            "recommended value is 'regular'.",
                                             'enum': ['none', 'regular'],
                                             'type': 'string'},
                            'enable_prompt_expansion': {'default': False,
                                                        'description': 'Whether to enable prompt expansion. This '
                                                                       'will use a large language model to expand '
                                                                       'the prompt with additional details while '
                                                                       'maintaining the original meaning.',
                                                        'type': 'boolean'},
                            'video_quality': {'default': 'high',
                                              'description': 'The quality of the output video. Higher quality means '
                                                             'better visual quality but larger file size.',
                                              'enum': ['low', 'medium', 'high', 'maximum'],
                                              'type': 'string'},
                            'video_write_mode': {'default': 'balanced',
                                                 'description': 'The write mode of the output video. Faster write '
                                                                'mode means faster results but larger file size, '
                                                                'balanced write mode is a good compromise between '
                                                                'speed and qual',
                                                 'enum': ['fast', 'balanced', 'small'],
                                                 'type': 'string'}}},
 'wan-2.5': {'image': {'enable_prompt_expansion': {'default': True,
                                                   'description': 'Whether to enable prompt rewriting using LLM.',
                                                   'type': 'boolean'}},
             'text': {'enable_prompt_expansion': {'default': True,
                                                  'description': 'Whether to enable prompt rewriting using LLM. '
                                                                 'Improves results for short prompts but increases '
                                                                 'processing time.',
                                                  'type': 'boolean'}}},
 'wan-2.6': {'image': {'enable_prompt_expansion': {'default': True,
                                                   'description': 'Whether to enable prompt rewriting using LLM.',
                                                   'type': 'boolean'},
                       'multi_shots': {'default': False,
                                       'description': 'When true, enables intelligent multi-shot segmentation. Only '
                                                      'active when enable_prompt_expansion is True. Set to false for '
                                                      'single-shot generation.',
                                       'type': 'boolean'}},
             'reference': {'enable_prompt_expansion': {'default': True,
                                                       'description': 'Whether to enable prompt rewriting using LLM.',
                                                       'type': 'boolean'},
                           'multi_shots': {'default': True,
                                           'description': 'When true (default), enables intelligent multi-shot '
                                                          'segmentation for coherent narrative videos with multiple '
                                                          'shots. When false, generates single continuous shot',
                                           'type': 'boolean'}},
             'text': {'enable_prompt_expansion': {'default': True,
                                                  'description': 'Whether to enable prompt rewriting using LLM. '
                                                                 'Improves results for short prompts but increases '
                                                                 'processing time.',
                                                  'type': 'boolean'},
                      'multi_shots': {'default': True,
                                      'description': 'When true, enables intelligent multi-shot segmentation for '
                                                     'coherent narrative videos. Only active when '
                                                     'enable_prompt_expansion is True. Set to false for single-',
                                      'type': 'boolean'}}},
 'wan-2.7': {'image': {'enable_prompt_expansion': {'default': True,
                                                   'description': 'Enable intelligent prompt rewriting.',
                                                   'type': 'boolean'}},
             'text': {'enable_prompt_expansion': {'default': True,
                                                  'description': 'Enable intelligent prompt rewriting.',
                                                  'type': 'boolean'}}},
 'wan-3.0': {'image': {'enable_prompt_expansion': {'default': True,
                                                   'description': 'Enable intelligent prompt rewriting. Disabling it '
                                                                  'can save roughly 20-60 seconds of latency but is '
                                                                  'likely to degrade generation quality.',
                                                   'type': 'boolean'},
                       'enable_thinking': {'default': False,
                                           'description': 'Enable enhanced reasoning before generation.',
                                           'type': 'boolean'}},
             'reference': {'enable_prompt_expansion': {'default': True,
                                                       'description': 'Enable intelligent prompt rewriting. '
                                                                      'Disabling it can save roughly 20-60 seconds '
                                                                      'of latency but is likely to degrade '
                                                                      'generation quality.',
                                                       'type': 'boolean'},
                           'enable_thinking': {'default': False,
                                               'description': 'Enable enhanced reasoning before generation.',
                                               'type': 'boolean'}},
             'text': {'enable_prompt_expansion': {'default': True,
                                                  'description': 'Enable intelligent prompt rewriting. Disabling it '
                                                                 'can save roughly 20-60 seconds of latency but is '
                                                                 'likely to degrade generation quality.',
                                                  'type': 'boolean'},
                      'enable_thinking': {'default': False,
                                          'description': 'Enable enhanced reasoning before generation.',
                                          'type': 'boolean'}}},
 'wan-3.0-prime': {'image': {'enable_prompt_expansion': {'default': True,
                                                         'description': 'Enable intelligent prompt rewriting. '
                                                                        'Disabling it can save roughly 20-60 seconds '
                                                                        'of latency but is likely to degrade '
                                                                        'generation quality.',
                                                         'type': 'boolean'},
                             'enable_thinking': {'default': False,
                                                 'description': 'Enable enhanced reasoning before generation.',
                                                 'type': 'boolean'}},
                   'reference': {'enable_prompt_expansion': {'default': True,
                                                             'description': 'Enable intelligent prompt rewriting. '
                                                                            'Disabling it can save roughly 20-60 '
                                                                            'seconds of latency but is likely to '
                                                                            'degrade generation quality.',
                                                             'type': 'boolean'},
                                 'enable_thinking': {'default': False,
                                                     'description': 'Enable enhanced reasoning before generation.',
                                                     'type': 'boolean'}},
                   'text': {'enable_prompt_expansion': {'default': True,
                                                        'description': 'Enable intelligent prompt rewriting. '
                                                                       'Disabling it can save roughly 20-60 seconds '
                                                                       'of latency but is likely to degrade '
                                                                       'generation quality.',
                                                        'type': 'boolean'},
                            'enable_thinking': {'default': False,
                                                'description': 'Enable enhanced reasoning before generation.',
                                                'type': 'boolean'}}}}


def _merge(family_id: str) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for modality, fields in (_CONTROLS.get(family_id) or {}).items():
        for key, schema in fields.items():
            entry = merged.setdefault(key, {k: v for k, v in schema.items() if k not in ("minimum", "maximum", "enum")})
            entry.setdefault("x-modalities", []).append(modality)
            for bound in ("minimum", "maximum", "enum"):  # widest envelope across modalities; validate() is exact
                if bound in schema:
                    cur = entry.get(bound)
                    if bound == "enum":
                        entry[bound] = list(dict.fromkeys((cur or []) + schema[bound]))
                    else:
                        entry[bound] = schema[bound] if cur is None else (min if bound == "minimum" else max)(cur, schema[bound])
    return merged


def properties(family_id: str, modality: str | None = None) -> dict[str, dict[str, Any]]:
    """JSON-schema properties for ``model_options``. With ``modality``, that operation's exact schemas; without,
    every modality merged (``x-modalities`` lists where each field applies; description notes it)."""
    if modality is not None:
        return {k: dict(v) for k, v in ((_CONTROLS.get(family_id) or {}).get(modality) or {}).items()}
    out = _merge(family_id)
    for schema in out.values():
        mods = schema["x-modalities"]
        if len(mods) < len(_CONTROLS[family_id]):
            schema["description"] = (schema.get("description", "") + f" ({'/'.join(mods)} only)").strip()
    return out


def _check(key: str, schema: dict[str, Any], value: Any) -> Any:
    kind = schema["type"]
    if kind == "boolean":
        if not isinstance(value, bool):
            raise ValueError(f"model_options.{key} must be a boolean.")
    elif kind in ("integer", "number"):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"model_options.{key} must be a {kind}.")
        if kind == "integer":
            if value != int(value):
                raise ValueError(f"model_options.{key} must be an integer.")
            value = int(value)
        lo, hi = schema.get("minimum"), schema.get("maximum")
        if (lo is not None and value < lo) or (hi is not None and value > hi):
            raise ValueError(f"model_options.{key} must be between {lo if lo is not None else '-inf'} and "
                             f"{hi if hi is not None else 'inf'}.")
    elif kind == "string":
        if not isinstance(value, str):
            raise ValueError(f"model_options.{key} must be a string.")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"model_options.{key} must be one of: {', '.join(map(str, schema['enum']))}.")
    return value


def validate(family_id: str, options: Any, modality: str) -> dict[str, Any]:
    """Validate ``options`` for one generation; returns fal-native fields to merge into the payload.

    Raises ``ValueError`` for unknown keys, keys valid only on another modality, wrong types or out-of-range values.
    Callers should pass only the keys this module owns (see ``owns``)."""
    if options is None:
        return {}
    if not isinstance(options, dict):
        raise ValueError("model_options must be an object.")
    allowed = (_CONTROLS.get(family_id) or {}).get(modality) or {}
    everywhere = _merge(family_id)
    out: dict[str, Any] = {}
    for key, value in options.items():
        if key not in allowed:
            if key in everywhere:
                raise ValueError(f"model_options.{key} is not available for {modality} on {family_id} "
                                 f"(only {'/'.join(everywhere[key]['x-modalities'])}).")
            raise ValueError(f"Unsupported model_options.{key} for {family_id} {modality}. "
                             f"Available: {', '.join(sorted(allowed)) or 'none'}.")
        if value is None:
            continue
        out[key] = _check(key, allowed[key], value)
    return out


def owns(family_id: str) -> frozenset[str]:
    """Every ``model_options`` key this module handles for the family (any modality)."""
    return frozenset(k for fields in (_CONTROLS.get(family_id) or {}).values() for k in fields)
