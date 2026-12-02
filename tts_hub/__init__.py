"""tts_hub — shared Japanese text-to-speech hub for Hermes bot profiles.

Free (¥0/month) speech: Microsoft Edge TTS online voices as the main engine, a local
AivisSpeech Engine as the fallback and the only engine allowed for sensitive text.
Standalone (stdlib + optional ``edge_tts``): runs as ``python -m tts_hub`` from any
interpreter, wired into Hermes per profile through ``tts.providers.<name>: {type: command}``.

Module jobs:
- ``cli``       argparse entry points (speak/stop/pause/resume/status/voices/sample/mode/set/generate/aivis)
- ``config``    shared settings under ``TTS_HUB_HOME`` (env TTS_HUB_HOME > HERMES_HOME > ~/.hermes)/tts-hub
- ``shaping``   speakable sentences from markdown-ish replies (originals untouched)
- ``sensitivity`` conservative sensitive-text rules; a hit means local engine only
- ``modes``     OFF/MANUAL/AUTO/SUMMARY/REPORT/NOTIFICATION sentence selection
- ``engines``   Edge + AivisSpeech generation, fallback chain, silent-skip guarantee
- ``playback``  cross-process one-at-a-time playback (file lock), stop/pause/resume/urgent
- ``cache``     LRU + TTL audio cache (sensitive results never cached)
- ``errors``    rotated errors.log; message lengths only, never text bodies
"""
