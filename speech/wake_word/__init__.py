"""Wake-word ("Hey Hermes") detection.

- ``listener``: config, the capture loop and the process-wide listener.
- ``engines``: the openWakeWord and sherpa-onnx engines.
- ``phrases``: which phrase wakes which agent (one reader for every agent's wake config).
"""
