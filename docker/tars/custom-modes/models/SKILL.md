---
name: models
description: "Ver ou trocar o modelo ativo (models)."
version: 1.1.0
author: Thierry Braga
license: Private
metadata:
  hermes:
    tags: [models, inference, configuration, modelo]
    category: personal-modes
---

# Models Shortcut

Use this shortcut for model management. The canonical Hermes command is `/model`; `/status` reports the current model.

- The default runtime model is local (Ollama, `custom` provider at `http://ollama:11434/v1`) with no cloud fallback. Changing to a cloud model sends conversations off the machine and may cost money or hit rate limits: say so before switching.
- Ask whether the change is for this session only or should persist globally. Persistent changes go through the supported selector or `hermes config`, never by editing files by hand.
- Never claim a model changed until `/status` confirms it.
