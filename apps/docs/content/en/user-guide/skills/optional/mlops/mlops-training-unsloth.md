---
title: "Unsloth — Unsloth: 2-5x faster LoRA/QLoRA fine-tuning, less VRAM"
sidebar_label: "Unsloth"
description: "Unsloth: 2-5x faster LoRA/QLoRA fine-tuning, less VRAM"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Unsloth

Unsloth: 2-5x faster LoRA/QLoRA fine-tuning, less VRAM.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/mlops/unsloth` |
| Path | `optional-skills/mlops/training/unsloth` |
| Version | `1.0.0` |
| Author | Orchestra Research |
| License | MIT |
| Dependencies | `unsloth`, `torch`, `transformers`, `trl`, `datasets`, `peft` |
| Platforms | linux, macos, windows |
| Tags | `Fine-Tuning`, `Unsloth`, `Fast Training`, `LoRA`, `QLoRA`, `Memory-Efficient`, `Optimization`, `Llama`, `Mistral`, `Gemma`, `Qwen` |
| Related skills | [`axolotl`](../../optional/mlops/mlops-training-axolotl.md), [`llama-cpp`](../../optional/mlops/mlops-inference-llama-cpp.md), [`serving-llms-vllm`](../../optional/mlops/mlops-inference-serving-llms-vllm.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Unsloth Skill

Assistance with unsloth development, generated from official documentation.

## When to Use This Skill

This skill should be triggered when:
- Working with unsloth
- Asking about unsloth features or APIs
- Implementing unsloth solutions
- Debugging unsloth code
- Learning unsloth best practices

## Quick Reference

### Common Patterns

*Quick reference patterns will be added as you use the skill.*

## Reference Files

This skill includes full documentation in `references/`:

- **llms.md** - Index of every doc page with its canonical URL.
- **llms-full-01-*.md** … **llms-full-14-*.md** - The full doc set, split into 14 per-page chunks.
- **llms-txt-01-*.md** … **llms-txt-13-*.md** - The Llms-Txt doc set, split into 13 per-page chunks.
- **index.md** - Maps every chunk to the pages it covers (chunk lists for both doc sets).

`llms.md` is a deliberate 78-page SUBSET of the live upstream catalogue, which nests several hundred bullets — it is a lookup index, not a mirror, and must not be expanded to match upstream's page count. Each bullet is `- [Title](https://github.com/NousResearch/hermes-agent/blob/main/optional-skills/mlops/training/unsloth/path): description`, where the path is site-root-relative. Descriptions are either byte-identical to upstream's own summary or curated; a curated description is prose taken verbatim from the live page - usually its first prose line after the H1 - so keep that convention when editing one.

Use `view` to read specific reference files when detailed information is needed.

## Working with This Skill

### For Beginners
Start with the getting_started or tutorials reference files for foundational concepts.

### For Specific Features
Use the appropriate category reference file (api, guides, etc.) for detailed information.

### For Code Examples
The `llms-full-*` and `llms-txt-*` chunks in `references/` hold the runnable examples extracted from the official docs.

## Resources

### references/
Organized documentation extracted from official sources. These files contain:
- Detailed explanations
- Code examples with language annotations
- Links to original documentation
- Table of contents for quick navigation

### scripts/
Add helper scripts here for common automation tasks.

### assets/
Add templates, boilerplate, or example projects here.

## Notes

- This skill was automatically generated from official documentation
- Reference files preserve the structure and examples from source docs
- Code examples include language detection for better syntax highlighting
- Quick reference patterns are extracted from common usage examples in the docs

## Updating

To refresh this skill with updated documentation:
1. Re-run the scraper with the same configuration
2. The skill will be rebuilt with the latest information

<!-- Trigger re-upload 1763621536 -->
