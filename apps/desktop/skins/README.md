# Bundled Skins

This directory contains skin YAML files that ship with the Desktop app.

## Available Skins

### compact-sidebar

A compact sidebar layout that reduces visual weight:
- Hides the green status dot before machine names
- Puts agent name + chat count on one line (instead of stacked)
- Shrinks agent avatars from default 1.25-2rem to 1rem
- Tightens spacing throughout the sidebar
- Matches section header styling to machine name styling

## Installation

Copy the desired skin to your Hermes skins directory:

```bash
cp apps/desktop/skins/compact-sidebar.yaml ~/.hermes/skins/
```

Then set it as your active skin in `~/.hermes/config.yaml`:

```yaml
display:
  skin: compact-sidebar
```

Restart the Desktop app for changes to take effect.

## Creating Custom Skins

Skins are YAML files with the following structure:

```yaml
name: my-skin
description: "Description of what this skin does"
customCSS: |
  /* Your CSS rules here */
  :root .some-element {
    property: value !important;
  }
```

The `customCSS` field is injected as a `<style>` tag in the Desktop renderer.
Use `!important` to override built-in styles.

## Available CSS Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `--portal-sidebar-agent-avatar` | 1.25-2rem | Agent avatar size |
| `--portal-sidebar-machine-head` | 1.75-2.5rem | Machine header height |
| `--portal-sidebar-agent-pad-block` | 0.25-0.75rem | Agent row vertical padding |
| `--portal-sidebar-agent-gap` | 0.5-0.75rem | Gap between agent elements |

## Key CSS Selectors

| Element | Selector |
|---------|----------|
| Machine row | `.portal-machine-row` |
| Machine status dot | `.portal-machine-row:before` |
| Section header | `.portal-section-header` |
| Section title | `.portal-section-title` |
| Agent heading | `[data-slot=agent-heading]` |
| Agent text block | `.portal-agent-text` |
| Agent name | `.portal-agent-name` |
| Agent subtitle | `.portal-agent-subtitle` |
| Agent avatar | `.portal-agent-orb` |
