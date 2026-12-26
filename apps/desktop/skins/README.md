# Bundled Skins

This directory contains skin YAML files that ship with the Desktop app.

## Available Skins

### compact-sidebar

A compact sidebar layout that reduces visual weight and adds a coherent focus highlight:
- Hides the green status dot before machine names
- Puts agent name + chat count on one line (instead of stacked)
- Shrinks agent avatars from default 1.25-2rem to 1rem
- Tightens spacing throughout the sidebar
- Matches section header styling to machine name styling
- Moves every expand/collapse caret before its label: machine caret before the host
  name, agent caret before the agent logo, Pinned section chevron before "Pinned"
- Hides `+` / `...` actions while a machine group is collapsed
- Three-level focus highlight in one shared deep-blue style (gradient + blue outline +
  card shadow): the focused chat row, its agent card, and its machine header. All three
  boxes share one height (`--portal-sidebar-machine-head`), and every chat row uses that
  height so selection never changes the list rhythm. Inactive agents keep a quiet gray
  rim; idle machines keep a faint blue tint over an opaque base so sticky headers never
  show scrolling content through them.

The machine-level highlight keys off `data-active-host` on `[data-slot=gateway-heading]`,
set natively when the focused chat belongs to that machine (`containsFocusedChat` prop).
It deliberately does NOT use `aria-current`, which tracks the window's own connection
rather than the focused chat, and does NOT use `:has()` on chat rows, which the windowed
session list unmounts on scroll.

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
| Machine group header | `[data-slot=gateway-heading]` |
| Focused chat's machine | `[data-slot=gateway-heading][data-active-host]` |
| Focused chat's agent | `[data-slot=agent-heading][data-active-agent]` |
| Focused chat row | `.portal-session-row[aria-current=page]` |
| Machine expand caret | `.portal-device-caret` |
| Agent expand caret | `.portal-agent-collapse` / `.portal-agent-collapse-hold` |
| Section chevron | `.portal-section-title .portal-section-chevron` |
