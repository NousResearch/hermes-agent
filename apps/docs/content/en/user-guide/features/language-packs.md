---
sidebar_position: 11
title: "Language Packs"
description: "Add or override UI languages for the CLI, gateway, TUI and Desktop with a plugin or a personal overlay"
---

# Language Packs

Native bundles include a read-only snapshot of the official translations, pinned to the same
revision as the plugin catalog. You can use those languages offline, even on first launch.
Because that pack is already included, the Desktop plugin Market leaves it out of browse and
search; choose languages in the language picker instead. If you install the pack as a plugin, it
appears under Installed with its controls and updates.
Source checkouts include English and fetch other languages on demand.

Choose a language with `/language` in the CLI or TUI, in the Desktop
language picker, or with `hermes config set display.language <id>`. A language pack supplies
translations for CLI approval prompts, gateway replies, tips, the TUI and Desktop. The dashboard
has its own picker and uses the official pack's dashboard translations.

What a pack translates is the **static UI text**. Agent responses, tool output, logs and slash-command
*names* stay as they are; to make the agent itself answer in another language, say so in your prompt.

## Contributing translations

Add new UI copy in English in Hermes. For a correction to an official translation,
open a PR in [Hermes Language Packs](https://github.com/NousResearch/hermes-language-packs#contributing-translations),
not in this repository. Keep placeholders intact and follow the instructions there
to protect the correction from automated translation. For community languages,
use the provider repository listed in the plugin catalog.

## Where languages come from

When Hermes looks up a string it walks these layers, top first, and takes the first hit:

1. **Your overlay** — `<HERMES_HOME>/locales/<lang>.yaml` overrides individual keys for this profile.
2. **Enabled language packs** — packs loaded by this profile supply the remaining translations.
   When two packs cover the same key, the last one loaded wins.
3. **Downloaded community data** — the selected language's cached translations for this profile.
4. **Native snapshot** — the official translations included at build time, where available.
5. **English fallback** — the English layers, including the bundled catalog, then the raw key.

Every layer may be **partial**. Missing translations fall back to English.

## Using a pack

```bash
hermes config set display.language de  # official pack
hermes config set display.language pl  # community translation data
hermes config set display.language en  # no download
```

The first choice can take a minute. Hermes checks the catalog pin before installing the official
pack. Selecting a community language downloads only its translation files, not the plugin's code.
A failed download leaves the existing setting in place. Installed translations work offline.
`HERMES_LANGUAGE` still takes precedence over `display.language`.

### Upgrading with a saved language

If you previously selected a language that moved out of core, you don't have to select it again.
Native bundles read the saved language from the snapshot without installing a plugin. An enabled
pack can supply newer translations independently of the bundle.

Without a snapshot, CLI, TUI and gateway startup can install the official pack for that profile.
Desktop also asks the connected backend to restore its saved preference. If the download fails, Hermes keeps your choice,
shows English and backs off before retrying. To retry now, explicitly select the language again.

Hermes won't automatically download community translations, override a disabled pack, reinstall a
pack removed after automatic installation, or bypass `security.allow_lazy_installs: false`.
On reload the dashboard reads locally available translations without downloading anything.
If only the browser remembers your language and the backend has neither a snapshot nor an
installed pack, select the language again to authorize the first download.

## Writing a pack

A pack needs **no Python code**. Minimal layout:

```
hermes-lang-pl/
  plugin.yaml
  locales/
    pl.yaml            # core: Python-side strings (approval.*, gateway.*, cli.*, display.*, slash.*, tips.*, ...)
    pl.tui.yaml        # optional: hermes --tui strings
    pl.desktop.yaml    # optional: Hermes Desktop strings
```

`plugin.yaml`:

```yaml
name: hermes-lang-pl
version: 1.0.0
description: Polish language pack for Hermes
provides_locales:
  - id: pl            # lowercase BCP-47-style tag: pl, pt-br, zh-hant
    endonym: Polski   # shown in language switchers
    rtl: false        # true for right-to-left scripts (flips the Desktop layout)
```

`provides_locales` entries can also be plain ids (`- pl`); the endonym then defaults to the id.
When the manifest declares `provides_locales`, the plugin loader registers every
`locales/<lang>[.tui|.desktop].yaml` automatically.

### Files and keys

- **`pl.yaml` (core)** mirrors the structure of the bundled `locales/en.yaml`. Nested YAML flattens to
  dotted keys (`approval.denied`, `gateway.goal_cleared`). Copy `en.yaml`, translate the values, delete
  what you do not want to override.
- **`pl.tui.yaml` / `pl.desktop.yaml`** mirror the English catalogs of the TUI and Desktop apps. The key
  sets are exported to `locales/_keys.tui.json` and `locales/_keys.desktop.json` in the Hermes repo,
  which is what the validator checks against.
- The redesigned Desktop interface keeps some of its wording outside the catalog, one area at a time.
  `pl.desktop.yaml` translates it under `redesign.<area>.*` (for example
  `redesign.settingsHome.sections.account.title` or `redesign.connections.page.title`). These keys
  are in `_keys.desktop.json` too. A list entry takes its position as the last key segment
  (`redesign.pinnedEmpty.0`). To override a catalog key only in the redesigned shell, prefix its
  base key with `redesign.catalog.` (for example `redesign.catalog.common.save`).
- YAML values must be **text**. A number, list, `true`/`false` or empty value is rejected.
- Never use YAML reserved words (`on`, `off`, `yes`, `no`) as keys.

### Placeholders

- Core (Python) strings use **named** placeholders exactly as English does: `"⏳ Draining {count} active agent(s)..."`.
  Keep every `{name}` from the English value; a missing or misspelled placeholder makes Hermes fall
  back to the untranslated string for that key.
- TUI and Desktop entries whose English value is a *function* (it takes arguments) are written in YAML
  as strings with **positional** placeholders: `"{0} of {1} sessions"`. Any other TUI or Desktop entry
  shows `{…}` as typed, so it keeps only the placeholders its English text has. Which entries are which
  is exported to `locales/_placeholders.tui.json` and `locales/_placeholders.desktop.json`.
- A Desktop function whose wording depends on its arguments (plural forms, an optional part) can
  instead be written as **cases**, one line per wording, `<key>#<case>`:

  ```yaml
  cron.count#0:one: "{0} задание"
  cron.count#0:few: "{0} задания"
  cron.count#*: "{0} заданий"
  assistant.thread.errorSwitchToModel#1:none: "Zu {0} wechseln"
  assistant.thread.errorSwitchToModel#*: "Zu {0} wechseln ({1})"
  ```

  A case is `*` (the default) or conditions on the call arguments joined by `&`: `0=1` (argument 0
  is the number 1), `0:few` (a [CLDR plural category](https://cldr.unicode.org/index/cldr-spec/plural-rules)
  of the pack's language: `zero`, `one`, `two`, `few`, `many`, `other`) or `1:none` (argument 1 is
  empty, missing or false). A call takes the case with the most conditions that all hold, exact
  numbers before categories. If nothing matches, Desktop uses the plain template for that key,
  then the underlying translation or English. Desktop versions without case
  support ignore these lines and keep showing English for that entry, so write cases with a `*`
  line rather than a plain `<key>` string that would read wrong for some counts.
- When downloading community translations, Hermes drops unknown keys and incompatible placeholders
  before caching. If a surface has no keys in common with English, Hermes keeps the previous cache.

### Validate

```bash
hermes plugins validate ./hermes-lang-pl
```

The validator checks that every declared id has `locales/<id>.yaml`, that each file parses and is
text-only (a non-text value is an **error**), and **warns** — listing them — about keys that do not
exist in the English catalog for that surface (they are harmless but do nothing). The `.tui.yaml` /
`.desktop.yaml` checks run when the corresponding `_keys.*.json` export is present.

### Register from Python (optional)

A plugin that already has Python code can register catalogs itself:

```python
from pathlib import Path

def register(ctx):
    here = Path(__file__).parent
    ctx.register_locale("pl", here / "locales" / "pl.yaml", endonym="Polski")
    ctx.register_locale("pl", {"approval": {"denied": "      ✗ Odrzucono"}})          # dict, nested or flat
    ctx.register_locale("pl", here / "locales" / "pl.tui.yaml", surface="tui")
    ctx.register_locale_dir(here / "locales")                                         # everything at once
```

`register_locale(lang, source, *, endonym=None, rtl=False, surface="core")` takes a YAML path or a
mapping; `surface` is `core`, `tui` or `desktop`. Registration is undone when the plugin unloads and
never changes `display.language`.

## Personal overrides without a plugin

Drop a partial file into your Hermes home:

```yaml
# ~/.hermes/locales/en.yaml — only the keys you want to change
approval:
  denied: "      ✗ Nope."
```

The overlay applies to that agent only (`~/.hermes/profiles/<name>/locales/` for a named agent).
Overlay files for a language Hermes does not bundle make that language selectable too. Edits are read
on the next start or the next `display.language` change.

## Troubleshooting

- **`Unknown language ... for display.language`** — the pack is not installed or not enabled
  (`hermes plugins list`), or the id in `provides_locales` does not match the file name
  (`pl` needs `locales/pl.yaml`).
- **A translated string still shows in English** — the key is not in the English catalog (run
  `hermes plugins validate`; unknown keys are listed), or the placeholder set differs from English.
- **Language listed but the TUI/Desktop is still English** — the pack has no `.tui.yaml` /
  `.desktop.yaml`, the backend is too old to serve it, or the download hasn't completed. Check the
  installed pack and update the connected backend before trying the picker again.
