---
sidebar_label: "Desktop Plugin SDK"
title: "Desktop Plugin SDK (@hermes/plugin-sdk)"
description: "Extend the native Hermes Desktop app — panes, pages, sidebar nav, status bar, palette commands, keybinds, themes, and a scoped backend namespace, with one import and no build step."
---

# Desktop Plugin SDK

The native [Hermes Desktop](../user-guide/desktop.md) app is contribution-driven: every
surface in the window — panes, routes, sidebar nav, status-bar items, palette
entries, keybinds, themes — registers into one central registry. Core registers
its surfaces exactly the way a plugin does, so the plugin story is the real one,
not a bolted-on afterthought.

A **desktop plugin** is a single ESM file that default-exports a `HermesPlugin`.
It imports one module — `@hermes/plugin-sdk` — and gets everything: the app's
live state, the gateway JSON-RPC door, a scoped REST/socket backend namespace,
React Query, and the app's own UI kit so plugin UI looks native by default. No
repo clone, no `pnpm run build`, no patching app source. Drop the file in
`$HERMES_HOME/desktop-plugins/<id>/plugin.js` and the app loads it within seconds
and hot-reloads every save.

:::warning[This is not the web-dashboard plugin SDK]
"Plugin" means several unrelated things across Hermes. This page is the **native
desktop app** (`hermes desktop`) SDK — the `@hermes/plugin-sdk` module and
`$HERMES_HOME/desktop-plugins/`. The **web dashboard** (`hermes dashboard`) has
its own, unrelated plugin system on `window.__HERMES_PLUGIN_SDK__` with a
`manifest.json` — documented at
[Extending the Dashboard](../user-guide/features/extending-the-dashboard.md). Python
CLI/gateway plugins are documented in the [Python SDK guide](./plugins/sdk-guide.md).
The three do not share code, APIs, or delivery. Only the backend `plugin_api.py`
namespace (`/api/plugins/<id>`) is shared between the desktop and dashboard SDKs.
:::

## Mental model

The SDK follows the VS Code module model. A plugin author imports exactly one
module and never touches app internals (they are lint-fenced out of a bundled
plugin, and fail to resolve in a disk plugin). Capability comes in tiers:

- **`host.state.*`** — readonly views over the app's live state (nanostore
  atoms): active session, per-session turn-busy, cwd, gateway socket status,
  model, agent, viewport. `gateway` is the WebSocket, not turn-busy.
- **`host.*` actions** — curated safe verbs: toast, navigate, tail logs,
  restart the gateway, subscribe to the gateway event stream.
- **`ctx.preview`** — run JavaScript in the focused session's preview Browser
  page. Closed by default: the plugin declares `capabilities:
  ['preview.executeJavaScript']` and the user allows it per page origin
  ([Preview page scripts](#preview-page-scripts)).
- **`host.request`** — the gateway JSON-RPC door: sessions, config, skills,
  cron — everything the app itself calls.
- **`captureGatewayFileDownload()`** — capture a gateway file-save action
  immediately before starting a REST read, and retain it alongside the returned
  data. The action `(storedPath, suggestedName) => Promise<void>` keeps that
  read's connection/agent scope even if the user switches hosts before
  clicking. Invoke only on an explicit user download gesture, using the
  backend's persisted file path, never a guessed workspace path. Electron handles
  authenticated streaming, the native save dialog, and older-gateway fallback;
  plugins never receive credentials or open remote paths with `file://`. The
  host shows the same "Saved" / "Download failed" toasts as the Files panel and
  stays quiet on cancel; the promise settles when the save does and never
  rejects.
- **`ctx.rest` / `ctx.socket`** — your plugin's own backend namespace
  (`/api/plugins/<id>`) if you ship a `plugin_api.py`.
- **`ui.*`** — the design language: the app's real components, theme variables,
  icons, and formatters, so your UI matches the app pixel-for-pixel.

## Two delivery modes

| Mode | Where | Who | Build step |
|------|-------|-----|------------|
| **Disk** (recommended) | `$HERMES_HOME/desktop-plugins/<id>/plugin.js` | users, agents | none — plain ESM, loaded uncompiled |
| **Unified package** | `$HERMES_HOME/plugins/<id>/desktop/plugin.js` | plugins that also ship agent-side code | none — same disk pipeline |
| **Bundled** | `apps/desktop/src/plugins/<id>/plugin.tsx` | in-tree, shipped with the app | the app's own Vite build |

All three take the same `HermesPlugin` contract, appear in **Capabilities → Plugins**,
and enable/disable live. A unified package is just the disk door scanning inside
your agent plugin's folder — see
[One package, both SDKs](#one-package-both-sdks). Everything on this page is
written against the disk door (what you and the agent write);
[Bundled plugins](#bundled-plugins) notes the two
differences. Radio ships as a bundled SDK-only plugin, off by default. Enable it
in **Capabilities → Plugins** for free live streams, station search, and status-bar
playback controls with an audio-reactive waveform. It uses the existing plugin
toggle and contributes nothing while disabled. Reference demos live in the companion
[`hermes-example-plugins`](https://github.com/NousResearch/hermes-example-plugins)
repo.

## Two shells — classic and the redesign [#two-shells]

The app renders one of two shells. The **redesign** is the default; **Settings →
Appearance → Redesigned interface** switches a window back to **classic**, which
reads exactly as it did before the redesign. Each also has a **Simple** and an
**Advanced** interface mode. A plugin never branches on any of this: every
contribution area below renders in both shells, and core decides where. What
moves is the place it lands:

| Area | Classic | Redesign |
|---|---|---|
| `panes` | The pane tree: a pane stacks with its `placement` role's zone (left beside Sessions, right in the right column, bottom under the chat) or docks where `dock` says. | The same pane tree and placement rules. |
| `panes` with `collapsible: true` | Leave the grid below 640px and reveal as an edge overlay. | Leave the grid below 1024px and open as a sheet past the rail; a plugin pane's sheet keeps the `width` it declared (up to the room a sheet may take). |
| `routes` | A full page in the workspace pane. | A page painted over the kept chat (the chat stays mounted underneath). |
| Page sizing | The page gets a block box with a definite height. | The same. Size your root with `h-full`; a `flex-1 min-h-0` root collapses to its content in both shells. |
| `sidebar.nav` | A nav row in the sidebar. | A button on the 60px global rail: your `codicon`, your `label` as its tooltip, lit on your route and its sub-routes; right-click opens your Settings ▸ Plugins page. |
| `sidebarNav.prefs` | Hide/order the nav rows. | The same ids on the rail (`capabilities`, `artifacts`, `cron`, plugin pages). Chats and Agents lead and Settings stays at the foot; `new-session` and `messaging` have no rail button. |
| `sessionRow.leading` / `.trailing` | After the row's status dot / before its actions. | Inside the row's one button: before the title / before the age. [Keep them decorations](#session-rows--decorations--the-session-list-api). |
| `sidebar.profileGroup.header` | Top of an expanded profile group (Sessions grouped by profile). | Under each expanded agent's heading in the Agents section; `route.connectionId` is that agent's machine. |
| `sidebar.agent.decoration` | Not mounted. | Non-interactive tint on an expanded agent's heading, driven by its canonical Bot Chat unread state. |
| `titleBar.left` / `.center` / `.right`, `titleBar.tools.*` | The titlebar's clusters; unmounted while an overlay page (Settings, Agents, …) is open. | The band's clusters; kept mounted (hidden) while Agents, Routines or Settings is open, since those are everyday destinations. |
| `workspace.pageHeader` | The workspace page header. | The same. |
| `statusBar.left` / `.right` | The status bar (Advanced; Simple shows the bar only when it carries something that must stay reachable). | **Currently limited**: no status bar. Items are listed in the rail's **System** popover, under its collapsed System disclosure, in Advanced mode only. |
| `themes` | Listed and painted. | Listed; the redesign paints its own layout tokens over a theme, and **theme CSS written against classic markup is currently limited** there. |
| Composer areas, `modelMenu.row`, `palette`, `keybinds`, `chat.empty`, `chat.overlay`, `transcript.*`, `kanban.card.badges`, `appearance.extra`, Settings ▸ Plugins pages, `layouts`, `host.openWorkspace` | Their surface. | The same surface in the redesign's frame. |

Contracts that do not change with the shell:

- `host.state.viewport.narrow` is true below 640px in both.
- `ctx.runAction` runs the same handlers; an action with nothing to act on in this
  shell (the status-bar toggle in the redesign) answers `{ ok: false, reason: 'unavailable' }`.
- **Hermes Market → Plugins** (redesign; e.g., **Agents** for the Agents plugin) / **Capabilities → Plugins** (classic; **Bots** for the same plugin): one switch turns a package on or off whole — its
  desktop half and its agent half for the selected agent (and Kanban's agent
  tools with its panel). In the redesign an agent's own
  settings page can switch the agent half for that agent alone.
- Your plugin's own strings can carry a [redesign wording layer](#plugin-strings).

To make a plugin page read as the redesign, open **Design system** from ⌘K (the
`/design-system` route, redesign only): it lists every redesign token with its value
in the current theme and renders the shared primitives in their variants, both from
the app's own source. The page's path is a built-in route, so a `routes`
contribution cannot claim it.

## Quick start — your first plugin

Create `$HERMES_HOME/desktop-plugins/hello/plugin.js` (that's `~/.hermes/...`
by default). Desktop plugins are app-level — one root for every agent, local
or remote machine the window connects to. The folder name must equal the plugin `id`.

```javascript
// ~/.hermes/desktop-plugins/hello/plugin.js
import { host, haptic, useValue } from '@hermes/plugin-sdk'
import { jsx, jsxs } from 'react/jsx-runtime'

function HelloPane() {
  const gateway = useValue(host.state.gateway)

  return jsxs('div', {
    className: 'flex h-full flex-col gap-2 p-3 text-sm',
    children: [
      jsx('div', { className: 'font-medium', children: 'Hello, Hermes' }),
      jsx('div', {
        className: 'text-(--ui-text-tertiary)',
        children: `gateway: ${gateway}`
      })
    ]
  })
}

export default {
  id: 'hello', // must match the folder name
  name: 'Hello',
  register(ctx) {
    ctx.register({
      id: 'pane',
      area: 'panes',
      title: 'hello',
      data: { placement: 'right', width: '260px' },
      render: () => jsx(HelloPane, {})
    })
    ctx.register({
      id: 'chip',
      area: 'statusBar.right',
      order: 130,
      render: () =>
        jsx('button', {
          type: 'button',
          className: 'px-1.5 text-[0.6875rem] text-(--ui-text-tertiary)',
          onClick: () => {
            haptic('tap')
            host.notify({ kind: 'info', message: 'Hello from my plugin!' })
          },
          children: 'hello'
        })
    })
  }
}
```

Save it. The app watches `desktop-plugins/`, loads the file within a few seconds,
and hot-reloads every later save in place. If it doesn't appear, run ⌘K →
**Reload desktop plugins**. If loading fails, a toast names the error — fix and
save again.

:::note[No JSX, no build]
The disk file is loaded **uncompiled**, so JSX syntax will not parse. Write UI
with `jsx()` / `jsxs()` calls from `react/jsx-runtime` (or `React.createElement`).
Runtime plugins can import `@hermes/plugin-sdk`, `@hermes/plugin-sdk/status`,
`react`, `react/jsx-runtime`, and `react/jsx-dev-runtime`. Other imports are rejected.
For a single status chip, use `import { defineStatus } from '@hermes/plugin-sdk/status'`
and `export default defineStatus({ id: 'sync', label: 'Connected' })`.
:::

## The plugin contract

A plugin default-exports a `HermesPlugin`:

```ts
interface HermesPlugin {
  /** Stable slug — becomes the `plugin:<id>` source and the id namespace. */
  id: string
  /** Human name for Settings / about UI. Defaults to `id`. */
  name?: string
  /** Registers on load when the user hasn't chosen (default true). Set false
   *  for opt-in plugins: they inventory in Capabilities ▸ Plugins, off until the
   *  user flips the switch. */
  defaultEnabled?: boolean
  /** Sensitive doors this plugin uses, declared up front. Today:
   *  'preview.executeJavaScript' (ctx.preview). An undeclared door refuses. */
  capabilities?: readonly string[]
  /** Called once at load; wire contributions through `ctx`. */
  register: (ctx: PluginContext) => void
}
```

`register` receives a **scoped** `PluginContext`. It never touches the registry
directly — the context auto-tags provenance (`source: 'plugin:<id>'`) and
namespaces every contribution id (`<id>:<localId>`), so two plugins can never
collide.

```ts
interface PluginContext {
  /** Resolved source tag, e.g. `'plugin:hello'`. */
  readonly source: string
  /** Register one contribution (id namespaced, source stamped). Returns a disposer. */
  register: (c: PluginContribution) => () => void
  /** Register several at once; the returned disposer removes all of them. */
  registerMany: (cs: PluginContribution[]) => () => void
  /** Own entry (+ sub-pages) under Settings → Plugins. Removed on disable/unload. */
  registerSettingsPage: (page: PluginSettingsPage) => () => void
  /** REST to this plugin's own backend namespace (`/api/plugins/<id>`). */
  rest: <T>(path: string, opts?: PluginRestOptions) => Promise<T>
  /** Live WebSocket to this plugin's own namespace. Returns a disposer. */
  socket: (path: string, onMessage: (data: unknown) => void) => () => void
  /** Gateway event stream by type (`'*'` = all). Tracked: removed on unload/reload/disable. */
  onEvent: (type: string, listener: (event: GatewayEvent) => void) => () => void
  /** Answer your own Python half's `ctx.request_client(...)` (see "Answering your Python half"). */
  onRequest: (name: string, handler: (request: PluginRequest) => unknown) => () => void
  /** Any other cleanup to run on unload/reload/disable (store subscriptions, injected DOM). */
  onDispose: (fn: () => void) => void
  /** Scoped timers and DOM listeners — cleared with the plugin. Each returns a disposer. */
  setTimeout: (fn: () => void, ms: number) => () => void
  setInterval: (fn: () => void, ms: number) => () => void
  addEventListener: (target: EventTarget, type: string, listener: EventListener, options?: AddEventListenerOptions | boolean) => () => void
  /** The curated OS door: native notification, open-external, reveal-in-file-manager, clipboard. */
  os: PluginOs
  /** Lines in the core pet's speech bubble, attributed to this plugin (see "Pet bubble"). */
  pet: PluginPet
  /** Script in the preview Browser page — declared capability + per-origin user consent
   *  (see "Preview page scripts"). */
  preview: PluginPreview
  /** Plugin-scoped JSON persistence (keys live under `hermes.plugin.<id>.`). */
  storage: PluginStorage
}
```

A **contribution** is the one primitive every surface shares:

```ts
interface Contribution {
  id: string          // you write the local id; the host namespaces it
  area: string        // WHERE it goes (a contribution-area constant)
  title?: string
  order?: number      // sort within the area (lower = earlier)
  when?: () => boolean // dynamic visibility; re-evaluated by the area
  enabled?: boolean
  render?: () => ReactNode  // the component to mount
  data?: unknown      // area-specific payload (see the cookbook)
}
```

You provide `render`, `data`, or both, depending on the area.

## Contribution areas — the cookbook

Import the area constants from the SDK; each area has its own `data` payload.

| Surface | `area` | You provide |
|---------|--------|-------------|
| Layout pane | `PANES_AREA` (`'panes'`) | `title` + `render` + `data: { placement, dock?, width?, height? }` |
| Full page | `ROUTES_AREA` | `data: { path }` + `render` |
| Sidebar nav | `SIDEBAR_NAV_AREA` | `data: { path, label, codicon }` |
| Status bar | `STATUSBAR_AREAS.left` / `.right` | `render` (or `data` as `StatusbarItem`) |
| Title bar | `TITLEBAR_AREAS.left` / `.center` / `.right` | `data` as `TitlebarTool`, or a mount-scoped `<Contribute>` |
| Page header | `WORKSPACE_PAGE_HEADER_AREA` | `<WorkspacePageHeaderControl>` inside your page (inline in a split tile) |
| ⌘K palette | `PALETTE_AREA` | `data: PaletteContribution` |
| Keybind | `KEYBINDS_AREA` | `data: KeybindContribution` |
| Theme | `THEMES_AREA` | `data` as a `DesktopTheme` |
| Composer | `COMPOSER_AREAS.*` | render slots, or middleware / attachment providers |
| Model menu rows | `MODEL_MENU_ROW_AREA` | `data: ModelMenuRowContribution` — a leading icon / trailing badge per model |
| Kanban card badges | `KANBAN_CARD_AREAS.badges` | `data: KanbanCardBadgeContribution` — short text labels per card, painted by the board |
| Appearance settings | `APPEARANCE_AREAS.extra` | `render` — controls appended to Settings → Appearance |
| Tool media | `TOOL_MEDIA_RENDERER_AREA` (`'transcript.toolMedia'`) | `data: { tools, render }` — draw the `MEDIA:` files your package's own tools produced ([Tool media renderers](#tool-media-renderers)) |
| Plugin settings page | `SETTINGS_PLUGINS_AREA` (`'settings.plugins'`) | Use `ctx.registerSettingsPage({ id, title, render, icon?, order?, children?, hideAgentSettings? })` — your own entry (with sub-pages) under Settings → Plugins |

### Panes

A pane is a tile in the layout tree. `placement` is the semantic role — the pane
stacks (as tabs) with existing panes of that role; the user can drag it anywhere
afterward.

```javascript
ctx.register({
  id: 'pane',
  area: 'panes',
  title: 'my pane',
  data: { placement: 'right', width: '260px' },
  render: () => jsx(MyPane, {})
})
```

`placement` is `'main' | 'left' | 'right' | 'top' | 'bottom'`. To land on a
specific **edge** instead of stacking, add a `dock` gesture — the same thing as
dragging onto a pane's drop chip:

```javascript
// Below the conversation, 200px tall.
data: {
  placement: 'bottom',
  dock: { pane: 'workspace', pos: 'bottom' },
  height: '200px'
}
```

`dock.pane` is any pane id (`workspace` is the main thread; also `sessions`,
`terminal`, `files`, `review`, `logs`); `dock.pos` is
`'top' | 'bottom' | 'left' | 'right' | 'center'`. Declare a `width`/`height` so
the pane doesn't claim half the zone.

`data.tabLead` draws an icon in front of the tab's name (for example
`tabLead: () => jsx(Codicon, { name: 'note', size: '0.8125rem' })`). On hover the close
button takes the icon's place, as it does on Files and Terminal. A pane without
`tabLead` gets a generic plugin icon in the redesigned app.

Closing the only pane contributed by a plugin disables that plugin, which can
be re-enabled from **Capabilities → Plugins**. When a plugin contributes multiple
panes, closing one dismisses only that pane and leaves the plugin's other panes,
commands, and middleware active. **Reset layout** restores dismissed contributed
panes.

### Pages and sidebar nav

A route mounts a full page in the workspace pane, like any built-in view. Pair it
with a sidebar nav row (and/or a palette command) to make it reachable.

```javascript
import { ROUTES_AREA, SIDEBAR_NAV_AREA } from '@hermes/plugin-sdk'

ctx.registerMany([
  {
    id: 'page',
    area: ROUTES_AREA,
    data: { path: '/my-page' },
    render: () => jsx(MyPage, {})
  },
  {
    id: 'nav',
    area: SIDEBAR_NAV_AREA,
    data: { path: '/my-page', label: 'My Page', codicon: 'project' }
  }
])
```

`codicon` is a [VS Code codicon](https://microsoft.github.io/vscode-codicons/dist/codicon.html)
id. Navigate to a route from anywhere with `host.navigate('/my-page')`.

### Status bar and title bar

Status-bar items render into the left or right cluster of the bottom bar.
Simplest is a `render` function; for a plain button use `data` as a
`StatusbarItem` (`{ id, label?, icon?, detail?, variant?, menuItems?, … }`).

```javascript
import { STATUSBAR_AREAS, TITLEBAR_AREAS } from '@hermes/plugin-sdk'

ctx.register({
  id: 'count',
  area: STATUSBAR_AREAS.right,
  order: 120,
  render: () => jsx(MyStatus, {})
})
```

Title-bar tools live in `TITLEBAR_AREAS.left | .center | .right` as `TitlebarTool`
data (`{ id, label, icon, active?, onSelect? }`).

Title-bar slots are **permanent mount points**: a component you register there
stays mounted while the user moves between the chat and full pages (Capabilities,
Messaging, Artifacts, contributed routes), so a `useEffect` that injects global
side effects (a `<style>` tag, `html[data-*]` attributes, a `MutationObserver`)
runs its setup once per registration and its cleanup once at dispose — never
mid-navigation.

Controls that belong to ONE page (the Kanban board switcher) go in
`WORKSPACE_PAGE_HEADER_AREA` instead: it renders in the workspace panel's
tab-header row while that page is on screen and is empty otherwise. Wrap the
control in `<WorkspacePageHeaderControl>` (below) inside your page's own header
row. In the workspace pane it projects into the page header; when the page is
opened in a split route tile, which has no page header, it renders inline where
you placed it. A raw `<Contribute area={WORKSPACE_PAGE_HEADER_AREA}>` only
shows up in the workspace pane.

### Palette commands and keybinds

```javascript
import { PALETTE_AREA, KEYBINDS_AREA } from '@hermes/plugin-sdk'

ctx.registerMany([
  {
    id: 'open',
    area: PALETTE_AREA,
    data: {
      id: 'my-page.open',
      label: 'Open My Page',
      keywords: ['my', 'page'],
      run: () => host.navigate('/my-page')
    }
  },
  {
    id: 'refresh',
    area: KEYBINDS_AREA,
    data: {
      id: 'my-page.refresh',
      label: 'Refresh My Page',
      category: 'My Plugin',
      defaults: ['mod+shift+r'],
      run: () => void doRefresh()
    }
  }
])
```

Keybinds are user-rebindable in settings; `defaults` is just the initial binding.

To trigger one of the app's **own** actions (toggle the browser panel, open
Settings, focus the composer), never dispatch a synthetic `KeyboardEvent` for its
shortcut — the user may have rebound it. Call
[`ctx.runAction(id)`](#run-app-actions) instead.

### Themes

A theme contribution ships a full `DesktopTheme` as its `data` (name, label,
colors, …). It appears in the theme picker like a built-in.

```javascript
import { THEMES_AREA } from '@hermes/plugin-sdk'

ctx.register({ id: 'noir', area: THEMES_AREA, data: myDesktopTheme })
```

Registering a theme lists it; it does not select it. `useTheme()` reads the
painted appearance (`theme`, `themeName`, `availableThemes`, `resolvedMode`) and
changes it (`setTheme`, `setMode`, `previewTheme`) from a component:

```javascript
import { Button, useTheme } from '@hermes/plugin-sdk'

function ThemePicker() {
  const { availableThemes, setTheme, themeName } = useTheme()

  return availableThemes.map(t => (
    <Button key={t.name} disabled={t.name === themeName} onClick={() => setTheme(t.name)}>
      {t.label}
    </Button>
  ))
}
```

A switch driven by something other than a render — a gateway connecting, a
socket event, any `host.onEvent` callback — has no component to hang the hook
on. Use `requestTheme(name)` there. An unresolvable name is refused rather than
coerced to the default skin, so the return value doubles as the availability
check and a wrong name can never silently reset someone's appearance:

```javascript
import { host, requestTheme } from '@hermes/plugin-sdk'

host.onEvent('gateway.ready', () => {
  if (!requestTheme('noir')) {
    host.notifyError('Connected, but the noir theme is not installed.')
  }
})
```

Both doors persist per agent, so a plugin-driven switch sticks exactly like a
manual pick. To tint the *active* theme rather than replace it, use
`setAccentOverride(hex)` and clear it in `ctx.onDispose` — the official
[Accent Picker](https://github.com/NousResearch/hermes-official-plugins/tree/main/accent-picker)
plugin is the worked example (it is also a complete, installable disk plugin).

#### Styling the chat switch — `data-session-switching`

Opening a chat places its transcript in steps: the session loads, the rows
land, then the restored scroll position settles a few frames later. A theme
that wants that hidden (or faded) targets one documented attribute instead of
watching the route or the DOM: core sets `data-session-switching="true"` on the
chat surface root (`[data-chat-surface]`) from the frame the switch starts until
the new transcript's rows are on screen and its scroll position has settled,
then removes it.

```css
/* Hide the transcript while it is being placed, fade it in when it lands. */
:root[data-hermes-theme="noir"] [data-chat-surface] [data-slot="aui_thread-viewport"] {
  transition: opacity 0.12s ease-out;
}
:root[data-hermes-theme="noir"] [data-chat-surface][data-session-switching] [data-slot="aui_thread-viewport"] {
  opacity: 0;
  transition: none;
}
```

- **Per surface.** The primary chat and every tile has its own
  `[data-chat-surface]`; the attribute marks only the one switching. Narrow to
  the primary pane with `[data-composer-target="main"]`.
- **Always ends.** It is held by core's own load and scroll-restore phases:
  the load phase ends when the transcript arrives or the resume gives up, the
  restore phase on settle (a bounded number of frames) or the first user
  scroll/key/pointer input, and both on unmount — a theme that hides content
  under it cannot strand the chat hidden. A brand-new empty draft never sets it.
- **The contract is the attribute.** Target `[data-session-switching]` and the
  `data-chat-surface` / `data-slot` hooks; internal class names are not a
  contract and change without notice. Do not toggle the attribute yourself or
  reproduce it with a route listener or `MutationObserver` (catalog rule 8).

This replaces the t3-code-theme `installSwitchFade` pattern (a focus-store
listener plus a `requestAnimationFrame` loop that polled the transcript's rows
and scroll position, then toggled its own root attribute): the CSS above is the
whole migration.

### Chat overlays

Use `CHAT_OVERLAY_AREA` (`chat.overlay`) for a visual that follows a chat, rather
than a row inside the composer. Desktop supplies a clipped, click-through layer
for each visible chat with a docked composer. The layer unmounts when the tab
hides, the composer floats, or the session changes. A tile gets its own instance.

```javascript
import { CHAT_OVERLAY_AREA, useChatOverlay } from '@hermes/plugin-sdk'
import { jsx } from 'react/jsx-runtime'

function Marker() {
  const { composer, busy } = useChatOverlay(16)
  return jsx('span', {
    'aria-hidden': true,
    style: {
      position: 'absolute', top: composer.top - 12, left: composer.left + 20,
      width: 8, height: 8, borderRadius: '50%', background: 'currentColor',
      opacity: busy ? 1 : 0.4
    }
  })
}

export default {
  id: 'chat-marker',
  name: 'Chat marker',
  register(ctx) {
    ctx.register({ id: 'marker', area: CHAT_OVERLAY_AREA, render: Marker })
  }
}
```

Call `useChatOverlay(clearance)` inside the contribution. `clearance` requests
extra space after the last message in CSS pixels. It defaults to zero. The
largest active request wins, capped at 120. Pass zero when not drawing. Only
opt individual controls into hit testing with `pointerEvents: 'auto'`.

- `width`, `height` and `composer: { left, top, width }` use CSS pixels from
  the layer's top left. The composer edge follows the visible status drawer
  and strips as they open or close.
- `sessionId` is the runtime ID, or `null` for a fresh draft and while a chat
  is still resuming; it can change without a remount. `busy`, `focused`,
  `landing` and `scrolledUp` describe this chat, not the whole window.
- `onActivity(listener)` returns an unsubscribe function. The listener receives
  `{ type: 'pointer', x, y }`, `{ type: 'leave' }` or `{ type: 'input' }`,
  never a draft or a DOM event. `focusComposer()` returns focus to this input.
- `playTextEffect({ x, y, mode, radius, durationMs })` targets nearby prose or
  the landing title. Only `x` and `y` are required, in the same local CSS pixels
  as pointer activity. The radius defaults to 160 (maximum 480).
  - `mode: 'ripple'` (default) accents words for 900 ms (maximum 2000).
  - `mode: 'scatter'` sends up to 360 visible characters bouncing down to the
    composer edge, then rewinds them into place. It lasts 5500 ms by default
    (maximum 6000). Scrolling the pane or typing cancels the animation.

The host draws the effect. You get a cancel function, never text, ranges or a
count of matches. A new call replaces this contribution's effect. Reduced
motion gets a static accent. Without CSS Custom Highlights the call is a no-op.
Earlier hosts with `playTextEffect` ignore `mode` and play the word ripple.
Keep gameplay independent of whether the effect paints anything:

```js
const cancel = chat.playTextEffect({ mode: 'scatter', x, y, radius: 260 })
// On replay or early dismissal:
cancel()
```

### Composer extensions

`COMPOSER_AREAS` (`top`, `bottom`, `underside`, `leading`, `actions`,
`attachments`, `middleware`, `contextMenu`) let a plugin add controls around the message
composer, provide an attachment source, or transform a draft before it is sent
(`ComposerMiddleware` with a `handler(draft) => draft | null`). `top` is a
banner strip above the input and `bottom` a row below the input grid, both
inside the composer chrome; `underside` is the floating strip BELOW the whole
composer with no chrome of its own — the seat for a suggestion pill or a status
hint that should sit outside the input frame (the next-prompt plugin renders its
"next prompt" pill there). A control registered in `leading` or `actions` puts
the card in its two-row layout while it is mounted — the input keeps a row of its
own, `+` and the tool lane take the next one — so a plugin's icon never squeezes
the input or truncates the model name; the single-row pill comes back when the
last such control unregisters.

### Composer context menu — rows on a right-click in the input [#composer-context-menu]

`COMPOSER_AREAS.contextMenu` adds rows to the menu the app opens when the user
right-clicks **the composer** (the main input or the message-edit composer).
A contribution is data: an `items(context)` function the app calls once per
right-click. The app renders the rows with its own menu items, so they focus,
style and keyboard-navigate like the built-in ones; a plugin never touches the
menu's DOM.

```javascript
import { COMPOSER_AREAS, host } from '@hermes/plugin-sdk'

ctx.register({
  id: 'spelling',
  area: COMPOSER_AREAS.contextMenu,
  data: {
    // context = { word: string | null, selection: string } — nothing else.
    items: ({ word }) => {
      if (!word || isKnown(word)) return []

      return [
        ...suggest(word).slice(0, 5).map(suggestion => ({
          label: suggestion,
          // Runs after the menu closed, with the caret back in the composer.
          onSelect: action => action.replaceWord(suggestion)
        })),
        { label: ctx.i18n.t('addToDictionary'), onSelect: () => void host.spellcheck.addWord(word) }
      ]
    }
  }
})
```

```ts
interface ComposerContextMenuContext {
  word: string | null // the word under the caret (or at the selection's start)
  selection: string // the selected composer text, '' when the caret is collapsed
}

interface ComposerContextMenuItem {
  label: string // plain text: controls/bidi overrides stripped, clamped to 80 chars
  disabled?: boolean
  onSelect: (action: ComposerContextMenuAction) => void
}

interface ComposerContextMenuAction extends ComposerContextMenuContext {
  replaceWord(text: string): boolean // one line, <= 200 chars
}
```

**What the app owns.** It decides the click landed on a composer; any other
field (Settings inputs, API keys, dialogs, the transcript) never consults a
provider. A provider sees two strings — the word and the composer selection
(capped at 2,000 chars) — never the element, a `Range` or other text.
`replaceWord` is the only edit it offers: it replaces exactly the word the user
right-clicked through Chromium's own editing command, works once, and returns
`false` (changing nothing) when the composer no longer holds that word in that
place. For anything else, use [`host.composer`](#composer-draft-api--read-and-write-the-live-input).

**Arbitration.** Each plugin gets its own section, placed after the app's own
spell-check rows and before Cut / Copy / Paste. Plugins are ordered by plugin id
(code-point order, then contribution id); load order and `order` play no part.
A plugin shows at most **six rows** across all its contributions; extra rows are
dropped. A provider that throws, returns a non-array, or a row without a string
label or an `onSelect` function contributes nothing and leaves every other row
standing; a throwing `onSelect` is logged, not raised. Rows registered through
`ctx.register` disappear when the plugin unloads or is disabled — including
from a menu that is open at the time.

#### Spell-check dictionary — `host.spellcheck`

```ts
host.spellcheck.addWord(word: string): Promise<boolean>
host.spellcheck.removeWord(word: string): Promise<boolean>
```

Adds or removes one word in the app's Chromium spell-check dictionary, so the
red underline clears (or returns) everywhere in the app. The main process takes
only one bounded word: letters, combining marks, digits and inner `'` / `-`,
at least one letter, at most 64 characters. Anything else resolves `false`
without touching the dictionary; so does an older desktop shell. There is no
way to list or read the dictionary.

### Composer draft API — read and write the live input

For everything the composer areas can't do — put text INTO the input, replace
what's there, read the current draft, or send it — use `host.composer`. This
is the supported door; reaching for the ProseMirror DOM, `[data-composer-target]`
lookups, or synthetic `InputEvent`s is out of the plugin surface (catalog rule 8)
and breaks the moment the app's markup moves. Addressing: `null` = the composer
the user is typing in; a session id (stored or runtime) = that session's
composer, in the primary pane or a tile; `'new'` = the fresh draft that has no
session id yet.

```javascript
import { host } from '@hermes/plugin-sdk'

// Append to the active composer (modes: 'block' | 'inline' | 'prefix';
// 'prefix' seats a slash command at the start). Acknowledged like setDraft:
// true when a mounted surface applied the text, false when the text is blank
// or no live surface answers for the address.
const inserted = await host.composer.insertText(null, 'draft note', { mode: 'inline' })

// Replace a session's whole draft — '@'-ref and '/command' tokens hydrate
// into chips exactly like an official paste. False when no mounted surface
// answers (an unmounted session is never half-written).
const ok = await host.composer.setDraft('sess-1', 'plan:\n- @file:src/app.ts')

// Read the live draft: the mounted surface's in-DOM text (unsaved keystrokes
// included), falling back to the debounced persisted stash. Null when nothing
// holds it.
const text = await host.composer.getDraft('sess-1')

// Send as if the user typed + pressed Enter. Fail-closed like the app's own
// panels: no visible surface for the address → false, never a broadcast.
const sent = host.composer.submit('sess-1', 'ship it')

// Put the caret in a composer (same addressing). insertText/setDraft already
// focus a visible surface they paint; use this to return the caret after a
// plugin popover closes or from a "go to input" keybind.
host.composer.focus(null)
```

```ts
host.composer: {
  getDraft(sessionId: string | null): Promise<string | null>
  setDraft(sessionId: string | null, text: string): Promise<boolean>
  insertText(sessionId: string | null, text: string, opts?: { mode?: 'block' | 'inline' | 'prefix' }): Promise<boolean>
  submit(sessionId: string | null, text: string): boolean
  focus(sessionId: string | null): void
}
```

**Arbitration.** Every verb is fail-closed on its address: a request is
answered only by the mounted composer that owns that session (its tile, or the
primary pane when it shows that session); `null` is answered only by the surface
the app's focus bus currently routes to; `'new'` only by the primary pane while it
shows no session — it never falls through to the active composer. No exact
surface → `null`/`false`, never
a broadcast into whichever pane happens to be mounted. Writes go through the
app's own paint path, so `@`-ref / `/`-command tokens hydrate as chips and the
result is byte-for-byte what the user would get by pasting. These are discrete,
user-triggered actions with the same authority as typing — no plugin "owns" the
draft afterwards, so there is **nothing to tear down** on disable; a plugin that
wants a persistent presence around the input uses a `COMPOSER_AREAS` slot instead.

A multi-session plugin keeps its per-session state on its side (which session
its panel is editing) and passes that id here; the bus guarantees one
plugin write can never land in another session's composer.

**Migrating off DOM reach-in** (the held catalog plugins that motivated this API
and its siblings; the pet-wallet row uses the [pet bubble](#pet-bubble) door):

| Plugin | Was | Now |
|---|---|---|
| next-prompt (#120660) | `window.dispatchEvent(new CustomEvent('hermes:composer-insert', …))` + a `setTimeout` `hermes:composer-focus`; `[data-composer-target]`/`[data-pane-hidden]` scan for the visible target | `await host.composer.insertText(null, suggestion.text, { mode: 'block' })`, then `host.composer.focus(null)` if the pill lost the caret |
| prompt-snippets (#116030) | same `hermes:composer-insert` event; `[data-slot="composer-input"]`/ProseMirror `textContent` + synthetic `InputEvent` fallback; `surfaceEditorEl().focus()` | `host.composer.insertText(sid, text, { mode: 'block' })`; `setDraft(sid, (await getDraft(sid) ?? '') + '\n' + text)` replaces the fallback; `host.composer.focus(sid)` — `sid = host.state.focusedSessionId.get()` |
| prompt-enhancer (#116031) | walks the editor's child nodes to serialize, rebuilds chip DOM, `replaceChildren` + synthetic `InputEvent` | `const draft = await host.composer.getDraft(sid)` → transform → `await host.composer.setDraft(sid, enhanced)` (chips hydrate app-side); revert is another `setDraft` |
| memory-review (#115966) | `host.request('slash.exec', { session_id, command })` for `/memory …` — already SDK-only | optional: `host.composer.insertText(sid, '/memory pending', { mode: 'prefix' })` to seat the command for the user instead of executing it |
| intelligent-tool-break (#115964) | "Message" button only toasts "type /break" (no composer write) | `host.composer.setDraft(host.state.focusedSessionId.get(), '/break ')` then `host.composer.focus(null)` restores the intended behaviour |
| pet-wallet (#135178) | `document.querySelector('canvas[aria-label$=" pet"]')` to find the core pet, a `position:fixed; z-index:9999` overlay on `document.body` that follows it every frame, document-wide capture-phase pointer listeners | `ctx.pet.say(text, { id: 'balance', tone?, ttlMs? })` — the core bubble shows it over the pet, in-window and popped out, labelled with the plugin name; `ctx.pet.visible` tells you when there is no pet so you can fall back to your status-bar chip |
| browser-toggle | `document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'L', ctrlKey: true, shiftKey: true, … }))` to fake the built-in browser-panel shortcut; silently stops working when the user rebinds or unbinds it | `ctx.runAction('view.showBrowser')` — runs the same handler as the shortcut and the palette entry, whatever the binding ([run app actions](#run-app-actions)) |

`sessionId` in the table is the id the plugin's UI is bound to; for a composer
slot render it is `host.state.focusedSessionId.get()`.

**A surface of your own that takes typing.** A plugin pane with its own input (the group rooms
are one) holds the app's active-composer key while the user works in it. Requests aimed at "the
active composer" then reach that input instead of the chat beside it in a split: Escape-to-stop,
type-to-focus, the focus and dictation keys, `host.composer` verbs addressed to `null`, and
unfocused image pastes.

```tsx
import { DictationStrip, useActiveComposerClaim, useSurfaceDictation } from '@hermes/plugin-sdk'

// owner: the connection and profile your surface belongs to (recording, STT settings, transcription)
const dictation = useSurfaceDictation({ focusInput, onTranscript: text => append(text), owner })

const { holds } = useActiveComposerClaim(surfaceRef, {
  target: 'my-plugin:room-1',
  focus: typeChar => { input.focus(); if (typeChar) append(typeChar) },
  insert: (text, mode) => { append(text); return true },
  draft: { read: () => draft, write: text => { setDraft(text); return true } },
  dictate: dictation.dictate,
  escape: true, // your own Escape handler stops or dismisses
  available: feature => !locked // withdraw a feature for a moment
})

{dictation.status !== 'idle' && (
  <DictationStrip activity={dictation.activity} cancel={dictation.cancel}
    onStop={dictation.dictate} onStopAndSend={dictation.stopAndSend} />
)}
```

A click or focus inside `surfaceRef` claims the key, and one anywhere else hands it back. A dialog, menu, popover or the command palette opened over the surface does not count as leaving it. It also
lapses while the element is unmounted or in a hidden pane. Each handler you pass is a feature the
key covers. A feature you leave out, or that `available` withdraws, goes on to the chat that held
the key before the claim, so nothing aimed at the active composer lands nowhere. Voice
conversations, submits, ref chips, the model menu, screenshots, approval keys and the HUD always go
to that chat.
`holds()` tells whether the user's last click or focus was inside the surface. Work that settles later, such as a transcript, should move focus back only while it holds. `useSurfaceDictation` runs the composer's own recorder and transcription. Without `onTranscriptAndSend`, the strip's ↑ lands the words through `onTranscript`. Render `DictationStrip`
whenever its `status` is not `idle` so the open mic stays visible.
Call its `takeBackSend()` from your Escape handler: after ↑, words still being written down then go to
`onTranscript` instead of being sent. It returns false when there was nothing to take back.

For your own key handlers, `OVERLAY_SURFACE_SELECTOR` is the selector the app uses to stand down
while a dialog, menu, listbox or popper layer is open, `isEditableTarget` tells a text field from
other targets, and `isImeComposing` flags a key that belongs to an IME composition.

### Expanded agent decorations

Register `SIDEBAR_AGENT_DECORATION_AREA` with `data` shaped like
`AgentDecorationContribution`. Unlike a profile header this adds no content,
controls or disclosure affordance. The host paints a layer on the heading.

```js
import * as sdk from '@hermes/plugin-sdk'

export default {
  id: 'unread-border',
  name: 'Unread border',
  register(ctx) {
    // A named import would fail before register runs on older hosts.
    const area = sdk.SIDEBAR_AGENT_DECORATION_AREA
    if (!area) return
    ctx.register({
      id: 'border',
      area,
      data: {
        attach({ connectionId, profile, unread }, paint) {
          // Use [connectionId, profile] for per-agent preferences.
          const steady = { target: 'border', tint: '#308e60' }
          let timer
          paint(unread ? steady : null)
          return {
            onChange(next) {
              clearTimeout(timer)
              paint(next ? { ...steady, pulseMs: 1200 } : null)
              if (next) timer = setTimeout(() => paint(steady), 3600)
            },
            dispose() { clearTimeout(timer) }
          }
        }
      }
    })
  }
}
```

- `attach` receives a frozen **snapshot**, not a new reply. `profile` is the
  backend profile, not a display name. Only a live machine and a unique
  canonical roster binding matching the heading qualify while Bot Mode is loaded.
  `onChange(boolean)` reports committed changes to the heading's Bot Chat
  unread state, not message arrivals or clicks. A finish marker alone is
  insufficient: the host must know there is an unseen reply. Repeated marks
  do not restart a pulse. A restored state is not evidence of arrival time.
- `paint(null)` clears this registration's layer. `AgentDecoration` accepts
  `target` (`fill`, `border` or `avatar`), `tint` (`#RRGGBB`), optional
  `intensity` (0–1, default 1; fill uses at most 12% tint), and optional
  `pulseMs` (positive cycle period, clamped to 750–10000 ms). Omit the period
  for steady paint. Reduced motion and a paused renderer use steady paint.
- Paint is supplemental and hidden from assistive technology. It does not
  replace native status labels or add an announcement to the heading. Never
  rely on colour or motion alone to convey unread state. Prefer a border or
  ring when fill could reduce legibility. Check both themes, selected and
  hover states, and focus outlines. Aim for 4.5:1 contrast for normal text
  and 3:1 for controls and focus indicators against adjacent colours.
- Compression within the same root keeps the attachment. Root replacement,
  owner loss, disconnect, collapse, unmount or plugin removal retires it.
  Release timers and subscriptions in `dispose`. Late paint calls are ignored;
  a later attachment starts from a new snapshot. No message, session id,
  DOM node or acknowledgement callback is supplied.

### Session rows — decorations + the session list API

`SESSION_ROW_AREAS` (`leading`, `trailing`) let a plugin decorate sidebar
session rows. Register a `data` contribution whose `render({ sessionId })`
returns a small element (a badge, a swatch, a tag) or `null` for rows you don't
own — registering costs nothing on every other row:

```ts
import { SESSION_ROW_AREAS, type SessionRowSlotContribution } from '@hermes/plugin-sdk'

ctx.register({
  area: SESSION_ROW_AREAS.trailing,
  id: 'my-tag',
  data: {
    render: ({ sessionId }) => (owned.has(sessionId) ? <span className="my-tag">★</span> : null)
  } satisfies SessionRowSlotContribution
})
```

Both shells render the slots. Classic puts `leading` right after the row's status
dot and `trailing` before its hover actions. The redesigned sidebar's row is one
button: `leading` sits before the title (after the pinned row's dot), `trailing`
after the title and before the age, both inside that button and on its hover and
selected ramp. Keep a decoration a decoration there: a nested control is not a
separate tab stop, so anything clickable must `stopPropagation()` (or the click
opens the chat) and should have another way in. A slot that renders `null` takes
no room — rows a plugin declines keep their exact geometry.

Pair it with the session list API, which writes the same stores the app's own
controls write (so a plugin action and a hand click can never disagree):

```ts
host.sessions.pin(storedSessionId: string, pinned?: boolean, index?: number): void
host.sessions.reorder(storedSessionIds: string[]): void   // Recents; [] = clear manual order → default sort
host.sessions.reorderPinned(storedSessionIds: string[]): void  // Pinned section; omitted pins keep their slot
host.sessions.setColor(storedSessionId: string, color: string | null): void
```

Ids are STORED session ids: a live id is resolved to its durable lineage root,
so pins and colours survive compression's id rotation — and the row-decoration
slots hand your render that same durable id (`_lineage_root_id ?? id`), never
the live one. Resolution goes through the rows this window has loaded; an id
that matches no loaded row is written as given, so pass the slot's durable id
(not a live id you remembered) for a session that may have scrolled out of the
list. `reorder` accepts the same ids and maps each to its row's live id
internally — the Recents order store is keyed by the live id, like the drag
path. `pin(id, true, index)` slots the pin at that position in the
Pinned list (a drop target between two pins); without `index` it appends, like
the row's ⇧-click.

**Arbitration.** The verbs are discrete user-triggered edits of user data —
last write wins, exactly as if the user had clicked, and no plugin owns the
result afterwards. Slot contributions are ALL mounted (registration order, not
first-wins), each inside its own error boundary: a plugin that throws or
returns `null` for a row cannot suppress another plugin's decoration on it, and
two decorations on one row render side by side. Core keeps the row's layout,
gestures and title — slots augment, never replace.

**Teardown.** The verbs need none. Slot contributions are removed by the
`ctx.register` disposer (disable/reload drops them and the row re-renders
without the decoration).

Migration for the held catalog plugins:

- **drag-to-pin-session** — replace the `__reactFiber$*` walk for `onTogglePin`
  / `onReorderSessions` / `session._lineage_root_id` with the row's slot id
  (`render: ({ sessionId }) => …` under `SESSION_ROW_AREAS.leading` gives you
  the durable id per row), then `host.sessions.pin(sessionId, true, dropIndex)`
  for a drop into the Pinned section, `host.sessions.pin(sessionId, false)` for
  a drop back into Recents, `host.sessions.reorderPinned(ids)` for a drag
  within the Pinned section, and `host.sessions.reorder([])` for its
  "reset manual order" path.
- **better-session-appearance** — replace the `localStorage`
  `hermes.desktop.sessionColors` write and the fiber-harvested `onChange` with
  `host.sessions.setColor(sessionId, hex)` (`null` clears), and render its
  per-row glyph through `SESSION_ROW_AREAS.leading` instead of mutating the
  row's status dot (the durable id it needed from `_lineage_root_id` is the
  slot's `sessionId`).

`COMPOSER_AREAS.modelPill` overrides the model pill's **label** — a provider
(`{ label: (ctx: ComposerModelPillContext) => string | null }`) receives
`{ model, reasoningEffort, compact }` and returns the text to show, or `null` to
let the next provider (then the core label) win. The pill keeps its chrome, pin
dot, and menu; only the label changes — the sanctioned replacement for the
MutationObserver text-rewriting plugins do today.

#### Model pill label providers

```ts
import { COMPOSER_AREAS, type ComposerModelPillContext, type ComposerModelPillProvider } from '@hermes/plugin-sdk'

interface ComposerModelPillContext {
  model: string            // the model slug the pill would show
  reasoningEffort: string  // the session's live effort level, '' when the model has none
  compact: boolean         // floating-composer mode: chevron only, providers are NOT consulted
}
interface ComposerModelPillProvider {
  label: (ctx: ComposerModelPillContext) => string | null
}

ctx.register({
  area: COMPOSER_AREAS.modelPill,
  id: 'my-label',
  data: { label: ({ model, reasoningEffort }) => reasoningEffort ? `${model} · ${reasoningEffort}` : null } satisfies ComposerModelPillProvider
})
```

**Arbitration.** Providers are consulted in registry order and the *first
non-empty string wins*; later providers are not called. Anything else declines
and the next provider is asked: `null`, `''`, a whitespace-only string, and any
non-string value (an object, array or number is never rendered — the label is
placed straight into JSX). A provider that **throws** also declines — the error
is swallowed and the pill falls through to the next provider, then to the core
label, so a broken plugin can never blank the pill. `reasoningEffort` is always
a `string` (`''` when the model has no effort level, never `undefined`). In
compact (floating) mode the pill renders only the chevron and no provider is
called. `label()` is re-evaluated only when the registry, the model, the effort
level or the compact flag changes.

**Teardown.** The provider is an ordinary data contribution: `ctx.register`
returns its disposer and the loader drops it when the plugin is disabled or
reloaded, at which point the core label is restored. There is nothing to undo
in `ctx.onDispose`.

**Migrating compact-reasoning-label.** The plugin used to find the pill via
`[data-slot="composer-root"] button span.truncate`, regex-strip a trailing
effort word from `span.textContent`, and re-run that sweep from a body-wide
`MutationObserver` plus a 1 s `setInterval`. On current builds the core label no
longer contains the effort word (the level has its own `ReasoningPill`), so the
strip is a no-op; the sanctioned shape is to compute the label from the context
instead of editing rendered text:

```js
register(ctx) {
  ctx.register({
    area: COMPOSER_AREAS.modelPill,
    id: 'compact-reasoning-label',
    // Decline (null) whenever there is nothing to change so the core label wins.
    data: { label: ({ model }) => shorten(model) ?? null }
  })
  // No MutationObserver, no setInterval, no injected <style>: the contribution is
  // disposed with the plugin.
}
```

The reasoning-pill visibility CSS the plugin also injected has no hook; it is
only needed if the app ever hides that label at narrow widths.

#### Model menu row decorations

`MODEL_MENU_ROW_AREA` puts a per-model mark inside the native model menu — the
one the composer's pill opens, and every other surface that renders
`ModelCatalogMenu`. A contribution supplies `decorate(row)`; core paints what it
returns in two fixed slots of the row: a **leading icon** before the model name
and a **trailing badge** after core's own chips. The row's markup, name,
star, submenu and click stay core's.

```ts
import { MODEL_MENU_ROW_AREA, type ModelMenuRowContribution } from '@hermes/plugin-sdk'

interface ModelMenuRowContext {
  provider: string  // provider slug: 'anthropic', 'openrouter', …
  model: string     // the model id the row commits
  label: string     // the display name core paints on the row
}
interface ModelMenuRowDecoration {
  icon?: ReactNode  // element (<img>, <svg>, a component) or short text, drawn in a 1rem box
  badge?: string    // plain text chip
}

ctx.register({
  area: MODEL_MENU_ROW_AREA,
  id: 'provider-marks',
  data: {
    decorate: ({ provider }) => {
      const src = PROVIDER_ICONS[provider]   // data: URL of an SVG mark
      return src ? { icon: <img alt="" src={src} /> } : null
    }
  } satisfies ModelMenuRowContribution
})
```

**Arbitration.** Decorators run in registry order, **per slot**: the first one
that returns a usable `icon` fills the icon slot, the first usable `badge` the
badge slot, so an icon plugin and a pricing-badge plugin compose on the same
row. `null` (or nothing usable) declines. Only a React element or a non-empty
string is an icon and only a non-empty string is a badge; anything else is
ignored rather than rendered. A decorator that **throws** declines too, and an
icon component that throws while rendering blanks only its own slot (it sits
in its own error boundary) — a broken plugin can never take the menu down.
`decorate()` re-runs only when the registry or the row's provider/model/label
changes, so keep it a pure lookup.

**Teardown.** An ordinary data contribution: the `ctx.register` disposer (and
plugin disable/reload) removes it and the rows repaint bare.

**Migrating t3-code-theme.** Its provider marks were painted into the open menu
by a `MutationObserver` that located the rows in the menu's DOM and wrote mask
images onto them. The same marks come from `decorate({ provider })` returning
`{ icon: <img alt="" src={providerSvgDataUrl(provider)} /> }` — no DOM reads,
and the row keeps working when the menu's markup changes.

#### Kanban card badges [#kanban-card-badges]

`KANBAN_CARD_AREAS.badges` puts small text labels on Kanban card tiles: a
tenant, a CI state, an estimate. A contribution supplies `decorate(card)`; the
board paints what it returns as chips in a fixed row above the card's title.
The card's markup, layout, drag and drop, click and context menu stay the
board's, and the row takes no space on cards no plugin has a badge for.

```ts
import {
  KANBAN_CARD_AREAS,
  KANBAN_CARD_BADGE_HUES,
  type KanbanCardBadgeContribution
} from '@hermes/plugin-sdk'

interface KanbanCard {            // frozen; identity and routing fields only
  id: string                      // task id (t_…): key your own per-card data by it
  status: string                  // the column: 'triage', 'ready', 'running', …
  tenant: string | null
  assignee: string | null
}
interface KanbanCardBoard {       // frozen; shared by every card on the board
  tenants: readonly string[]      // every tenant on the board (its filter menu's list)
}
interface KanbanCardBadge {
  label: string                   // plain text
  tone?: KanbanCardBadgeTone      // 'neutral' (default) or one of KANBAN_CARD_BADGE_HUES
  tooltip?: string                // plain text hover line
}

ctx.register({
  area: KANBAN_CARD_AREAS.badges,
  id: 'tenant',
  data: {
    // `tenants` lets you give each tenant on the board its own hue instead of
    // hashing blind (two tenants can hash to the same one).
    decorate: ({ tenant }, { tenants }) =>
      tenant
        ? { label: tenant, tone: KANBAN_CARD_BADGE_HUES[distinctIndex(tenant, tenants) % 12], tooltip: `Tenant: ${tenant}` }
        : null
  } satisfies KanbanCardBadgeContribution
})
```

`decorate(card, board)` may return one badge, an array, or `null` for cards it
has nothing to say about. The card view carries no prose (title, body, summaries,
comments, run output); look up anything else you need by `id` in your own data
(`ctx.rest` to your backend, `ctx.storage`). Both views are frozen.

**What the board accepts** (`KANBAN_CARD_BADGE_LIMITS`):

- **Text only.** `label` and `tooltip` must be strings and render as text, never
  markup. Control characters, bidi overrides and zero-width characters are
  removed, whitespace is collapsed, and text past 24 characters (`label`) or
  160 characters (`tooltip`) is shortened with an ellipsis. An empty or
  non-string label is ignored. Any other field (`render`, `html`, a style) is
  ignored.
- **A fixed palette.** `tone` is `'neutral'` or one of the twelve
  `KANBAN_CARD_BADGE_HUES` (`'red'`, `'orange'`, … `'pink'`, the app's identity
  hues in hue order, the same set as `PROFILE_SWATCHES`). Anything else paints
  neutral. The board picks the actual colors for the theme.
- **Two badges per plugin per card**, counted across all of the plugin's
  contributions to this area. Extra badges are dropped.
- **Attribution.** Every badge's tooltip ends with the plugin's name, so a user
  can always tell which plugin painted it.

**Arbitration.** Every plugin's badges show side by side; no plugin can hide,
reorder or restyle another's. The row is ordered by plugin id, then
contribution id, then the order `decorate` returned them. A contribution's
`order` field is ignored here, so load order and bidding cannot move a badge.
A decorator that **throws** contributes nothing (logged once) and the rest of
the row still paints.

**Updates and teardown.** `decorate()` re-runs when the registry changes,
when the card's id, status, tenant or assignee changes, or when the board's
tenant list changes, so keep it a pure lookup. When your own data changes (a user pins a new color in your settings
page), call `ctx.register` again with the same `id`: the new registration
replaces the old one and the board repaints. Keep the latest disposer; the
first one would remove the replacement. On disable, reload or unload, the
host removes the contribution and the cards repaint without its badges;
nothing to undo in `ctx.onDispose`.

**Migrating a DOM-decorating plugin** (kanban-tenant-labels): delete the route
poll, the `MutationObserver`, the tile matching, the inserted `<span>` and the
reads of the Kanban plugin's query cache. The whole decoration becomes the
`ctx.register` call above. Its collision-free assignment runs on
`board.tenants` instead of the query-cache snapshot, and its color pins map to
`KANBAN_CARD_BADGE_HUES` (its twelve hues are the same `hsl(n×30 68% 58%)`
set, in the same order).

### Appearance settings

`APPEARANCE_AREAS.extra` renders contributions at the end of **Settings →
Appearance**, after the built-in sections. It is the seam for a plugin that
used to inject nodes into that page or drive its widgets through React
internals.

```ts
APPEARANCE_AREAS = { extra: 'appearance.extra' } as const

ctx.register({
  area: APPEARANCE_AREAS.extra,
  id: 'session-colour-rules',          // unique within your plugin
  render: () => <MyAppearanceCard />   // any React tree; SDK hooks allowed
})
```

*Arbitration:* every registration mounts, in registry order, each inside its
own error boundary — a contribution that throws collapses to an inline error
card naming its `id` (with Retry) and the rest of the page (and other plugins'
cards) keep rendering. The slot mounts on the top-level Appearance page only,
not on deep-link subpages (`settings/appearance/<section>`), and there is no
"first wins" — plugins cannot suppress each other here.

*Teardown:* the registration is owned by the plugin loader; disabling or
reloading the plugin disposes it and the card disappears on the next render.
Nothing persists app-side, so there is nothing to clean up in `ctx.onDispose`.

For colour picking use the app's own swatch grid — `ColorSwatches` (already an
SDK export) renders exactly what the agent rail and project dialog render,
with your own `onChange`; feed it `PROFILE_SWATCHES` and pair it with
`host.sessions.setColor(id, color)` for session colours.

Migrations for the plugins that motivated this slot:

* **better-session-appearance** — replace the fiber walk that harvests the
  Appearance submenu's `{ onChange, swatches }` and the `clearBtn.after(...)` /
  `host.appendChild(panel)` injection into the app dropdown with one
  `ctx.register({ area: APPEARANCE_AREAS.extra, id: 'rules', render })` whose
  card renders `<ColorSwatches swatches={PROFILE_SWATCHES} value onChange />`
  plus its bold/glyph/auto-rule controls; drop the `data-better-session-appearance`
  attribute writes and the dropdown `max-height` overrides.
* **hermes-appearance-hub** — mount its paper-texture / font / intro-copy
  controls as an `APPEARANCE_AREAS.extra` card instead of a status-bar menu
  that reaches into Settings; the settings *values* still go through
  `host.settings` (allowlisted keys) and `THEMES_AREA`.

### Plugin settings pages (Settings → Plugins) [#plugin-settings-pages]

**Settings → Plugins** is the one home for plugin preferences, laid out like
WoW's AddOns options: every plugin with settings gets its own entry in the
Settings rail, and selecting it folds out that plugin's sub-pages. Don't build a
preferences dialog, pane, or sidebar row for settings. Register a page:

```javascript
ctx.registerSettingsPage?.({
  id: 'settings',            // unique within your plugin
  title: 'Weather',          // rail label + breadcrumb
  icon: 'cloud',             // codicon name; a plug when omitted
  order: 0,                  // ascending; ties sort by title
  render: () => jsx(General, {}),        // the entry's landing page
  children: [                // optional sub-pages, listed in this order
    { id: 'units', title: 'Units', render: () => jsx(Units, {}) },
    { id: 'alerts', title: 'Alerts', render: () => jsx(Alerts, {}) }
  ]
})
```

- The page lives as long as the plugin. Disable or unload removes it, the same
  as every other `ctx` registration, and the returned disposer removes it early.
- Build the page from the settings primitives (`ToggleRow`, `ListRow`,
  `SegmentedControl`, `Select*`) and persist with `ctx.storage` so it looks like
  core Settings. Each page renders inside its own error boundary.
- `registerSettingsPage` is new; the `?.` keeps the plugin loading on older
  hosts. On those hosts, `ctx.register({ area: SETTINGS_PLUGINS_AREA, id, title,
  render, data: { icon, children, hideAgentSettings } })` is the same thing spelled out.
- Deep link: `host.navigate(pluginSettingsHref('<your-plugin-id>', 'units'))`
  (`/settings?tab=plugins&plugin=<id>&ppage=<sub-page>`). Sub-page ids are
  yours: none is reserved.
- **Agent plugins get a page automatically.** A `config_schema` in
  `plugin.yaml` renders as a form under Settings → Plugins, saved through
  `plugins.manage settings` for the agent the Settings scope selector targets
  (`/settings?tab=plugins&agent=<key>`). The gear on the plugin's
  Capabilities → Plugins row opens that page for the agent Capabilities has
  selected. In a unified package (agent half plus `desktop/plugin.js`), when
  the desktop half also registers a page, the schema form shows up as that
  entry's **Agent settings** sub-page, so the package has one entry.
- **One page instead of two: `hideAgentSettings: true`.** When your landing page
  already edits everything in the `config_schema`, pass this option to
  `registerSettingsPage` and the generated **Agent settings** sub-page is not
  listed. Your own sub-pages stay. Links to the generated form (`&agent=<key>`)
  open your landing page. This holds only while Settings edits the agent and
  machine your `ctx.rest` reaches (those of the chat in front); for any other
  agent the generated form is listed, opened and saved as without the option.
  The form also appears when your page cannot be shown: under the error if the
  landing page crashes, and as the package's entry if `desktop/plugin.js` is
  turned off or does not load. Keep the `config_schema` either way, because
  `hermes plugins config <name>` and validation read it. Hosts without the
  option ignore it and list both pages.

`src/plugins/hello-runtime/plugin.runtime.js` is a complete runtime example: one
page and two sub-pages, backed by `ctx.storage`.

### Embedding external content

Use the SDK's `<SandboxedFrame src title />` for any external web content
(reader views, dashboards, docs). It renders a sandboxed iframe with the app's
guest-content posture: opaque origin, `allow-scripts` by default, `no-referrer`,
lazy loading. Never mount a raw Electron `<webview>`: it lands on the app's
`persist:` preview partition, sharing the app's cookies and storage.

```ts
interface SandboxedFrameProps {
  src: string      // absolute http(s): or data: URL; any other scheme renders nothing (console.warn)
  title: string    // required — an untitled frame is unlabelled in the a11y tree
  sandbox?: string // extra tokens; filtered through the allowlist below
  className?: string; style?: CSSProperties
  onLoad?, onError?: ReactEventHandler<HTMLIFrameElement>
  ref?: Ref<HTMLIFrameElement>
}
```

The props are an explicit allowlist, not `ComponentProps<'iframe'>`: `allow`
(Permissions-Policy delegation — would hand a third-party site the mic/camera
grant the app holds), `srcdoc`, `name`, `allowFullScreen`, `csp`,
`credentialless` and every other iframe attribute are not props and nothing is
spread onto the element, so they cannot reach the DOM even through a cast.

*Arbitration (allowlist, not blocklist):* the only tokens a caller may add are
`allow-scripts`, `allow-forms`, `allow-downloads`, `allow-pointer-lock`,
`allow-orientation-lock`, `allow-presentation`. Everything else —
`allow-same-origin`, `allow-top-navigation*`, `allow-popups*`, `allow-modals`,
`allow-storage-access-by-user-activation`, and any token the primitive does not
know — is dropped case-insensitively even if passed; an emptied set falls back
to the default posture (`allow-scripts`), because a frame with **no** `sandbox`
attribute is fully privileged. `loading="lazy"` and
`referrerPolicy="no-referrer"` are not props. The opaque origin IS the
containment: guest content cannot reach the app, its storage, or the preload
bridge.

*Webapp (browser tab):* the page's Content-Security-Policy would also bind a
`data:` document, so a `data:text/html` src is rendered through the gateway's
guest shell (`/assets/webapp-guest.html`, its own policy, same opaque origin
and sandbox tokens) instead of being navigated to directly. Scripts run as on
native Desktop; messages the guest posts to `parent` arrive with
`event.source === ref.current.contentWindow`, messages posted to that window
reach the guest, and `onLoad` fires when the guest document has loaded (the
shell announces that with one `{type: 'hermes-guest-loaded'}` message from the
same window, so filter guest messages by type). Post
to `parent`, not `top`: the shell sits between them. Changing `sandbox` after
mount gives the Webapp a fresh frame (a new `ref.current`, the guest restarts
with the new tokens, `onLoad` fires again), so read `ref.current` when you need
the frame rather than keeping the first one. A direct frame on native Desktop
keeps the element and its current document, and the new tokens apply from its
next navigation.

*Teardown:* it is a plain React element — unmounting your pane/page removes the
frame and its realm; nothing is registered app-side for it (the Webapp routes
guest shells through one shared listener that holds frames only weakly).

*Web apps that need their own origin — `siteOrigin`.* Some hosted web apps
(editors, whiteboards) read their own `localStorage`/IndexedDB on boot and crash
in an opaque origin. `<SandboxedFrame src="https://app.example.com" siteOrigin />`
lets an **`https:` page on another origin than the app's** keep that origin:
the frame gets `allow-same-origin` added to its tokens. That pair is only an
escape when the frame is same-origin with its parent; a cross-origin site still
reaches nothing of the app's (the isolation every ordinary cross-origin iframe
has), while popups, top navigation and modals stay shut. The site gets its own
cookies and storage, partitioned under the app by the browser. `siteOrigin` is
ignored for `data:`, `http:` and an `src` on the app's own origin. The check is
made on `src`: a site that later navigates its frame onto the app's origin is
blanked when that page loads, but scripts on it can run before then, so give
`siteOrigin` only to a site you trust as much as your plugin. Older hosts
ignore the prop; check `typeof sdk.frameSandboxFor === 'function'` when your
embed cannot run without it.

Migration for **rss-reader** (#115972): replace the stubbed `/preview` → 501 →
`host.openWorkspace('rss-browser')` → empty `RssBrowserFrame` → `ctx.os.openExternal`
chain with `<SandboxedFrame src={article.url} title={article.title} />` inside
the workspace page; drop the leftover `.rss-browser-frame-host webview` CSS.

### Transcript directives — inline components the model addresses

`TRANSCRIPT_DIRECTIVE_AREA` makes the transcript itself a contribution area.
Register a named directive and the agent can render your component inline in
an assistant message by emitting a paragraph of the form `::name{key="value"}`:

```javascript
import { TRANSCRIPT_DIRECTIVE_AREA } from '@hermes/plugin-sdk'

ctx.register({
  id: 'task-card',
  area: TRANSCRIPT_DIRECTIVE_AREA,
  data: {
    name: 'task', // the model writes ::task{id="BB-12"}
    render: ({ attrs, sessionId, streaming }) => jsx(TaskCard, { taskId: attrs.id, sessionId, streaming })
  }
})
```

`render` receives `{ attrs, source, streaming, sessionId }`. `sessionId` names
the chat whose transcript shows the card (its stored id, else its runtime id;
`null` while that chat has no session yet). Pass it to the `host.composer`
verbs so a card action lands in **that** chat, even when another chat open
side by side holds the active composer:

```javascript
function TaskCard({ taskId, sessionId }) {
  const next = () => {
    // Older hosts don't pass sessionId (undefined): fall back to the active
    // composer, which is what `null` addresses.
    const sent = host.composer.submit(sessionId ?? null, `Continue task ${taskId}`)
    if (!sent) host.notify({ kind: 'warning', message: 'Open that chat to continue' })
  }
  return jsx('button', { onClick: next, children: 'Next' })
}
```

Addressed verbs fail closed: when the card's chat has no visible composer,
`submit` returns `false` and nothing is sent anywhere else.

Rules the host enforces so the surface stays safe:

- The directive must be the **entire paragraph** — `::name` mid-prose stays
  prose, so plugin components can never hijack running text.
- Attributes are **untrusted model output** (`key="value"` pairs, string-only).
  Validate your own fields; render nothing on garbage rather than guessing.
- An **unclaimed** directive (no plugin registered for the name) renders as
  the plain paragraph it always was — nothing breaks when a plugin is off.
- Renders are wrapped in the contribution error boundary: a throw degrades to
  an inline error chip, never a dead message.
- First registration wins on a name collision; namespace adventurous names
  with your slug (`myplugin-board`, not `board`).

Core ships `::preview` as the reference consumer: `::preview{file="…"}`
renders the workspace HTML file **live inside the message** — a sandboxed
`srcdoc` iframe with an opaque origin (scripts run and the widget is fully
interactive; no reach into the app, its storage, or the bridge). The frame
spans the message column up to 960px and follows it on resize, its height
follows the content live, and a theme prelude hands
the document the app's resolved tokens (`--foreground`, `--muted-foreground`,
`--accent`, `--border`, `--card`), the app font, and a transparent
background — so widget-shaped HTML reads as native while a full page keeps
its own design. Non-HTML targets and files outside the session's working
directory fall back to the classic preview card, which
opens the file only when the user clicks it. Tell the agent about your directive in a skill (that's
how it learns to emit it).

Core also ships `::setting{key="display.show_reasoning"}`: the Settings row for
one `config.yaml` key, live in the reply. The directive carries only the key. The
label, description, control and current value come from the app, read from the
machine and profile that own that chat, and nothing changes until the user clicks.
Only everyday switches, numbers and choices from a fixed list the app ships become a
control. Approvals, security, credentials, URLs, paths, anything that gets run, any
field that takes typed text, and any provider, engine, model or voice show as a link to
their Settings page, a key Settings does not have shows as plain text, and an administrator-pinned
key shows locked. Text your plugin draws with `MessageTextContent` belongs to no chat, so
the row is a link there unless you pass `owner={{ connectionId, profile }}`, the agent
that wrote the text.

Previewed widgets can also **talk back**. Inside the frame,
`window.hermes.send('get-price eth')` (or a declarative
`<button data-hermes-send="get-price eth">` — no script needed) hands that
prompt to the agent as a user turn, off-screen: no bubble takes up the
transcript, the widget updating is the visible response. The turn is still
real — it wakes the agent, rides the composer's steer/queue rules, and
persists (typed `hidden`) so resume and the session DB keep the full record.
Prompts are trimmed, capped at 500 chars (`window.hermes.maxLength`), and
throttled to one per second per frame. Nothing is truncated or dropped
silently: `send()` returns a Promise that resolves `{ ok: true }` once the
chat has taken the prompt, or `{ ok: false, error }` where `error` is
`too_long` (with `maxLength`), `throttled` (with `retryAfterMs`), `invalid`,
`no_user_activity`, or `undelivered` (the chat did not take it: it is still loading, read-only, or a
scheduled job that is still running). Check it
before showing a widget as saved. A prompt is taken only within a few seconds
of a click or key press by the person using the app, and resolves
`no_user_activity` otherwise. Send from the handler of the click itself: a
prompt sent on load, from a timer or from a scripted click is refused unless
the person happens to have just used the app.

### Tool media renderers — draw the files your own tools produce [#tool-media-renderers]

A unified package (agent tools + a desktop half) can decide how Desktop shows
the media **its own tools** produce. When an assistant reply delivers a file
with a `MEDIA:` line, Desktop looks for the tool call whose result first named
the path, earlier in the transcript. If the plugin that owns that tool registered a renderer for
the tool's name, your component replaces the built-in player:

```javascript
import * as sdk from '@hermes/plugin-sdk'
import { useEffect, useState } from 'react'
import { jsx, jsxs } from 'react/jsx-runtime'

export default {
  id: 'sound-fx', // the desktop half of the `sound-fx` package
  register(ctx) {
    // Older Desktops don't export the area: keep your old path there.
    if (typeof sdk.TOOL_MEDIA_RENDERER_AREA !== 'string') return

    ctx.register({
      id: 'sound-card',
      area: sdk.TOOL_MEDIA_RENDERER_AREA,
      data: {
        tools: ['sound_fx_generate'], // a tool this package's plugin.yaml registers
        render: props => jsx(SoundCard, props)
      }
    })
  }
}

function SoundCard({ file, args, result, sessionId, fallback }) {
  const [src, setSrc] = useState(null)
  useEffect(() => {
    let live = true
    file.resolveUrl().then(url => live && setSrc(url), () => live && setSrc(''))
    return () => { live = false }
  }, [file])

  if (file.kind !== 'audio' || src === '') return fallback // the built-in player
  return jsxs('figure', {
    children: [
      jsx('figcaption', { children: args.prompt ?? file.name }),
      src && jsx('audio', { controls: true, src })
    ]
  })
}
```

`render` receives:

| Prop | What it is |
|------|------------|
| `file` | `{ path, name, kind, mime, resolveUrl(), showInFolder }`. `path` is the path on the **backend's** machine exactly as the `MEDIA:` line wrote it; never open it yourself. `resolveUrl()` returns a URL this window can load with a local or a remote backend: a range-streaming route for audio and video, a data URL for anything else (capped by the host's file reader), read from the backend that owns the chat. A large file (a 3D model) is better served by your own `plugin_api.py` route, called with `ctx.rest` and the `path`. `showInFolder` opens Explorer or Finder on the file; it is `null` when the file is not on this computer (always in the Webapp), so draw your button only when it is set. |
| `toolName`, `toolCallId` | The producing call. |
| `args`, `result` | The call's arguments and result payload (the result as the tool returned it: an object, or a string). A reopened chat rebuilds them from history, so read fields defensively: `args` can carry display keys (`context`, labels) and `result` can arrive parsed where it was a JSON string live. |
| `sessionId` | The chat whose transcript shows the file (same meaning as a directive's `sessionId`), or `null`. |
| `fallback` | The built-in player for this file. Return it (or `null`) for anything you don't draw. |

What the host guarantees:

- **Ownership is provenance, never file type.** A claim counts only for tools
  your package's own code registered: native tools from [`@plugin.tool`](./plugins/sdk/plugin.md#plugin-tool) (or the legacy `ctx.register_tool`) in
  the same package's `plugin.yaml` plugin, or the tools of the MCP servers your
  portable package declares (a trailing `*` matches by prefix, e.g.
  `mcp__meshy__*`). The backend reports the exact tool names per package
  (`plugins.manage list` → `tools`, from the chat's own backend and agent),
  so a claim on a core tool
  (`text_to_speech`), another plugin's tool, or from a standalone desktop
  plugin with no agent half is refused with a console warning.
- **Everything else keeps the built-in player:** core voice replies, files
  from other tools, user uploads, and any path no tool produced. The earliest
  successful call whose result names the whole path is the producer, so a
  later `ls`, a read, or a plugin tool that takes the file as input does not
  count, and rewriting a file in place does not move it to another tool. A
  path the user named first (an upload, or an output path typed in the
  prompt) has no producer. A failed call (live, or a stored result carrying
  `error` / `success: false`) never produces anything.
- **Fail-safe:** a renderer that throws or returns `null`, a plugin that is
  disabled, a backend too old to report ownership, or a tool whose agent half
  is not loaded all fall back to the built-in player. An MCP server that has
  not connected yet owns nothing; Desktop re-reads ownership on a bounded
  backoff while a claimed tool has no owner, and after `reload.mcp` or a
  plugin-list change, so the card appears once the server is up.
- **Only this app pairs a desktop half with a package.** The
  `.hermes-package.json` marker is written by the installer and the reconcile
  pass; one shipped inside a desktop-only repository is dropped on install.
- **Other surfaces are unchanged.** Tools keep emitting plain `MEDIA:` lines;
  the CLI, the TUI and messaging platforms deliver the file as before.

Before this area existed, a plugin had to make the model emit its own
`::directive` to get a custom card, which needs a skill instruction and leaves
non-Desktop users with a raw directive line. With a renderer, the tool returns
the ordinary `MEDIA:` tag every surface understands and Desktop alone upgrades
it.

### Mount-scoped chrome (`Contribute`)

`ctx.register` is for **permanent** contributions. When chrome should live and
die with a component that's already on screen (a page's own header control
leaves when the page unmounts), render `<Contribute>` inside it instead:

```javascript
import { Contribute, WORKSPACE_PAGE_HEADER_AREA } from '@hermes/plugin-sdk'

jsx(Contribute, {
  area: WORKSPACE_PAGE_HEADER_AREA,
  id: 'my-page:switcher', // namespace with your slug
  children: jsx(MySwitcher, {})
})
```

It registers on mount and disposes on unmount automatically.

For a page-header control, use `WorkspacePageHeaderControl` instead. It picks
the placement from where the page renders: in the workspace pane it
contributes to `WORKSPACE_PAGE_HEADER_AREA`, and anywhere else (a split route
tile) it renders its children in place. Put it where the control should sit
when inline:

```javascript
import { WorkspacePageHeaderControl } from '@hermes/plugin-sdk'

jsx(WorkspacePageHeaderControl, {
  id: 'my-page:switcher', // namespace with your slug
  children: jsx(MySwitcher, {})
})
```

`WorkspacePageHeaderControl` is new in this release. Older desktop builds don't
export it, and a named import of a missing SDK export stops the plugin module
from loading. A plugin that must also run on older builds either feature-detects
through a namespace import (`import * as sdk from '@hermes/plugin-sdk'`, then
`sdk.WorkspacePageHeaderControl ?? …`) or keeps the raw `Contribute` form above.

### Sidebar nav visibility and order (`SIDEBAR_NAV_PREFS_AREA`)

A plugin hides or re-orders the sidebar's top nav rows by **contributing a
preference**, not by writing a setting. Core merges every `sidebarNav.prefs`
contribution at render and applies the result to the rows it would otherwise
show; the default list itself never changes.

```ts
import { SIDEBAR_NAV_PREFS_AREA, type SidebarNavPrefsContribution } from '@hermes/plugin-sdk'

// Payload (`data`) of a sidebarNav.prefs contribution
interface SidebarNavPrefsContribution {
  hide?: string[]   // rows to drop
  order?: string[]  // rows to place first, in this order
}

ctx.register({
  id: 'prefs',
  area: SIDEBAR_NAV_PREFS_AREA,
  data: { hide: ['cron'], order: ['capabilities', 'new-session'] } satisfies SidebarNavPrefsContribution
})
```

Nav ids are the rows' own ids. Core rows: `new-session`, `capabilities`,
`messaging`, `artifacts`, `cron` (the `SidebarNavId` type; `artifacts` and
`cron` only render in Advanced mode). A contributed row's id is its
**registered** `SIDEBAR_NAV_AREA` id, which `ctx.register` namespaces to
`${pluginId}:${id}` — a plugin that registered `{ id: 'kanban-nav', area:
SIDEBAR_NAV_AREA }` as `kanban` names that row `'kanban:kanban-nav'` in
`hide`/`order`.

**Arbitration.** Hidden rows are the **union** of every contribution's `hide`
(no plugin can un-hide another's row; hide beats order), except
`capabilities`: the row hosting the Plugins tab is the user's path to a
plugin's own off-switch, so it can be moved but never hidden. Contributions
apply in the registry's area order — **lowest `order`, then registration** —
and the first one's `order` wins: later contributions place only ids not yet
placed, rows no order names keep their default relative order after the
named ones. Unknown ids are inert.

**Teardown.** The contribution lives in the registry, so disabling or reloading
the plugin disposes it and the rows come straight back — nothing to clear.
This is why it is not a `host.sidebar.hide()` verb: `host` is a singleton that
cannot attribute a write, a persisted preference would outlive the plugin, and
two plugins would overwrite each other's order.

**Persisting the user's choice** is the plugin's job, in its own
`ctx.storage`: read the saved prefs on `register`, contribute them, and on every
edit save + dispose + re-contribute (re-registering the same `id` replaces it).

```ts
// sidebar-manager: replaces `[data-sbm-off] { display:none }` + re-parenting <li>s
let dispose = () => {}
const apply = (prefs: SidebarNavPrefsContribution) => {
  dispose()
  dispose = ctx.register({ id: 'prefs', area: SIDEBAR_NAV_PREFS_AREA, data: prefs })
}
apply(ctx.storage.get('navPrefs', {}))
// in the editor's onChange:
ctx.storage.set('navPrefs', next); apply(next)
```

Session sections (Pinned, Recents, Cron jobs) are not covered — nav rows only.

**In the redesign** the same preferences apply to the global rail, by the same ids:
`capabilities`, `artifacts` (Library) and `cron` (Routines) are its movable core
destinations, beside plugin pages. Chats and Agents always lead the rail and
Settings stays at its foot — the redesign's homes for what classic keeps outside
its nav rows — so a preference never moves or hides them; `new-session` and
`messaging` have no rail button there and are inert, like any unknown id.

## Host API

Everything on `host` is reachable from anywhere in a plugin. State atoms are
readonly — read with `.get()` in handlers, subscribe with `useValue(atom)` in
components.

```ts
host.state.activeSessionId  // ReadableAtom<string | null>
host.state.awaitingResponse // ReadableAtom<boolean>  true until the first assistant payload
host.state.busy             // ReadableAtom<boolean>  focused chat is working after a send
host.state.busyBySession    // ReadableAtom<Record<string, boolean>>  runtime id → mid-turn
host.state.focusedSessionId // ReadableAtom<string | null>  (runtime id of the FOCUSED session — tile-aware; prefer for session.* RPC)
host.state.focusedSessionProfile // ReadableAtom<string>  (owner profile of the focused chat — same value as `profile`)
host.state.focusedSessionOwner // ReadableAtom<{ connectionId, profile } | null>  (machine and agent of the focused chat)
host.state.focusedStoredSessionId // ReadableAtom<string | null>  (durable id — navigation / session-list matching)
host.state.focusedUsage     // ReadableAtom<UsageStats | null>  (live streamed usage of the focused session, no RPC needed)
host.state.cwd              // ReadableAtom<string>
host.state.gateway          // ReadableAtom<string>  socket state ('idle' | 'connecting' | 'open' | …)
host.state.model            // ReadableAtom<string>
host.state.profile          // ReadableAtom<string>  the agent the plugin is used for (see below)
host.state.gatewayProfile   // ReadableAtom<string>  the agent the window's gateway socket is homed on
host.state.viewport         // ReadableAtom<{ width, height, narrow }>
```

`profile` names the agent the plugin is being used for: the owner of the focused
chat, or a draft's agent, else the window's own agent. It follows focus live, and
`ctx.rest` / `ctx.socket` always go to that same agent's backend. The machine is
`focusedSessionOwner?.connectionId`, else `connectionId`; key anything you cache from
`ctx.rest` by both. `focusedSessionOwner` is null when no single machine is known for
the chat. If several machines or agents claim it, `profile` and `ctx.rest` both mean
the window's own agent. A list refresh or a compression of the chat in front does not
change the value. `profile` is not the socket's home. One backend serves every
agent, so opening another agent's chat leaves the socket where it was. A plugin that fences work to the socket reads
`gatewayProfile` with `connectionId` and `gateway`. Your plugin's desktop half is
app-level, so the app runs one copy of it whichever agent is on screen. When an
agent has a different version installed, the Plugins page says so and offers
"Use vX in the app".

`viewport.narrow` is true below the 640px sidebar dock point, in both shells. The redesign
turns its own sidebar and page panels into sheets below 1024px; that is shell chrome, not
this contract, so a plugin that adapts its layout to `narrow` sees the same breakpoint
whichever shell hosts it.

`gatewayActivationEpoch` is a named SDK export: `import { gatewayActivationEpoch } from '@hermes/plugin-sdk'`.
It reads the canonical activation counter, which changes on every active route
selection, including same-agent source swaps. Capture `const epoch = gatewayActivationEpoch()`
alongside the route before asynchronous work, then check both the captured route
and `gatewayActivationEpoch() === epoch` before mutation or UI publication. This
read-only counter is not a credential, permission grant, or durable gateway/session identity.

`host.state.gateway` is the WebSocket connection, not whether a chat turn is
running. A session can be mid-turn while the socket is `open`; another session
can be idle at the same time. Disable composer or plugin actions from the
**focused session's** turn-busy (`host.state.busyBySession[sessionId]`, or that
session's `view.$busy`) — never from `gateway`, and never from a process-global
busy flag.

```ts
host.notify({ kind, message, title?, detail?, action?, durationMs? })  // toast; returns id. An error or warning without a
                                          // button closes after a while and is kept in Notifications; durationMs: 0 keeps it up
host.notifyError(error, fallbackMessage)                   // toast an error
ctx.os.notify({ title, body?, tag?, silent?, icon?, activate?, onActivate?, actions? })
                                           // native OS notification (attributed to your plugin)
ctx.os.openExternal(url)                   // OS default handler (browser, mail, spotify:) → Promise<boolean>
ctx.os.revealPath(path)                    // reveal in Finder / Explorer → Promise<boolean>
ctx.os.writeClipboard(text)                // system clipboard → Promise<boolean>
ctx.files.requestFolder()                  // the app's folder picker → { ok, folder: { id, name, path } | null }
ctx.files.readText(folder, 'notes/a.md')   // folder = 'data' or a granted folder's id; path is relative
ctx.pet.say(text, { id?, tone?, ttlMs? })   // line in the core pet's speech bubble → disposer
ctx.pet.clear(id?)                         // drop one line (or all of yours)
ctx.pet.visible                            // ReadableAtom<boolean> — is a pet on screen?
ctx.runAction('view.showBrowser')          // run a built-in app action → { ok: true } | { ok: false, reason, error }
ctx.listActions()                          // [{ id, label, category }] — the ids runAction accepts
host.navigate('/route')                    // hash-route navigation
host.openSession(id, { profile?, intent? }) // open a stored session core-style;
                                           //   profile: soft-swap to that profile's backend first
                                           //   intent: 'in-place' (default) | 'stack' | 'tab' | 'window'
host.newChat(profile?)                     // fresh chat draft, optionally in another profile
host.openWorkspace(id, { render, title?, minWidth?, onClose?, approvalScope?, conversation? })
                                           // dock a plugin-rendered tab into the MAIN
                                           //   workspace zone and reveal it; returns a disposer.
                                           //   approvalScope: 'per-profile' (a room of several
                                           //   profiles) shows a per-profile approvals hint in
                                           //   the statusbar instead of the active profile's mode.
                                           //   conversation: true makes opening it take over as the
                                           //   conversation being worked in, as opening a chat does
host.setWorkspaceTitle(paneId, title)      // rename the open pane `plugin-workspace:<id>`: its tab
                                           //   takes the title where it is, nothing is fronted
host.publishWorkspaceAgent(paneId, { connectionId, profile })
                                           // the agent New chat starts while pane
                                           //   `plugin-workspace:<id>` is in front; returns the
                                           //   function that withdraws it. Publish only while the
                                           //   view is on screen (see host.paneVisibility)
host.paneNeedsUser(paneId)                 // a card in this pane now waits for the user: a page
                                           //   expanded over it gives the layout back
host.paneVisibility(paneId)                // ReadableAtom<boolean> — is a contributed pane
                                           //   actually on screen (its zone's active tab)?
host.onEvent(type, fn)                     // gateway event stream ('*' = all); returns disposer.
                                           //   Calls made during register() are retired with the
                                           //   plugin; elsewhere prefer ctx.onEvent (always tracked)
host.logs(...)                             // tail an app log file
host.status()                              // one-shot system status snapshot
host.restartGateway()                      // restart the backend gateway
host.profileRoutes()                       // [{ profile, targetProfile, connectionId, mode }]
host.requestProfile<T>(route, method, params?, timeoutMs?, { spawnPriority? })   // registry-routed RPC; no foreground swap
host.requestProfile<T>(profile, method, params?) // legacy v1/local overload
host.request<T>(method, params?)           // active-gateway JSON-RPC — the real power
host.sessions.pin(storedSessionId, pinned?, index?)  // pin/unpin (default pinned=true); index = slot in Pinned;
                                           //   same store the row's ⇧-click / drop writes
host.sessions.reorder(ids)                 // replace the manual Recents order (what a drag persists); [] resets
host.sessions.reorderPinned(ids)           // permute the Pinned section (the pinned drag path)
host.sessions.setColor(storedSessionId, color | null)  // per-session colour override; null clears
host.skills.list(profile?)                 // every skill for the scope (Capabilities endpoints)
host.skills.setEnabled(name, on, profile?)  // enable/disable a skill — the Capabilities toggle
host.toolsets.list(profile?)               // toolsets + enabled state
host.toolsets.setEnabled(name, on, profile?)// enable/disable a toolset
host.profiles.list(scope?: ProfileScope)   // the profile list the profile rail reads
host.setProfileBackend({ plugin, profile, purpose?, prepare? | url, token })  // run a profile's backend yourself → { applied }
host.clearProfileBackend({ plugin, profile, beforeApply? })  // give it back to this computer's backend → { applied }
host.profileBackendFeatures                // { prepare, purpose, beforeApply }: what this build supports
host.pluginDecisions                       // READ-ONLY atom: this window's plugin on/off decisions (frozen copies)
host.i18n.registerAppLocale(id, { endonym?, rtl?, translations? })  // add a whole UI language (language pack); returns disposer
host.i18n.languageOptions()                // [{ id, endonym, rtl, source }] — what the language switcher lists
```

`host.request` is the same JSON-RPC the app itself uses (sessions, config, skills,
cron, kanban, …). `host.requestProfile` accepts a descriptor from
`host.profileRoutes()` and routes that RPC through its exact registry source and
agent without changing the active chat or machine. The name-only overload is
retained only for the sole-local/legacy topology; registry-aware plugins should pass
the descriptor so two sources exposing the same agent name cannot collide.

A call that has to open a connection to another agent dials at background priority
by default. After a failed dial to that agent, background calls fail fast while the
reconnect backoff runs (`Backend for "<profile>" is reconnecting; retry after it settles.`)
instead of redialing on every tick. When the call IS a user action (a save,
a button press, a dialog opening), pass
`host.requestProfile(route, method, params, undefined, { spawnPriority: 'foreground' })`
so it dials at once. Keep the background default for polling and roster warming.

`host.openWorkspace(id, { render, title?, minWidth?, onClose? })` docks a
plugin-rendered view into the **main workspace zone** — the same center area
session tiles and previews use — as a tab, and reveals it. Re-calling it with
the same `id` refreshes the content in place and re-fronts the tab instead of
opening a duplicate. Closing the tab (the tab's Close control or ⌘W) tears the
registration down and fires your `onClose`; the returned disposer closes it
programmatically. Feature-detect it (`typeof host.openWorkspace ===
'function'`) and fall back to a regular contributed pane on older desktop
builds — the Agents plugin's group-chat rooms are the reference consumer (main-window
takeover when available, in-panel view otherwise).

`host.setProfileBackend()` routes one agent to a backend your plugin runs on
this computer, typically a sandbox behind a loopback proxy. The app asks the
user first in a native dialog that names your plugin and the agent, says the
chats will run "on this computer", and shows your optional `purpose` (one line,
at most 160 characters) as your plugin's own words. It accepts only
`http://127.0.0.1`, `localhost` or `[::1]` addresses and refuses an agent that
already connects to a remote host or runs through another plugin. It resolves
`{ applied: false }` when the user declines.

- Pass `url` and `token` for a backend that is already running, or `prepare`
  to start it only after the user agrees: the app confirms, awaits
  `prepare()` for `{ url, token }`, then switches without asking again. The
  agent stays on this computer's backend until then. A Cancel never calls
  `prepare`; if it throws, nothing changes and the error propagates.
- A hook (`prepare`, `beforeApply`) may run for up to 10 minutes. The composer
  and the queue hold messages for as long as it runs. A hook that has not
  returned after 10 minutes loses the hold, and messages then go to the backend
  the agent is still on. The user's answer is kept for 5 minutes: when a hook
  returns later than that, the app asks once more before it switches.
- On a switch, only that agent's chats reconnect, in place, in every open
  window; each window stays on the agent it shows. A window connected to
  another machine is left as it is, also when the agent it shows there has
  the same name. The agent rail marks it
  Sandboxed, the app lists agents from this computer for it, and it stops
  copying desktop plugins out of that agent's home.
- `host.clearProfileBackend()` routes the agent back after the same kind of
  confirm. Pass `beforeApply` to stop your backend in between (and clear core's
  `profiles_run_elsewhere` marker): the app asks, awaits `beforeApply()`, then
  switches back without asking again. An agent that had its own local entry
  (saved SSH settings) gets it back.
- The app skips that home's desktop plugins only while the agent is routed
  to your backend or marked. After the switch back the home is this computer's
  again and is read like any other agent's: desktop plugins found in it are
  copied out and loaded, and Hermes's own backend uses its `config.yaml`,
  hooks, cron jobs and skills. If your sandbox can write the home, grant
  `plugins/` and `desktop-plugins/` read-only inside it, and treat whatever
  else it can write there as input the user's own backend will trust.
- While core's `profiles_run_elsewhere/<profile>.json` marker names an agent,
  the app refuses to start it on this computer, so a lost route fails closed.
- While the agent's connection is down, the app asks
  `GET /api/plugins/<plugin>/status` on the agent's route. Answer
  `{ "state": "starting" | "restarting" | "stopping" }` for a planned
  transition and `"running"` once the backend is back: the status bar and
  composer then show "Restarting sandbox…" instead of offline. A request the
  restart or the switch cut off waits for the backend and is sent again only
  when a second run cannot repeat work: it was never written to the socket, it
  is a read the app repeats (`session.resume`, `session.history`), or it
  carries a `submission_id` or `input_id`. Any other request fails with the
  connection's error, as it does without a plugin, and nothing sends it again.
  Any other answer is a failure. With no planned transition, a request whose
  connection went silent (a heartbeat timeout) is not sent again: its caller
  gets the error.
- The composer keeps a message away from a backend that is about to go away.
  During a switch (`"starting"`, `"stopping"`) the message stays in the composer
  until the agent is on its new backend. During a switch the composer also
  does not take `host.composer.submit` or other requests sent through it:
  nothing is sent or queued, although the call still returns `true` while a
  composer is visible.
  During `"restarting"` a message waits in the chat's queue and is sent when the
  backend is back, so report `"restarting"` only when the same backend returns
  with the same sessions.

Feature-detect with `typeof host.setProfileBackend === 'function'` and
`host.profileBackendFeatures`.

`host.paneVisibility(paneId)` returns a readonly reactive atom that is `true`
while a contributed pane is actually on screen: present in the layout tree,
not dismissed or hidden, its zone un-minimized, and holding its zone's active
tab slot (a lone pane in its own zone counts). The id is the
contribution-scoped pane id, `<pluginId>:<paneId>`. Atoms are memoized per id,
so calling it in render is safe. Use it to register companion UI only while
your pane is visible — in the classic shell, the Agents plugin's Cronjobs pane is the reference consumer: it
registers while the Bots pane holds the sidebar tab and unregisters when the
user tabs back to Sessions. Feature-detect on older desktops
(`typeof host.paneVisibility === 'function'`) and fall back to
always-registered behavior.

`host.profileRoutes()` inventories every registered source in the current connection
registry. Connect-on-demand SSH sources expose a credential-free `default` seed
route without opening a tunnel, so a plugin can be the first caller that dials them;
an SSH `remoteProfile` remains the route's backend `targetProfile`. `connectionId`
is the registry routing identity;
pair it with `profile` for keys and persistence. Endpoint, token, SSH host/key, and
other raw connection fields never cross the plugin IPC boundary. `profile` is the
source-local route used
for requests; `targetProfile` is the backend Hermes agent served by that route.
They differ when a route explicitly maps to another backend agent (for example an
SSH `remoteProfile` override or a legacy per-agent URL alias). This distinction
preserves backend identity without exposing connection secrets.

Agent-shaped plugins get first-class methods too:
`profiles.list` (each agent + its most recent conversation as
`last_session`; pass `include_sessions: false` to skip the per-agent DB
probe; pass `preferred_session_ids: { profileName: sessionId }` for an
exact, existence-checked lookup of one pinned session per agent — each
named row gains a `preferred_session` summary that resolves hidden rows
and compression lineages to their live tip, or `null` when the id is
definitively gone; older gateways ignore the param and omit the field)
and `profiles.create` (`name`, `description`, `clone_from`,
`clone_all`, `no_skills`, `soul`, optional `model` + `provider` pin) — the
ws twins of the dashboard's `/api/profiles` REST routes.
`host.state.busy` is the focused chat's live turn (thinking and streaming).
`host.state.awaitingResponse` stays true from send until the first assistant
payload. Both follow the chat the user is actually looking at — the focused
session tile when one holds focus, else the primary workspace chat (the same
signal the statusbar's busy pulse reads). Subscribe in a component:

```javascript
const busy = useValue(host.state.busy)
```

For token-level detail, listen with `host.onEvent` (`message.start`,
`message.delta`, `message.complete`).

`host.onEvent` streams live gateway events (message deltas,
session lifecycle, tool activity). Listeners are isolated — a throw in your
listener can't affect app dispatch. Every `host` door is async-safe: a sync throw
from an internal helper (e.g. no desktop bridge in a plain browser) becomes a
rejection your `.catch()` sees, never an error-boundary crash.

#### Live tool progress — `tool.progress` [#tool-progress-event]

While a tool call runs, an MCP server that sends `notifications/progress` (the
MCP spec's progress channel; Hermes opts in by sending `_meta.progressToken` on
every `tools/call`) reaches the renderer as a `tool.progress` event. The native
tool row shows it as `42% · <message>` next to its timer; a plugin can render
its own view:

```javascript
ctx.onEvent('tool.progress', ({ session_id, payload }) => {
  // payload: { tool_id, name, progress, total, percent, message }
  if (payload.name.startsWith('mcp__meshy__')) showRefineProgress(payload.tool_id, payload.percent, payload.message)
})
ctx.onEvent('tool.complete', ({ payload }) => clearRefineProgress(payload.tool_id))
```

| Field | Type | Meaning |
|---|---|---|
| `tool_id` | `string` | The call id; the same `tool_id` as the call's `tool.start` / `tool.complete` |
| `name` | `string` | Registered tool name (`mcp__<server>__<tool>`) |
| `progress` | `number` | The server's raw progress value |
| `total` | `number \| null` | The server's total, when it sent one |
| `percent` | `number \| null` | `0`–`100` (rounded, clamped) when `total` is set, else `null` |
| `message` | `string \| null` | The server's progress message |

Events are throttled to at most one per 500 ms per call; the first update and
the one that reaches `total` always arrive. They are never stored in the
transcript, so a reopened session shows only the finished row.

`ctx.os` is the curated OS door — every way a plugin reaches outside the app
window, in one namespace attributed to your plugin. `ctx.os.notify` posts a
**native OS notification** — the same Electron pipeline the app's own
approval/turn alerts use. It fires only while the user is away from Hermes
(backgrounded / unfocused); use `host.notify` for the in-app toast when
they're looking at the app. Users can silence it per device under Settings ▸
Notifications ▸ "Plugin notifications", and repeats from the same plugin are
throttled, so treat it as a signal for genuinely notable events — not a log.

Rich presentation + activation (extends the original `ctx.os` door):

```ts
ctx.os.notify({
  title: 'New match found',
  body: 'Someone matched your signal',
  icon: '/abs/path/to/icon.png', // Electron Notification icon
  // Body click → focus Hermes + navigate. Same vocabulary as OS deep links:
  activate: 'hermes://index-network/intent/1',
  // or: activate: '/index-network/intent/1'
  // or: activate: { path: '/index-network/intent/1' }
  onActivate: () => focusLocalState('1'), // optional renderer callback
  actions: [
    { id: 'open', label: 'Open', activate: 'hermes://index-network/intent/1' },
    { id: 'dismiss', label: 'Dismiss', onAction: () => dismiss('1') },
  ],
})
```

`activate` is deeplink-compatible: `hermes://index-network/intent/1` and the
hash path `/index-network/intent/1` resolve to the same in-app route (and the
same `hermes://…` URL works as an OS deep link). Action buttons only render on
signed macOS builds; elsewhere the body click still activates. Navigation only
happens on user click — never from a background event alone.

The other doors (`openExternal`, `revealPath`, `writeClipboard`) resolve
`false` instead of throwing when the capability isn't available (older desktop
shell, plain browser) — branch on the result rather than sniffing the bridge.

### Files — `ctx.files` [#plugin-files]

`ctx.files` is the one sanctioned way for a plugin to touch files on the
computer running Desktop. A plugin reaches exactly two kinds of folder:

- **Its own data folder**, handle `'data'`: private to the plugin, always
  available, no prompt. Use it for caches, indexes and exports that are too big
  for `ctx.storage`.
- **Folders the user granted it**: `ctx.files.requestFolder()` opens the app's
  own folder picker (titled with your plugin's name; you cannot change its
  copy). The grant is remembered for your plugin across restarts, listed under
  your plugin in **Capabilities → Plugins → Folder access**, and the user can
  revoke it there at any time. Uninstalling the plugin drops its grants.

Every call names a folder handle and a path **relative to that folder**. The
app's main process checks each call: `..`, absolute paths, drive letters and
symlinks that resolve outside the folder are refused, never normalized, and
nothing inside Hermes' own data (the Hermes home with `config.yaml`, `.env`,
auth and agents; the app data folder with every plugin's data and the grants
record) is reachable. A folder that holds or sits inside Hermes data (however
it is spelled: a bind mount, a macOS firmlink, a WSL share or a
`\\localhost\C$` share counts), a key folder such as `~/.ssh`, or a kernel
filesystem such as `/proc` (wherever it is mounted) cannot be granted at all;
the app tells the user why. Only plain files are read or written: a pipe, a
device or a hard-linked file is refused, and a file swapped for a link between
the app's check and its open is refused rather than followed.

```ts
// First run: ask once, remember the handle.
let vault = (await ctx.files.folders())[0]
if (!vault) {
  const picked = await ctx.files.requestFolder()
  if (!picked.ok || !picked.folder) return   // cancelled, refused, or an older app
  vault = picked.folder
}

const listing = await ctx.files.list(vault.id, 'notes')        // { ok, entries: [{ name, path, isDirectory }], truncated }
const note = await ctx.files.readText(vault.id, 'notes/a.md')  // { ok, text, size, mtimeMs }
await ctx.files.writeText(vault.id, 'notes/b.md', '# B\n', { exclusive: true }) // refuses to replace a file
await ctx.files.rename(vault.id, 'notes/b.md', 'c.md')         // same folder only
await ctx.files.trash(vault.id, 'notes/c.md')                  // OS trash, recoverable
await ctx.files.readDataUrl(vault.id, 'img/cover.png')         // { ok, url: 'data:image/png;base64,…' }
await ctx.files.stat(vault.id, 'notes/a.md')                   // { ok, exists, isDirectory?, size?, mtimeMs? }
await ctx.files.writeText('data', 'index.json', JSON.stringify(index))
await ctx.files.release(vault.id)                              // give the folder back
```

No member throws. `dataFolder` is the string `'data'`; `folders()` resolves
an array of `{ id, name, path }` (empty when the app has no door);
`release(id)` resolves `true` when it gave a folder back and `false`
otherwise. Every other member resolves `{ ok: true, … }` or
`{ ok: false, error, message }`, where `error` is one of `invalid-path`, `outside-folder`, `protected`,
`not-granted` (revoked, or another plugin's folder), `folder-missing`,
`folder-changed` (the granted folder was moved or replaced: ask again),
`not-found`, `exists`, `is-directory`, `not-a-directory`, `not-a-file`,
`binary`, `too-large`, `sensitive-file` (`.env`, SSH keys and similar are
refused even inside a granted folder, under any spelling the OS treats as the
same name, and cannot be renamed or trashed),
`io-error`, or `unavailable` (an app build without
the door: feature-detect with `ctx.files?.…`). Limits: text reads and writes up
to 4 MiB, data URLs up to 16 MiB, listings up to 10,000 entries. Reads are
refused past the limit, never truncated. A write needs its parent folder to
exist.

Paths are on the machine running Desktop, not on a remote backend. To work
with the backend's files, go through your plugin's `ctx.rest` routes.

### Pet bubble — `ctx.pet` [#pet-bubble]

The core pet (the petdex mascot, in-window or popped out into its own OS
window) has a speech bubble. `ctx.pet` lets a plugin put a short line in it,
so you never have to find the pet in the app DOM or float your own overlay
over it:

```ts
register(ctx) {
  // Shows "DeepSeek ¥12.40 left" over the pet for 8 s, labelled "Pet Wallet".
  const dispose = ctx.pet.say('DeepSeek ¥12.40 left', { id: 'balance', ttlMs: 8000 })

  // Same id → replaces the line in place (a refreshed balance, a countdown).
  ctx.pet.say('DeepSeek ¥11.90 left', { id: 'balance' })

  // Tones: 'info' (default), 'wait' (clock glyph), 'error' (alert glyph).
  ctx.pet.say('Codex 5h quota at 90%', { id: 'quota', tone: 'wait' })

  dispose()              // remove early, or
  ctx.pet.clear('quota') // by id, or ctx.pet.clear() for all of yours

  // No pet on screen? Fall back to your own status-bar chip or pane.
  const visible = ctx.pet.visible.get()
}
```

```ts
interface PluginPet {
  say(text: string, options?: { id?: string; tone?: 'info' | 'wait' | 'error'; ttlMs?: number }): () => void
  clear(id?: string): void
  visible: ReadableAtom<boolean>
}
```

What the host guarantees, so you don't have to:

- **Plain text.** Control characters and bidi overrides are stripped,
  whitespace collapses to one line, and the text is capped at 120 characters.
  It renders as a text node; markup shows literally.
- **Attributed.** Your plugin's name (from the Plugins inventory) is printed
  above the line, so the user can tell your words from the pet's.
- **Short-lived.** Each line expires after `ttlMs` (default 6 s, clamped to
  1–30 s). Re-`say` with the same `id` to keep a value up. At most 3 lines per
  plugin are live (the oldest is evicted) and the bubble shows the newest
  line from any plugin.
- **Rate-limited.** 10 `say` calls per plugin per 10 s; extra calls are dropped
  with a console warning and return a no-op disposer.
- **Core first.** When the agent hits an error or is waiting on the user, the
  core status bubble wins; your line shows again once that clears (if it
  hasn't expired).
- **The user's pet setting wins.** If no pet is adopted, or it is turned off,
  nothing shows. `ctx.pet.visible` lets you branch on that.
- **Cleaned up with you.** Disabling, unloading, or hot-reloading your plugin
  removes every line it still has up.

In-window, the bubble appears only for plugin lines (the app itself shows the
agent's status). In the popped-out overlay, plugin lines share the bubble with
the core status lines. The overlay is a separate window that loads no plugin
code; the main window sends it the live lines with the rest of the pet state.

Pointer input on the pet (drag, shift-click pop-out, overlay click) belongs to
the host and has no plugin hook. Use a palette command, a status-bar item, or
your own pane for actions.

### Run app actions — `ctx.runAction` [#run-app-actions]

The app's own commands — the ones behind keyboard shortcuts and the command
palette — can be run by id. The plugin gets exactly the handler the shortcut
runs, so the user rebinding (or unbinding) that shortcut in Settings ▸ Keyboard
Shortcuts changes nothing for you:

```ts
import { TITLEBAR_AREAS } from '@hermes/plugin-sdk'
import { jsx } from 'react/jsx-runtime'

register(ctx) {
  ctx.register({
    id: 'browser',
    area: TITLEBAR_AREAS.right,
    render: () => jsx('button', { onClick: () => ctx.runAction('view.showBrowser'), children: 'Browser' })
  })

  // Results are values, never exceptions.
  const result = ctx.runAction('nav.settings')
  if (!result.ok) console.log(result.reason, result.error)

  // Discover what is allowed (labels are localized, same as the shortcuts panel).
  for (const { id, label } of ctx.listActions()) console.log(id, label)
}
```

```ts
interface PluginContext {
  runAction(id: PluginAppActionId): PluginRunActionResult
  listActions(): Array<{ id: PluginAppActionId; label: string; category: string }>
}

type PluginRunActionResult =
  | { ok: true }
  | { ok: false; reason: 'unknown' | 'denied' | 'unavailable'; error: string }
```

Only view and navigation actions are allowed. `PluginAppActionId` is the typed
union; `PLUGIN_APP_ACTIONS` is the same list at runtime:

| Id | What it does |
|---|---|
| `view.showBrowser` | Toggle the browser panel |
| `view.showFiles` | Show the file browser |
| `view.toggleSidebar` | Toggle the left sidebar |
| `view.toggleRightSidebar` | Toggle the right side |
| `view.toggleReview` | Toggle the review (git) pane |
| `view.toggleStatusbar` | Toggle the status bar |
| `view.findInPage` | Open find-in-page |
| `composer.focus` | Focus the composer |
| `session.new` | Start a new chat |
| `session.focusSearch` | Focus session search |
| `conversation.scrollPageUp` / `conversation.scrollPageDown` | Scroll the transcript a page |
| `nav.commandPalette` | Toggle the command palette |
| `nav.settings`, `nav.profiles`, `nav.capabilities`, `nav.messaging`, `nav.artifacts`, `nav.cron`, `nav.agents` | Open that page |
| `keybinds.openPanel` | Open Settings ▸ Keyboard Shortcuts |

Anything else is refused: `{ ok: false, reason: 'denied' }` for a real app
action that is not on the list (archive, pin, agent / model / reasoning
switches, terminals, new window, open folder, HUD, close tab, …),
`reason: 'unknown'` for an id that does not exist. Either way nothing runs and a
`[plugin:<id>] runAction: …` warning is logged. `reason: 'unavailable'` means the
app shell that owns the handlers is not mounted yet (very early startup; retry
from a user action), or that the action does nothing in this window's interface:
`view.toggleStatusbar` in the redesigned shell, which has no status bar, answers
`unavailable` instead of reporting a toggle that changed nothing. Destructive and privileged operations (deleting sessions,
signing out, approvals, model/provider changes, updates, quitting) are not app
actions a plugin can run.

Feature-detect on older hosts: `ctx.runAction?.('view.showBrowser')`.

### Preview page scripts — `ctx.preview` [#preview-page-scripts]

`ctx.preview.executeJavaScript(code)` runs `code` in the focused session's
preview Browser tab (the same guest runner `drive_preview` and the preview tour
use) and resolves the script's completion value. That page can be one the user
is signed in to, so script there can read their session. The door is closed by
default and the **app** arbitrates every call:

1. **Declare it.** The plugin's default export lists the capability:

   ```js
   export default {
     id: 'page-tools',
     name: 'Page Tools',
     capabilities: ['preview.executeJavaScript'],
     register(ctx) {
       ctx.register({ area: PALETTE_AREA, id: 'title', data: {
         id: 'pageTools.title', label: 'Copy page title',
         run: async () => ctx.os.writeClipboard(String(await ctx.preview.executeJavaScript('document.title')))
       } })
     }
   }
   ```

   A plugin that did not declare it is refused on every call; nothing is asked
   and nothing runs.
2. **The user allows it per origin.** The first call on a page origin raises an
   app-owned dialog naming the plugin and the origin (`https://mail.example.com`).
   *Allow on this site* persists a grant for that plugin and origin; *Don't
   allow* (or Esc) refuses for the rest of the app run, then asks again next
   launch. Grants are listed on the plugin's row in **Capabilities → Plugins**,
   each with its own revoke; a revoked origin asks again.
3. **Web origins only.** `http(s)://host[:port]`; `about:blank`, `data:` and
   `file:` pages are refused because a grant could not be scoped to one site.
4. **The origin is re-checked in the page.** The script runs behind an
   in-page `window.location.origin` guard, so a navigation between the consent
   check and the run refuses instead of landing on another site.

```js
ctx.preview.isAvailable()             // declared AND a live Browser page in this window (not consent)
await ctx.preview.executeJavaScript(code)
// rejects: undeclared · 'No preview page is open.' · non-web origin ·
//          '<Plugin> is not allowed to run scripts on <origin>.' · page changed origin
```

Reach the page only through this door. Querying or creating a `<webview>`
(`document.querySelector('webview')`) bypasses the declaration and the
consent, and fails the catalog's `desktop surface` lint (`preview guest
reach`). A popped-out Browser window is not bridged.

### Desktop appearance settings — `host.settings`

`host.settings` is the supported door for the small set of Desktop-local
appearance preferences plugins may share with the native Settings page. Every
key is bound to the store atom + setter the Settings page itself uses, so a
plugin write is exactly a user click on that control: it takes effect at once,
persists through the preference's existing storage schema, and the last write
wins (no plugin "owns" the value afterwards, nothing to tear down for `set`).

```ts
type DesktopSettingValues = {
  'backdrop.v1': boolean
  chatTextScale: 90 | 100 | 110 | 125 | 150 | 175 // percent; Appearance → Chat Text Size
  'composerPopout.gesturesEnabled': boolean
  'intro-splash.v1': boolean
  'reasoning.collapsedByDefault': boolean
  sessionListDensity: 'compact' | 'comfortable' | 'detailed'
  tabStripDefault: 'auto' | 'always' | 'never'
  'turnWorkFold.v1': boolean // Appearance → Fold finished turns into one line
}
host.settings.get<K extends DesktopSettingKey>(key: K): DesktopSettingValues[K]
host.settings.set<K extends DesktopSettingKey>(key: K, value: DesktopSettingValues[K]): void
host.settings.subscribe<K extends DesktopSettingKey>(key: K, fn: (value: DesktopSettingValues[K]) => void): () => void
```

```ts
register(ctx) {
  host.settings.set('sessionListDensity', 'detailed')

  // subscribe emits the current value now, then after every native or plugin write.
  const dispose = host.settings.subscribe('backdrop.v1', enabled => { /* … */ })
  // Teardown rule: `host` is a module singleton and cannot tell which plugin
  // subscribed, so YOU retire the listener — otherwise it outlives a disable/reload.
  ctx.onDispose(dispose)
}
```

`chatTextScale` is the user's chat text size (default `110`). It scales the
transcript and composer text (and its line height) through the host's
`--chat-text-scale` CSS variable, so a plugin or theme that wants larger/smaller
reading text sets the same preset the user would pick; pane geometry, row
spacing and chrome stay core-owned. Only the
six presets are accepted: an off-preset number (`112`, `'125'`) throws instead of
being snapped, so a typo can't silently reset the user's size. Like every key
here it is the user's preference, not a plugin override: write it from an
explicit user action in your UI (never at `register`), and read/subscribe to
adapt your own rendering.

```ts
const dispose = host.settings.subscribe('chatTextScale', pct => setMyFontScale(pct / 100))
ctx.onDispose(dispose)
```

Arbitration: the allowlist above is closed. An unknown key or a value outside
the key's type throws **synchronously** (`Unsupported desktop setting: …` /
`Invalid value for desktop setting: …`) and nothing is written — `host.settings`
never touches `localStorage` directly, so it cannot bypass a store's schema or
migration. Feature-detect `host.settings` when supporting older Desktop builds.

Deliberately **not** keys, and why:

| Wanted | Use instead | Why not a raw key |
|--------|-------------|-------------------|
| keybind map (`hermes.desktop.keybinds`) | `KEYBINDS_AREA` contribution | a raw map write rebinds every other plugin's shortcuts; the area merges per plugin and is torn down with it |
| active theme / mode record | `THEMES_AREA` (register a theme; the user selects it) | theme selection is per window/agent and arbitrated by the app, not a flat preference |
| `pluginDecisions` (desktop plugin on/off) | the app's Plugins tab (a read-only view is a separate SDK hook) | a plugin toggling another plugin's enable state is plugins interfering with each other |
| chat / composer width, turn spacing, session-row geometry | nothing yet — these become keys only once they exist as core Appearance preferences (chat width: #55287) | layout is host-owned; a plugin-owned geometry contract would make every theme a layout contract |
| `toolView.technical`, `embed-mode`, `titlebarAppActions`, `translucency.v2`, `user-bubble-transparency.v1`, `hermesDesktop.zoom.*` | follow-up keys after each store is audited | some drive the main process or window chrome; each needs its own guard and ownership review before it becomes plugin-writable |

Migration — `hermes-appearance-hub`, which today does
`localStorage.setItem('hermes.desktop.sessionListDensity', id)` followed by
`window.dispatchEvent(new StorageEvent('storage', …))` to wake the app's store
(`readSimpleKey`/`writeSimpleKey`, `readBoolKey`/`writeBoolKey`):

```ts
// before
localStorage.setItem('hermes.desktop.backdrop.v1', String(on))
window.dispatchEvent(new StorageEvent('storage', { key: 'hermes.desktop.backdrop.v1', newValue: String(on) }))
// after — the store notifies its own subscribers; no synthetic StorageEvent
host.settings.set('backdrop.v1', on)
host.settings.set('sessionListDensity', id)          // was hermes.desktop.sessionListDensity
host.settings.set('tabStripDefault', id)             // was hermes.desktop.tabStripDefault
host.settings.set('reasoning.collapsedByDefault', on) // was hermes.desktop.reasoning.collapsedByDefault
host.settings.set('composerPopout.gesturesEnabled', on)
host.settings.set('intro-splash.v1', mode !== 'off') // replaces clicking #setting-field-appearance.intro-splash
```

Reads become `host.settings.get(key)`; its `MutationObserver` on the Settings
page's intro-splash switch becomes `host.settings.subscribe('intro-splash.v1', fn)`
(disposer → `ctx.onDispose`). `prompt-snippets` reads
`localStorage.getItem('hermes.desktop.keybinds')` to back up its shortcut — that
is the keybind-map row above: contribute the default through `KEYBINDS_AREA` and
keep the user's override in `ctx.storage`, not in the app's map.

### Typed capabilities bridge — `host.skills`, `host.toolsets`, `host.profiles`, `host.pluginDecisions`

```ts
type ProfileScope = undefined | null | string | { connectionId?: null | string; profile?: null | string }

host.skills.list(profile?: ProfileScope): Promise<SkillInfo[]>
host.skills.setEnabled(name: string, enabled: boolean, profile?: ProfileScope): Promise<{ ok: boolean; name: string; enabled: boolean }>
host.toolsets.list(profile?: ProfileScope): Promise<ToolsetInfo[]>
host.toolsets.setEnabled(name: string, enabled: boolean, profile?: ProfileScope): Promise<{ ok: boolean; name: string; enabled: boolean }>
host.profiles.list(scope?: ProfileScope): Promise<{ profiles: ProfileInfo[] }>
host.pluginDecisions: ReadableAtom<Record<string, boolean>>   // get() / subscribe() / listen() — no set()
```

These wrap the **same `api/*` module functions the Capabilities page calls**
(`GET /api/skills`, `PUT /api/skills/toggle`, `GET /api/tools/toolsets`,
`PUT /api/tools/toolsets/<name>`, `GET /api/profiles`) with the page's agent
scoping. Omit `profile` to act on the app-wide active agent; pass a name or a
`{ connectionId, profile }` route to configure another agent without swapping
the foreground one. Nothing new is arbitrated: every call is already reachable
through `host.request` — the value is typing plus agent scoping, so stop
calling `window.hermesDesktop.api` raw.

`host.pluginDecisions` mirrors the app's plugin enable/disable map (plugin id →
`true`/`false`; an absent id means the user never chose and the plugin's own
`defaultEnabled` applies). It is **read-only by design**: a `set()` would let one
plugin flip another plugin's enable state — exactly "plugins messing with each
other's functionality" — and `host` is a module singleton that cannot tell which
plugin is calling to restrict a writer to the caller's own id. The object has no
`set` at runtime, not just in the types, and every value it hands out (`get()`,
`.value`, the argument to `subscribe`/`listen` callbacks) is a **frozen copy** —
assigning into it throws instead of leaking into the map the app reads and
persists. Enabling/disabling plugins stays in the
app's Plugins tab; link to it with `host.navigate('/capabilities?tab=plugins')`.

Teardown: the verbs are discrete user-triggered actions that write the same
backend state the page writes, so nothing is owned afterwards and there is
nothing to tear down. A `subscribe()` on `host.pluginDecisions` returns its
disposer — register it with `ctx.onDispose` so a disabled or reloaded plugin
stops listening.

Migration (better-capabilities):

```ts
// before                                                  // after
desktopApi({ path: '/api/skills' })                        host.skills.list()
desktopApi({ path: '/api/skills/toggle', method: 'PUT',    host.skills.setEnabled(name, enabled)
  body: { name, enabled } })
desktopApi({ path: '/api/tools/toolsets' })                host.toolsets.list()
desktopApi({ path: `/api/tools/toolsets/${name}`,          host.toolsets.setEnabled(name, enabled)
  method: 'PUT', body: { enabled } })
desktopApi({ path: '/api/profiles' })                      host.profiles.list()
JSON.parse(localStorage.getItem(                           host.pluginDecisions.get()
  'hermes.desktop.pluginDecisions.v2'))                    ctx.onDispose(host.pluginDecisions.subscribe(fn))
localStorage.setItem('hermes.desktop.pluginDecisions.v2')  // declined — host.navigate('/capabilities?tab=plugins')
row.querySelector('[data-slot="switch"]').click()          // same: the app's Plugins tab owns the toggle
```

### Your plugin's strings — `ctx.i18n.register` [#plugin-strings]

A plugin ships its own locale bundles and reads them with `usePluginI18n(id)` in
React or `ctx.i18n.t` elsewhere; resolution is the active locale, then your `en`
bundle, then the key. The two shells word some things differently (classic says
Bots, Profiles, Gateways, Cron jobs, Sessions; the redesign says Agents,
Machines, Routines, Chats — see the desktop `DESIGN.md` terminology table). If
your copy uses those nouns, register a `redesign` layer with ONLY the strings
whose words differ; the redesigned shell merges it over your bundles per locale,
classic reads your bundles verbatim, and a locale missing a key falls back to
English in the same shell's wording. Without a layer, a plugin reads the same in
both shells.

```ts
ctx.i18n.register(
  { en: { title: 'Bots', count: n => `${n} bots` }, ja: { title: 'ボット' } },
  { redesign: { en: { title: 'Agents', count: n => `${n} agents` }, ja: { title: 'エージェント' } } }
)
```

`usePluginI18n` re-renders on a shell flip as it does on a locale switch;
`ctx.i18n.t` reads the shell at call time. The Agents plugin (`src/plugins/hermes-bots`,
`redesign-wording.ts`) is the reference consumer.

### Language packs — `host.i18n.registerAppLocale` / `ctx.i18n.registerAppLocale`

`ctx.i18n.register` localizes YOUR plugin's strings. A **language pack** does the
opposite: it adds (or extends) a language for the WHOLE app — every core label,
dialog and tip — so a Polish user sees a Polish desktop. Registration is a
partial catalog merged over the bundled catalog for that id (or English for a
new language); anything the pack leaves out falls back per key, never to a raw
key. The switcher lists the language by its endonym at once (no flags — languages
are not countries), `<html dir>` follows `rtl`, and `display.language` stays
whatever the user chose: registering is not selecting.

```ts
export default {
  id: 'hermes-lang-pl',
  register(ctx) {
    // Attributed to this plugin and dropped on unload/disable.
    ctx.i18n.registerAppLocale('pl', {
      endonym: 'Polski',
      englishName: 'Polish',        // search-only
      rtl: false,
      translations: {
        // Nested like en.ts…
        common: { save: 'Zapisz', cancel: 'Anuluj' },
        // …or flat dotted keys (what a .desktop.yaml pack flattens to).
        'catalog.results': '{0} wyników'
      }
    })
  }
}
```

```ts
host.i18n.registerAppLocale(id, { endonym?, englishName?, rtl?, translations? }): () => void
host.i18n.languageOptions(): LanguageOption[]   // bundled ∪ registered ∪ backend i18n.languages
```

Where English has a **function** entry (``results: n => `${n} results` ``), a pack
gives a plain string with POSITIONAL placeholders — `{0}`, `{1}` in argument
order — and the merge wraps it into the same call shape. The full key set is
published in `locales/_keys.desktop.json` (regenerate with `pnpm run i18n:keys`
in `apps/desktop` and commit it; CI pins the file to `en.ts`), which is what `hermes plugins
validate` checks a pack's `<lang>.desktop.yaml` against.

`host.i18n.registerAppLocale` is the same call for code with no `ctx` in reach;
it returns the disposer — hand it to `ctx.onDispose`. Prefer the `ctx` form.

A pack that also ships core (Python) and TUI strings needs **no desktop code**
at all: declare `provides_locales: [pl]` in `plugin.yaml` with
`locales/pl.yaml`, `pl.tui.yaml`, `pl.desktop.yaml`, and the gateway serves the
desktop file over `i18n.catalog {lang, surface: 'desktop'}`; the app pulls it
into the same registry (source `backend`) when `display.language` names it and
re-pulls on an agent switch.

## Data layer — React Query + nanostores

Plugins share the app's single `QueryClient`, so plugin queries cache, dedupe,
poll, and invalidate exactly like core screens — never hand-roll a fetch loop.

```javascript
import { useQuery, useMutation, useQueryClient, atom, computed, useValue } from '@hermes/plugin-sdk'

function MyPanel() {
  const { data, isLoading } = useQuery({
    queryKey: ['my-plugin', 'items'],
    queryFn: () => host.request('my.list', {})
  })
  // …
}
```

For state shared between a trigger and its panel (or a poll loop), use `atom` /
`computed` — the same primitive `host.state` uses. Subscribe in the leaf that
renders the value with `useValue`. To invalidate a query from **outside** React
(e.g. a `ctx.socket` frame arriving), import the shared `queryClient`:

```javascript
import { queryClient } from '@hermes/plugin-sdk'

ctx.socket('/events', () => {
  queryClient.invalidateQueries({ queryKey: ['my-plugin', 'items'] })
})
```

## The UI kit and theming

Import the app's real components directly so your UI is native by default:

> `Button`, `Input`, `Textarea`, `Select*`, `Switch`, `Checkbox`,
> `SegmentedControl`, `Tabs*`, `Dialog*`, `ConfirmDialog`, `DropdownMenu*`,
> `ContextMenu*`, `Popover*`, `Tip`/`Tooltip*`, `Badge`, `Kbd`/`KbdGroup`,
> `SearchField`, `ScrollArea`, `Separator`, `Skeleton`, `GlyphSpinner`, `Loader`,
> `EmptyState`, `ErrorState`, `CopyButton`, `StatusDot`, `LogView`, `Codicon`,
> `DecodeText`.

`DecodeText`'s `loop` is opt-in as of this change — it decodes once and holds by default, so pass `loop` explicitly on progress surfaces that should keep scrambling.

Plus helpers: `cn` (class merge), `icons.*` (the app's lucide set), `haptic`,
`profileColor` / `profileColorSoft` (deterministic identity colors), the time
formatters `relativeTime` / `fmtDateTime` / `fmtDayTime` / `coarseElapsed`,
`useI18n` (localized copy — your plugin stays translatable), and
`evaluateRuntimeReadiness`.

**Style with theme variables, never hardcoded colors.** Panes already sit on the
app's editor background — leave the background alone and use vars for everything
else: `var(--ui-text-secondary)`, `var(--ui-text-tertiary)`,
`var(--ui-text-quaternary)`, `var(--ui-stroke-secondary)`, `var(--ui-accent)`.
For canvas drawing, resolve them once with
`getComputedStyle(canvas).getPropertyValue('--ui-accent')`. This is what makes a
plugin reskin automatically with every theme.

## A backend for your plugin

If your plugin needs server-side work, ship a Python `plugin_api.py` and reach it
through `ctx.rest` / `ctx.socket` — a namespace scoped to your plugin **by
construction**.

### One package, both SDKs [#one-package-both-sdks]

A feature that needs a desktop UI **and** agent-side code (a Python plugin, its
backend routes, skills) doesn't have to ship as two co-dependent installs. Put a
`desktop/plugin.js` inside the agent package. When the package lands in any
local `plugins/` root (default home or an agent), the Electron main process
copies that half into `$HERMES_HOME/desktop-plugins/<id>/` beside a
`.hermes-package.json` marker, and the renderer loads it through the exact same
pipeline as the standalone disk door (hot reload included):

```
~/.hermes/plugins/<id>/           # ONE installable folder
├── plugin.yaml                   # the agent half: tools, hooks, commands
├── skills/…
├── dashboard/
│   ├── manifest.json             # { "name": "<id>", "api": "plugin_api.py" }
│   └── plugin_api.py             # backend routes → /api/plugins/<id>/
└── desktop/
    └── plugin.js                 # the desktop half: panes, commands, ctx.rest
```

The `desktop/plugin.js` half is an ordinary disk plugin — same contract, same
imports, same `ctx.rest('/…')` reaching the `plugin_api.py` sitting beside it.
A `plugin.js` at the package root works too, as it does for a standalone
install: the root `plugin.js` wins over `desktop/plugin.js`, and the whole
package folder is copied as the desktop half (without `.git` and
`__pycache__`). It must hold no symlinks and stay under 64 MB, or nothing is
copied.
Installing, sharing, or removing the feature is one folder: the app-root copy
is refreshed when the source `plugin.js` changes (`hermes plugins update`, or
**Rescan**) and removed when the package folder disappears. The copy is what
makes the desktop half **app-level**: it exists once, however many agents
carry the package, and it never appears or disappears when the user switches
the Capabilities agent selector. The renderer never scans `plugins/` itself.
The marker records the package name and its origin (catalog sidecar or git
remote), which is what the **Install here** button on the Plugins page uses to
install the agent half into another agent's home. The copy is staged beside the
target and renamed into place, so an interrupted copy (a transient file lock, a
crash mid-copy) never leaves a half-written folder behind; a leftover
`desktop-plugins/<id>/` that has no marker and no `plugin.js` is treated as
such damage and replaced on the next **Rescan**, while a marker-less folder
that *does* hold a `plugin.js` is a standalone plugin you installed by hand and
is never overwritten.

#### Developing a unified package

The app loads the **copy** in `desktop-plugins/<id>/`, not your package. The copy
of an installed package (catalog, Git URL, `file://` path) is replaced when a
file of its desktop half differs from it, or its `plugin.yaml` version changed.
The app looks when the package's `plugin.js` or manifest is replaced (an open
window follows within about ten seconds, and waits for unsent text), when it
connects, and on **Rescan** in **Capabilities → Plugins**. Files your plugin
saves in that folder stay only until the copy is replaced, so keep data that
must survive an update elsewhere. To see each save at once, develop from a
checkout linked into `plugins/` instead:

```bash
ln -s ~/src/my-plugin ~/.hermes/plugins/my-plugin
```

A linked package's copy is marked `"linked": true`. The app watches the
checkout's `desktop/plugin.js`; every save re-syncs the copy (by content, not
mtime, so `git stash pop` counts) and hot-reloads the plugin. Catalog and Git
installs compare the whole half the same way whenever a pass runs; only the
live file watch stays linked-only.

`hermes plugins doctor <path-or-id>` warns when the copy differs from your
source and names the copy it found:

```text
WARN: Desktop runs a stale copy of desktop/plugin.js (~/.hermes/desktop-plugins/my-plugin);
your edits are not loaded. Refresh it with Capabilities → Plugins → Rescan …
```

Two enable switches still apply, on purpose, and both default to **off**: the
desktop half ships opt-in — it inventories in **Capabilities → Plugins** but stays
disabled until the user toggles it — matching the Python half's
`plugins.enabled` gate in `config.yaml` (the security boundary below). Dropping
a package into `~/.hermes/plugins` is inert on every surface until the user
says otherwise. The desktop half degrades gracefully when the backend half is
off — `ctx.rest` returns errors, not crashes.

:::note
The copy is local to the machine the desktop app runs on. Against a remote
backend, the remote box's `~/.hermes/plugins` is not reachable as a filesystem —
only locally installed packages contribute a desktop half this way. For a
remote backend the install dialog clones the desktop half separately into
`desktop-plugins/`, the same as a desktop-only repo. A package whose agent half
was installed on the remote host without that clone shows its Desktop half as
**unavailable (remote backend)** on the Plugins page — not as a pending copy —
and the tooltip points at **Install from Git** with the Desktop target checked.
Once cloned, that half follows the agent it was installed for: when the plugin is
updated on the other machine, the app moves its copy to the same commit on connect,
hourly, or right after an update made in the app.
:::

### Distributing with an install link [#install-link]

Ship your plugin repo (agent half, desktop half, or both) and link to it with
the `hermes://` scheme — a plain anchor on your website or README:

```html
<a href="hermes://plugin/install?repo=owner/repo&enable=1">Install in Hermes</a>
```

The user gets a confirmation dialog (repo id, source links, a probe of what
the repo ships) and picks components before anything is installed — deep links
never auto-install. `force=1` replaces an existing install; dev builds use
`hermes-dev://`. Full link reference:
[One-click install links](../user-guide/features/plugins.md#one-click-install-links-desktop).

### The Python side

Desktop plugins reuse the dashboard plugin backend mount. Put the backend in a
`dashboard/` subfolder of a regular Hermes plugin and declare it in a
`manifest.json`:

```
~/.hermes/plugins/<id>/
└── dashboard/
    ├── manifest.json      # { "name": "<id>", "api": "plugin_api.py" }
    └── plugin_api.py      # exports `router = APIRouter()`
```

```python
# plugin_api.py
from fastapi import APIRouter

router = APIRouter()

@router.get("/board")
async def board():
    return {"items": ["one", "two", "three"]}

@router.post("/action")
async def action(body: dict):
    return {"ok": True, "received": body}
```

Routes mount under `/api/plugins/<id>/` (`GET /api/plugins/<id>/board`, …).
Backend code runs inside the gateway process, so it can import from the
hermes-agent codebase directly (`persistence_assembly`, `hermes_cli.config`, …). See
[Extending the Dashboard → Backend API routes](../user-guide/features/extending-the-dashboard.md#backend-api-routes)
for the full backend reference — the mount is identical.

:::caution[The Python backend is gated separately]
Enabling a plugin in the desktop **Capabilities → Plugins** panel is a renderer-side
choice; it does **not** import Python. A user plugin's `plugin_api.py` is
imported only when the plugin is in the `plugins.enabled` allow-list in
`config.yaml` (and not in `plugins.disabled`). Project plugins (`./.hermes/`)
never auto-import Python. This is a security boundary, not an oversight
(GHSA-mcfc-hp25-cjv7).
:::

#### Answering your Python half — `ctx.onRequest` [#plugin-requests]

A plugin TOOL sometimes needs its desktop half to act and report back (drive an
embedded editor, read a pane the plugin draws). The Python half calls
`ctx.request_client(session_id, name, payload, timeout=60)` (see [Asking your desktop half](./plugins/index.md#asking-your-desktop-half)), a legacy call the Python SDK
[does not cover yet](./plugins/sdk-guide.md#outside-the-current-sdk); the backend
asks the windows viewing that chat **one at a time** with a `plugin.request`
for **your** plugin, and each routes it to the handler you registered:

```javascript
register(ctx) {
  if (typeof ctx.onRequest !== 'function') return // older host
  ctx.onRequest('canvas.run', async request => {
    // request: { payload, sessionId, windowShowsSession, windowServesProfile, signal, decline }
    if (!request.windowShowsSession) return request.decline()
    return await runOnMyCanvas(request.payload, request.signal) // JSON → the Python call's return value
  })
}
```

- Only your own Python half reaches your handlers: the backend stamps the
  sender's plugin id and the app looks handlers up under the id it loaded you
  with.
- The returned (or resolved) value must be JSON-encodable; it is what
  `request_client` returns. A throw answers the call with
  `PluginClientRequestError(reason="failed")` carrying the message.
- One call runs your handler in at most one window: a window that returns
  `request.decline()` (or has no handler for the name: the desktop half is off
  there) passes it to the next. A terminal running `hermes chat` always
  declines. Once every window declined, the Python side gets
  `reason="unanswered"` at once instead of waiting out its deadline. A window
  that disconnects AFTER receiving the request may still be running it, so the
  call is not passed on: it ends `reason="unanswered"`.
- `windowServesProfile` is true when the chat belongs to the (connection,
  profile) your `ctx.rest` calls go to, the agent of the chat in front;
  `windowShowsSession` is true only when it does AND this window shows the chat. Decline a request whose
  `windowServesProfile` is false, so a background profile's chat never acts on
  the foreground profile's data.
- `signal` aborts when the Python side stops waiting (the turn was stopped or
  the deadline passed), or when another agent's chat comes to the front or this
  window switches to another profile or gateway (`ctx.rest` would then reach the
  new one). Its answer is never sent, even when the handler ignores the signal: the
  Python side gets `reason="unanswered"` at once and no other window runs it. Stop
  the work and check `signal.aborted` before each `ctx.rest` write.
- No answer at all (no window attached, every one declined, the turn stopped,
  the deadline passed) is `reason="unanswered"` on the Python side. The request
  is never replayed to a window that reconnects.

#### Pushing events to your desktop half

Your backend runs inside the gateway process, so it can push an update to your
own desktop half over the app's global event stream — the same stream
`host.onEvent` subscribes to. A Python SDK plugin calls
[`services.events.emit("feed.updated", {"count": 3})`](./plugins/sdk/services.md#event-service-emit); start with
the [Python SDK guide](./plugins/sdk-guide.md). Legacy plugins call:

```python
from hermes_cli.plugin_events import broadcast_plugin_event

broadcast_plugin_event("rss-reader", "feed.updated", {"count": 3})
# → event "plugin.rss-reader.feed.updated" reaches every connected desktop client
```

```javascript
// register(ctx): the subscription is retired with the plugin
host.onEvent('plugin.rss-reader.feed.updated', ({ payload }) => refreshFeeds(payload))
```

`broadcast_plugin_event(plugin_id, event, payload=None)`: the wire name is
always `plugin.<plugin_id>.<event>`. `plugin_id` is your catalog name
(`[a-z0-9_-]{1,64}`, no dots — it is the namespace and can't spell another
plugin's); `event` is the BARE dotted name (`"feed.updated"`, not
`"plugin.rss-reader.feed.updated"`), segments of `[A-Za-z0-9_-]`, so `""`,
`"../x"` or `"a..b"` raise `ValueError` instead of stranding the desktop half
on a name nobody emits. `payload` is a JSON dict (or omitted → `{}`), delivered
as the event's `payload`; the frame carries `session_id: ""` like every global
event. Delivery is fire-and-forget (a wedged client is skipped, never stalling
your handler). Where it lands depends on the process the call runs in:

| Caller runs in | Reaches |
|---|---|
| the process Desktop is connected to — the host gateway a local Desktop attaches to, or a remote `hermes serve`: `plugin_api.py` routers, plugin slash commands, tools and hooks in the agent turn | every Desktop window connected to that process |
| the `dashboard.turn_isolation` compute-host child (tools/hooks of an isolated turn) | relayed over the host pipe to its parent process, then every connected window |
| the stdio TUI (`hermes` in a terminal) | that terminal's client |
| `hermes chat`, cron, `hermes plugins validate`, or a gateway with no Desktop window connected | nobody — no Desktop client is attached to that process; the call is a logged no-op |

Use this instead of importing `tui_gateway.server` internals; for plugin-scoped frames
with a payload tailored per connection, `ctx.socket('/events')` remains the
richer door.

Migration (rss-reader): drop the `~/.hermes/rss-reader/commands.jsonl` queue,
`GET /commands` and the 3 s `ctx.rest('/commands')` poll — the Python side
calls `broadcast_plugin_event('rss-reader', 'feed.updated', payload)` where it
used to enqueue, and the desktop side replaces the timer with
`host.onEvent('plugin.rss-reader.feed.updated', fn)` inside `register(ctx)`.

### Calling it from the plugin

```javascript
register(ctx) {
  // REST — namespace-relative path.
  const load = () => ctx.rest('/board')                 // GET /api/plugins/<id>/board
  const act  = () => ctx.rest('/action', { method: 'POST', body: { go: true } })

  // Live twin — a WebSocket to your own namespace.
  const stop = ctx.socket('/events', frame => {
    queryClient.invalidateQueries({ queryKey: [ctx.source, 'board'] })
  })
}
```

`ctx.rest` is agent-aware and rejects path traversal (`..`) so you can never
address another plugin's API or a core route through it. `PluginRestOptions` is
`{ method?, body?, upload?: { filename, contentType?, bytes }, timeoutMs? }`.

`ctx.socket` auto-reconnects with backoff until disposed. **It resolves to a no-op
on OAuth remotes** (single-use WS tickets are core-managed) — treat the socket as
an accelerator over polling, never a replacement. Every consumer needs a polling
fallback anyway, since any socket can drop.

How it authenticates depends on the backend: a token-mode remote gets the same
`?token=` query credential the app's own sockets use; a **local machine** (no
static token) authenticates with the native grant your `ctx.rest` calls carry.
Desktop's main process mints it for the active agent and attaches it as a
header to that one dial, so it never appears in a URL your code sees. The grant
is bound to your plugin's namespace and that agent; the gateway refuses the
upgrade if the plugin is disabled for that agent (the launch agent's setting
does not apply). A secondary agent's plugin that runs in its plugin host gets
HTTP 501 instead, because the host does not carry websockets yet.

When the socket gives up (your polling fallback is then the only feed):

- **Keeps retrying**, with jittered backoff capped at 30 s, while Desktop can't
  resolve the gateway connection or mint the grant yet, or dials fail to open.
  The client can't tell a refused upgrade from a gateway that is restarting,
  draining or being re-ensured, so the socket keeps retrying through a restart
  of any length and reconnects once the gateway answers again.
- **Stops after 5 in a row** of refusals that don't clear by themselves: Desktop
  refusing to mint the grant for a permission reason (an unsafe gateway control
  path or agent home), or your backend accepting the socket and closing it at
  once. A socket that stays open resets the count.
- **Starts again** when the active connection or agent changes, with a fresh
  count, or when the view remounts. An agent switch also moves a live socket:
  Desktop closes the one bound to the old agent, drops a grant still being
  minted for it, and dials for the new agent.

For gateway-wide data (not your own namespace), use `host.request` (JSON-RPC) and
`host.onEvent` (the gateway event stream) instead.

## Settings, enable state, and storage

Every plugin — enabled or not — inventories in **Capabilities → Plugins**, where the
user toggles it live (no app restart), reveals its folder, or rescans. A plugin's
own preferences belong in **Settings → Plugins**
([plugin settings pages](#plugin-settings-pages)). The user's
choice is remembered:

- No choice yet → the plugin's own `defaultEnabled` (default `true`). Set
  `defaultEnabled: false` to ship an opt-in plugin that stays dark until the user
  flips it on.
- Explicit choice → persisted and honored across restarts. A disabled plugin
  stays disabled — don't fight it; the user turned you off.

Persist your own state with `ctx.storage`, namespaced to your plugin
(`hermes.plugin.<id>.*`) so plugins can't read or clobber each other:

```javascript
ctx.storage.set('lastTab', 'board')
const tab = ctx.storage.get('lastTab', 'summary')
ctx.storage.remove('lastTab')
```

For files (a vault, a notes folder, exports) use [`ctx.files`](#plugin-files):
your own data folder plus folders the user grants you.

## Bundled plugins

A plugin can ship in-tree at `apps/desktop/src/plugins/<id>/plugin.tsx` (default
export a `HermesPlugin`). It's discovered by `discoverBundledPlugins()` at boot —
no import, no registry edit — and shares the exact inventory + live
enable/disable contract as a disk plugin. The two differences:

1. It goes through the app's Vite build, so you can write **real JSX** and import
   the SDK by its `@hermes/plugin-sdk` alias.
2. It's still lint-fenced to `@hermes/plugin-sdk` + `react` only — no `@/…` app
   internals.

No desktop plugins ship in the core tree today; the shipped app stays uncluttered
and demos live in the
[`hermes-example-plugins`](https://github.com/NousResearch/hermes-example-plugins)
companion repo.

## Security model

A loaded plugin is evaluated as ESM in the renderer realm with **full app
authority** — the React singleton, the whole SDK (`host.request` gateway RPC,
`ctx.rest`, storage, `navigate`) and the `window.hermesDesktop` native bridge
(files, git, terminal, installs). The isolation the loader provides is **error
isolation only**: a plugin can't crash the app (contributions are error-bounded,
listeners isolated, a throwing `register()` is rolled back and reported on the
plugin's row), but it can do anything the app can. Plugin storage namespaces
are a convention, not a wall.

This is acceptable for **local** sources — a disk file can already run code on
your machine — which is why the disk door only loads local files you (or your
agent) wrote. For [catalog](../user-guide/features/plugin-catalog.md#trust-model)
installs the trust comes from admission — a human reviewed the exact pinned
commit — backed by two tripwires: the `desktop surface` lint at admission and
the loader's import allowlist (`@hermes/plugin-sdk` and `react*` only; a static
or dynamic `import` of anything else, including `https:` URLs, fails the load).
Neither is a sandbox. Doors that touch user data outside the app are gated
on top of that: `ctx.preview.executeJavaScript` needs a declared capability
and the user's per-origin consent ([Preview page scripts](#preview-page-scripts)).
File access follows the same rule: a catalog plugin
should read and write through [`ctx.files`](#plugin-files), not the raw
`window.hermesDesktop` file bridge. `ctx.files` is enforced in the main
process, so a plugin that uses it (or untrusted text it handles, such as a
note name from the model) cannot leave the folders the user granted; the raw
bridge has no such limit, which is why catalog review asks for `ctx.files`. A future remote-source door will need a real boundary
(iframe/worker + CSP + capability gating) before it can land; do not treat this
pipeline as a trust boundary.

## Pitfalls

- **JSX won't parse in a disk plugin.** The file loads uncompiled — use `jsx()` /
  `jsxs()` (or `React.createElement`), not JSX syntax. (Bundled plugins are built,
  so JSX is fine there.)
- **Only three specifiers resolve:** `@hermes/plugin-sdk`, `react`,
  `react/jsx-runtime`. Any other import surfaces an up-front load error.
- **Never hardcode colors** (`#000`, `black`, `rgb(...)`). Leave the background
  alone; use theme variables (`var(--ui-*)`) for everything.
- **Reference only what you imported.** A component you forgot to import (e.g.
  `StatusDot`) is a `ReferenceError` at render — double-check every identifier in
  your `jsx()` calls appears in the import line.
- **Read state imperatively in handlers** (`$atom.get()`), never from a render
  closure — rapid events will otherwise see stale values. Subscribe (`useValue`)
  only in the leaf that renders the value.
- **Canvas panes must track their container** with a `ResizeObserver` and resize
  the canvas (width/height attributes, not just CSS) — panes resize constantly.
- **Don't poll faster than a few seconds** with `host.request`; prefer
  `host.onEvent` / `ctx.socket` and let React Query dedupe.
- **Bare globals are not tracked.** `window.setInterval`, `window.addEventListener`,
  a `<style>` you append — the host never sees them, so they survive disable and
  every hot-reload (ES modules can't be unloaded; a hot-edit loop stacks live
  copies). Use `ctx.setTimeout` / `ctx.setInterval` / `ctx.addEventListener`, and
  wire anything else to `ctx.onDispose`. Module-scope state is yours to reset.
- **Module evaluation has a 10 s deadline.** A top-level `await` that never
  settles (waiting for a gateway that isn't up) fails the load as `import timed
  out` instead of stalling the plugin scan; do the waiting inside `register()`.
- **One id, one file.** Two folders exporting the same `id` (a standalone install
  beside a unified-package copy) load first-wins in folder-name order; the later
  one shows `duplicate id` on its own row in Capabilities ▸ Plugins.
- **`ctx.socket` is a no-op on OAuth remotes.** Always have a polling fallback.

## Reference

### SDK exports at a glance

| Category | Exports |
|----------|---------|
| Host | `host` (`.state.*`, `.settings`, `.notify`, `.notifyError`, `.navigate`, `.onEvent`, `.logs`, `.status`, `.restartGateway`, `.request`, `.composer`, `.spellcheck`, `.sessions`, `.skills`, `.toolsets`, `.profiles`, `.pluginDecisions`) |
| Plugin contract | `HermesPlugin`, `PluginContext`, `PluginContribution`, `PluginStorage`, `PluginFiles`, `PluginFolder`, `PluginFileEntry`, `PluginFilesResult`, `PluginOs`, `PluginPet`, `PetSayOptions`, `PetMessageTone`, `PluginAppActionId`, `PluginAppActionInfo`, `PluginRunActionResult`, `PLUGIN_APP_ACTIONS`, `PluginRestOptions`, `PluginNativeNotificationInput`, `PluginNotificationAction`, `HermesOpenTarget`, `Contribution` |
| Area constants | `PANES_AREA`, `ROUTES_AREA`, `SIDEBAR_NAV_AREA`, `STATUSBAR_AREAS`, `TITLEBAR_AREAS`, `WORKSPACE_PAGE_HEADER_AREA`, `PALETTE_AREA`, `KEYBINDS_AREA`, `THEMES_AREA`, `COMPOSER_AREAS`, `MODEL_MENU_ROW_AREA`, `KANBAN_CARD_AREAS`, `SESSION_ROW_AREAS`, `SIDEBAR_NAV_PREFS_AREA`, `APPEARANCE_AREAS`, `SETTINGS_PLUGINS_AREA` |
| Area payloads | `PluginSettingsPage`, `PluginSettingsSubpage` (+ `pluginSettingsHref`), `RouteContribution`, `SidebarNavContribution`, `StatusbarItem`, `TitlebarTool`, `PaletteContribution`, `KeybindContribution`, `ComposerMiddleware`, `ComposerAttachmentProvider`, `ComposerContextMenuProvider` (+ `ComposerContextMenuItem`, `ComposerContextMenuContext`, `ComposerContextMenuAction`), `SessionRowSlotContribution`, `KanbanCardBadgeContribution` (+ `KanbanCard`, `KanbanCardBoard`, `KanbanCardBadge`, `KanbanCardBadgeTone`, `KANBAN_CARD_BADGE_HUES`, `KANBAN_CARD_BADGE_LIMITS`), `SidebarNavPrefsContribution` |
| React / state | `useValue`, `atom`, `computed`, `useQuery`, `useMutation`, `useQueryClient`, `queryClient`, `Contribute`, `WorkspacePageHeaderControl` |
| Theming | `useTheme`, `requestTheme`, `setAccentOverride`, `$accentOverride`, `retintTheme`, `themeHue`, `DesktopTheme`, `DesktopThemeColors`, plus OKLCH math (`hexToOklch`, `oklchToHex`, `oklchToSrgb255`, `mixOklab`, `maxChroma`, `hueDelta`, `normalizeHex`) and sRGB measures (`contrastRatio` — `number | null`, null for unparseable input — `readableOn`) |
| UI kit | `Button`, `Input`, `Textarea`, `Select*`, `Switch`, `Checkbox`, `SegmentedControl`, `Tabs*`, `Dialog*`, `ConfirmDialog`, `DropdownMenu*`, `ContextMenu*`, `Popover*`, `Tip`/`Tooltip*`, `Badge`, `Kbd`/`KbdGroup`, `SearchField`, `ScrollArea`, `Separator`, `Skeleton`, `GlyphSpinner`, `Loader`, `EmptyState`, `ErrorState`, `CopyButton`, `StatusDot`, `LogView`, `Codicon`, `DecodeText`, `SandboxedFrame` |
| Helpers | `cn`, `icons`, `haptic`, `useActiveComposerClaim` (with the `ComposerFeature` / `ComposerInsertMode` types), `useSurfaceDictation`, `DictationStrip`, `OVERLAY_SURFACE_SELECTOR`, `isEditableTarget`, `isImeComposing`, `useI18n` (strings plus language-config `isLoadingConfig` / `configLoadError`), `useI18nConfigStatus` (just those two status fields), `profileColor`, `profileColorSoft`, `relativeTime`, `fmtDateTime`, `fmtDayTime`, `coarseElapsed`, `evaluateRuntimeReadiness`, `catalogProviderMatches`, `PROFILE_ID_ARG_RE` (the profile-id grammar) |

The canonical, always-current export list is `apps/desktop/src/sdk/index.ts`.

### Agents: the `hermes-desktop-plugins` skill

When an agent writes a desktop plugin, it should load the bundled
**`hermes-desktop-plugins`** skill — it carries the same contract as this page in
agent-facing form, with a ready-to-copy `templates/plugin.js`. This page is the
human/developer reference; the skill is the working checklist.

## Troubleshooting

**My plugin doesn't appear.** Confirm the file is at
`$HERMES_HOME/desktop-plugins/<id>/plugin.js` and the folder name matches the
export `id`. Run ⌘K → **Reload desktop plugins**. Check the app for an error
toast naming the failure, and tail `hermes logs gui -f`.

**"unsupported import" on load.** A disk plugin may only import
`@hermes/plugin-sdk`, `react`, and `react/jsx-runtime`. Remove any other import.

**A `jsx` element renders nothing / throws `ReferenceError`.** An identifier used
in a `jsx()` call isn't imported. Add it to the import line.

**`ctx.rest` returns 404.** The backend isn't mounted: confirm
`~/.hermes/plugins/<id>/dashboard/manifest.json` has `"api": "plugin_api.py"`,
that the plugin is in `plugins.enabled` in `config.yaml`, and restart the gateway
(backend routes mount at startup). Tail `~/.hermes/logs/errors.log` for
`Failed to load plugin <id> API routes`.

**`ctx.socket` never fires.** On an OAuth remote it's a no-op by design — use your
polling fallback. Otherwise verify the backend exposes the matching
`@router.websocket(...)` route under its namespace.

**Colors look wrong after a theme switch.** You hardcoded a color. Replace it with
a `var(--ui-*)` theme variable.
