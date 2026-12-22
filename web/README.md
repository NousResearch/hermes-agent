# Hermes Agent — Web UI

Browser-based dashboard for managing Hermes Agent configuration, API keys, and monitoring active sessions.

## Stack

- **Vite** + **React 19** + **TypeScript**
- **Tailwind CSS v4** with custom dark theme
- **shadcn/ui**-style components (hand-rolled, no CLI dependency)

## Development

```bash
# Pick a session token both processes share (no page carries it)
export HERMES_DASHBOARD_SESSION_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"

# Start the backend API server
cd ../
python -m hermes_cli.main web --no-open

# In another terminal (with the same HERMES_DASHBOARD_SESSION_TOKEN), start the Vite dev server
cd web/
pnpm install
pnpm run dev
```

The Vite dev server prints a one-use sign-in link (`http://localhost:5173/__hermes/dev-launch#ticket=…`) to its terminal. Open it within 60 seconds: it signs that tab in (the token goes to the tab's sessionStorage, never into a page or URL) and opens the live-reload UI. Reloads keep the sign-in. The link works once; restart the dev server (`r` + Enter) for a new one. Run `pnpm run dev` in a terminal: with piped output it prints no link. Only a loopback connection can exchange the link, even when the dev server listens on every interface (`--host`): the exchange answers with the backend token over plain HTTP. The check applies to the dev server's immediate TCP peer, so do not expose the dev server through a local reverse proxy or tunnel: every request through one arrives from loopback. Give the dev server the plain token value: with a `file:<path>` value it refuses to start, because it serves files from disk and a token file under one of its directories would be readable without a ticket.

`hermes dashboard` on port 9119 serves the **built** bundle from `hermes_cli/web_dist/`, not the Vite dev server — changes in `web/src/` will not appear there until you run `pnpm run build` and restart the dashboard (or use `web --no-open` + Vite as above).

The Vite dev server proxies `/api` and `/dashboard-plugins` to `http://127.0.0.1:9119` (the FastAPI backend).

## Build

```bash
pnpm run build
```

This outputs to `../hermes_cli/web_dist/`, which the FastAPI server serves as a static SPA. The built assets are included in the Python package via `pyproject.toml` package-data.

## Structure

```
src/
├── components/              # Shared UI components used across pages
│   ├── AuthWidget           # OAuth "logged in as" sidebar affordance
│   ├── AutoField             # Dynamic form field renderer (select/switch/input)
│   ├── AutomationBlueprints  # Automation blueprint browser and launcher
│   ├── ChatSessionList       # Conversation switcher for the Chat tab
│   ├── ChatSidebar           # Structured-events panel next to the terminal
│   ├── ConfirmDialog         # Reusable confirm/cancel dialog with optional destructive styling
│   ├── DeleteConfirmDialog   # ConfirmDialog wrapper preset to destructive with i18n delete/cancel labels
│   ├── HermesConsoleModal    # xterm-based modal streaming live agent execution output, scoped to the active profile
│   ├── LanguageSwitcher      # Locale selector dropdown
│   ├── Markdown              # Lightweight LLM output renderer
│   ├── ModelInfoCard         # Model capability and metadata card
│   ├── ModelPickerDialog     # Fuzzy model search and selection dialog
│   ├── ModelReloadConfirm    # Confirm dialog before a full-page reload to apply a model switch
│   ├── OAuthLoginModal       # OAuth device-flow login modal
│   ├── OAuthProvidersCard    # OAuth provider status and management
│   ├── PlatformsCard         # Connected platform status card with connectivity badges
│   ├── ProfileScopeBanner    # Amber banner shown when a non-default management profile is active
│   ├── ProfileSwitcher       # Management profile selector
│   ├── ReasoningPicker       # Model reasoning effort selector
│   ├── ScheduleBuilder       # Cron schedule builder UI
│   ├── SidebarFooter         # Sidebar bottom status and version info
│   ├── SidebarStatusStrip    # Agent status strip in sidebar
│   ├── SkillEditorDialog     # Skill create and edit dialog
│   ├── SlashPopover          # Slash command autocomplete popover
│   ├── ThemeSwitcher         # Theme and font override picker
│   └── ToolsetConfigDrawer   # Toolset enable/disable configuration drawer
├── contexts/                # React contexts and their hooks
│   ├── PageHeaderProvider    # Page title injection into the app shell header
│   ├── page-header-context.ts # React context definition for page title, after-title node, and end slot
│   ├── usePageHeader.ts      # Hook to consume PageHeaderContext, throws if used outside PageHeaderProvider
│   ├── ProfileProvider       # Active management profile scope
│   ├── profile-context.ts    # React context for active/current management profile and known profile list
│   ├── useProfileScope.ts    # Hook to consume ProfileContext
│   ├── SystemActions         # Global system action dispatch and toast feedback
│   ├── system-actions-context.ts # React context for running/tracking system actions (restart, update)
│   └── useSystemActions.ts   # Hook to consume SystemActionsContext, throws if used outside SystemActionsProvider
├── hooks/                   # Standalone React hooks
│   ├── useModalBehavior     # Escape-key and focus trap for modals
│   └── useSidebarStatus     # Polling hook for agent status strip
├── i18n/                    # Internationalisation — 16 locales
│   ├── types.ts             # Translations interface and Locale union type
│   ├── context.tsx          # I18nProvider and useI18n hook
│   ├── index.ts             # Barrel export: I18nProvider, useI18n, LOCALE_META, Locale, Translations
│   └── *.ts                 # Per-locale translation maps (af, de, en, es, fr, ga, hu, it, ja, ko, pt, ru, tr, uk, zh, zh-hant)
├── lib/                     # Pure utilities and API layer
│   ├── api.ts                # Typed fetch wrappers for all backend endpoints
│   ├── chat-activation.ts    # Sticky latch delaying chat PTY connect until the chat tab has actually been active
│   ├── chat-title.ts         # Normalizes/extracts session title from raw session-info payload
│   ├── chatImagePaste.ts     # Clipboard image upload helpers — MIME/extension mapping and size cap for chat paste
│   ├── clipboard.ts          # copyTextToClipboard() with secure-context Clipboard API + fallback path
│   ├── cron-job.ts           # Cron job form state types and mutation payload helpers
│   ├── dashboard-flags.ts    # Reads server-injected window flags (e.g. embedded TUI chat availability)
│   ├── format.ts             # formatTokenCount() — human-readable token counts (1M, 128K, etc.)
│   ├── fuzzy.ts              # Subsequence scorer for picker filtering
│   ├── gatewayClient.ts      # WebSocket client for tui_gateway JSON-RPC
│   ├── mcp-dashboard-oauth.ts # Drives an MCP server's OAuth flow (start, poll status, open auth URL) from the dashboard
│   ├── mcp-server-create.ts  # McpServerDraft type/helpers for the add-MCP-server form
│   ├── nested.ts             # getNestedValue/setNestedValue — dot-path access on nested config objects
│   ├── pty-mobile-input.ts   # Mobile IME line-replacement handling for terminal input
│   ├── pty-reconnect.ts      # PTY connection state machine and reconnect throttling for the chat terminal
│   ├── reasoning-effort.ts   # Reasoning-effort normalisation helpers
│   ├── resolve-page-title.ts # Maps route paths to i18n nav translation keys for the page header title
│   ├── schedule.ts           # Cron schedule builder helpers
│   ├── session-import.ts     # Normalizes/validates imported session data shape
│   ├── session-refresh.ts    # Decides whether to silently re-fetch the sessions list after a cross-process poll
│   ├── slashExec.ts          # Slash-command execution pipeline for web chat (mirrors TUI's createSlashHandler)
│   └── utils.ts              # cn() and themedBody helpers for Tailwind
├── pages/                   # Route-level page components
│   ├── AnalyticsPage        # Usage analytics and token stats
│   ├── ChannelsPage         # Notification channel management
│   ├── ChatPage             # Embedded hermes --tui terminal
│   ├── ConfigPage           # Dynamic config editor (reads schema from backend)
│   ├── CronPage             # Scheduled job management
│   ├── DocsPage             # Documentation viewer
│   ├── EnvPage              # API key management with save/clear
│   ├── FilesPage            # Working directory file browser
│   ├── LogsPage             # Agent log viewer
│   ├── McpPage              # MCP server management
│   ├── ModelsPage           # Model catalogue and selection
│   ├── PairingPage          # Device pairing and access management
│   ├── PluginsPage          # Dashboard plugin management
│   ├── ProfileBuilderPage   # Profile creation wizard
│   ├── ProfilesPage         # Profile list and management
│   ├── SessionsPage         # Active and recent session list
│   ├── SkillsPage           # Skills browser and editor
│   ├── SystemPage           # System health and diagnostics
│   └── WebhooksPage         # Webhook configuration and management
├── plugins/                 # Dashboard plugin system
│   ├── index.ts             # Barrel export: SDK exposure, PluginPage, usePlugins, slot API, and plugin types
│   ├── PluginPage.tsx       # Renders a registered plugin tab once its bundle calls register(), with loading/error state
│   ├── registry.ts          # Plugin SDK exposure and component registry
│   ├── slots.ts             # Named injection slots (header, sidebar, backdrop)
│   ├── types.ts             # PluginManifest and RegisteredPlugin type definitions
│   ├── usePlugins.ts        # Hook — fetches manifests and injects plugin bundles
│   └── sdk.d.ts             # Public type surface for window.__HERMES_PLUGIN_SDK__
├── themes/                  # Dashboard theming layer
│   ├── context.tsx          # ThemeProvider and useTheme hook
│   ├── fonts.ts              # Curated UI-font catalog for font override
│   ├── index.ts              # Barrel export: ThemeProvider, useTheme, BUILTIN_THEMES, font choices, theme types
│   ├── presets.ts            # Built-in theme definitions
│   └── types.ts              # DashboardTheme model — palette, typography, and layout layer definitions
├── App.tsx                  # Main layout, routing, and navigation
├── main.tsx                 # React entry point
└── index.css                # Tailwind imports and theme variables
```

## Typography & contrast rules

Read before adding or editing UI styles. These rules keep the dashboard legible across all built-in themes and stop drift back into the patterns the design system was just refactored out of.

### Text size floor

- **Minimum body size: `text-xs` (12px / 0.75rem).** Do not use arbitrary `text-[0.6rem]`, `text-[0.65rem]`, `text-[9px]`, `text-[10px]`, or `text-[11px]` on copy, hints, labels, counts, or badges. Use the standard scale: `text-xs`, `text-sm`, `text-base`.
- Smaller sizes are only acceptable on **decorative overlays** (chart stripes, empty-state icons) — never on text the user is meant to read.

### Opacity floor on text

- **Never apply opacity below 0.7 to text.** No `opacity-30`, `opacity-50`, `opacity-60` on `<span>`s, `<p>`s, labels, etc.
- **Do not stack opacity tokens.** Patterns like `text-muted-foreground/60`, `text-midground/70`, `text-foreground/50` create unpredictable WCAG failures because the parent token already has alpha.
- Use the **semantic text tokens** from `@nous-research/ui`'s `globals.css`:
  - `text-text-primary` — default body text.
  - `text-text-secondary` — subtitles, meta, inactive nav.
  - `text-text-tertiary` — small chrome labels, counts, footnotes.
  - `text-text-disabled` — disabled states.
  - `text-text-on-accent` — text on filled accent surfaces.

### Brand uppercase via `text-display`, not raw `uppercase`

- The dashboard preserves the Nous brand uppercase aesthetic, but it is **opt-in per element, not global**.
- Apply uppercase via the DS utility `text-display` on **brand chrome only** — page titles, nav section headings, badges, brand wordmark. DS components (`Button`, `Badge`, `Tabs`, `Segmented`, etc.) already self-apply `text-display`.
- **Do not introduce new `uppercase`** (the literal Tailwind class) in `hermes-agent/web/src`. Prefer `text-display` for new brand chrome. Legacy `uppercase` call sites (e.g. `components/ui/label.tsx`, `card.tsx`) remain until migrated.
- The app shell no longer forces uppercase globally, so blanket `normal-case` opt-outs are unnecessary. Use `normal-case` only where a DS component applies `text-display` but the label should stay sentence case — e.g. dynamic user content (model slugs, theme names) **or** fixed UI copy that is not brand chrome (EnvPage “not configured” toggle, sidebar “New chat”).

### Fonts

Typography is **opt-in per surface**, not global on layout shells — the app shell and page header keep their original theme/expanded fonts; `font-mondwest` applies only where explicitly set. The class name is historical: its token renders Oswald, and the Mondwest face is no longer shipped.

| Tier | Classes | Use for |
|------|---------|---------|
| Brand chrome | `font-mondwest text-display` (or `themedChrome`) | Sidebar nav, card section headers (`CardTitle`), Segmented filter buttons, filter panel headings |
| Themed body | `font-mondwest normal-case` (or `themedBody`) | Card content (`Card`, `CardDescription`), session/platform rows, analytics tables — **scoped to the component** |
| Page chrome | `font-expanded` | Page header h1 (`PageHeaderProvider`) — sentence case, not `text-display` |
| Wordmark | `Typography` + size/tracking only | Sidebar/mobile “Hermes Agent” — mixed case, no `font-mondwest`, no `text-display` |
| Technical | `font-mono-ui` / `font-mono` / `font-courier` | Model slugs, env keys, schedules, YAML, repo URLs |

- Do **not** put `themedBody` or `themedFont` on `<main>`, `App`, or other layout wrappers — it overrides component-scoped styles.
- **`Card`** applies `themedBody`; **`CardTitle`** uses `text-display` (uppercase chrome); **`CardDescription`** uses `themedBody`.
- **`NouiTypography`** defaults to `font-sans` unless a font prop is passed.
- Do **not** use raw `font-sans` or `font-display` (theme sans variable) on new dashboard UI — prefer the `font-mondwest` tiers above where brand-appropriate.

### Color tokens

- Prefer **semantic tokens** (`text-text-*`, `bg-card`, `border-border`, `text-foreground`, `text-destructive`, `text-success`, `text-warning`) over raw layer references (`text-midground`, `text-foreground`).
- `text-muted-foreground` is now wired to `--color-text-secondary`, so existing call sites stay correct, but new code should prefer the semantic name.
- When you genuinely need a non-token color (icon de-emphasis on a chart, terminal foreground via inline style), keep alpha at `≥ 0.7` for any text.
