# Desktop Design System

Conventions for the Electron desktop app (`apps/desktop`). Read this before
adding a component, overlay, or style. The rule of thumb: **one source per
concern, tokens over literals, flat over boxed.** If you reach for a raw color,
a one-off shadow, a bespoke button, or a hardcoded `px-*` on a control — stop,
there's already a primitive for it.

This file owns the visual and interaction contract. Read
[`AGENTS.md`](./AGENTS.md) for architecture, state, resolver, transport, and
testing rules.

This doc contains two kinds of content, maintained differently:

- **Principles** (flatness, intent, feedback, motion, cancellation) are durable.
  They hold as components come and go.
- **Named contracts** (tokens, `Button` variants, primitive names) are the
  design system's current API. They are maintained _with_ the code: if you
  change a primitive, token, or variant, update its entry here **in the same
  change** — a stale name in this file is a bug, exactly like a stale type.

When a rule and the code disagree, fix whichever is wrong rather than forking a
one-off at the call site.

## Source of truth

The web app and desktop design system is the code, in four places that must agree:

- the tokens, `src/app/redesign/tokens/`;
- the primitives, `src/components/ui/` (and the redesign's page frame: `PageHeader`,
  `PageSidebarPanel`, the settings cards);
- this document;
- the **design system page** in the app (`#/design-system`, ⌘K "Design system"), which renders the
  tokens and the primitives from that code, so it cannot drift from it.

Figma (`EuTlgG8nMQo02z5RlImIu9`, see "Portal design language" below) gives direction: information
architecture, layout, interaction and the overall visual language. It is not pixel-authoritative. When
Figma and the implementation disagree, the implementation is what ships and what other surfaces
should match, until someone deliberately changes a token or a primitive here. Known disagreements
are listed, with the value that should win, in "Still to unify"; the design system page shows
that table rather than pretending to be complete.

To change the design system, change the code: edit the token (see "How to change a token") or the
primitive and its variants, update its entry in this document in the same change, and look at it on
the design system page in dark, light and every accent. The token tables below and the page are
generated from the same CSS, so neither needs a hand edit. `scripts/check` fails while the tables
are stale or a redesign stylesheet restates a value a token owns, and the page's coverage tests fail
when a file in `src/components/ui/` is neither shown nor listed as not shown with a reason.

The Nous portal design system (https://portal.nousresearch.com/ds) is the brand's reference for the
portal; this app's language shares its spirit (the navy family, one brand blue, a display face for
names over a plain sans) but is the web app's own reference, with its own names and values. No
token-for-token parity with the portal is claimed or checked.

## Principles

1. **Flat, not boxed.** No card-in-card, no divider borders inside a panel.
   Group with whitespace and a single hairline, never nested rounded boxes.
2. **Borderless elevation for floating panels.** Overlays float on
   `shadow-nous` + a `--stroke-nous` hairline, not thick framed boxes. In-panel
   structure may use token hairlines sparingly.
3. **One primitive per concern.** One `Button`, one set of control variants,
   one `SearchField`, one `Loader`, one `ErrorState`. Migrate onto them; don't
   fork.
4. **Tokens, not literals.** Reference CSS vars (`--ui-*`, `--shadow-nous`,
   `--theme-*`), never raw hex / ad-hoc rgba in components.
5. **Style lives in the primitive.** Variants and sizes own padding, radius,
   color, chrome. Call sites pass a `variant`/`size`, not `className` overrides
   that re-specify those.
6. **Intent before automation.** Surface useful actions and previews, but do not
   open panes, move focus, or navigate because a tool happened to produce
   something.
7. **Immediate feedback.** Direct manipulation updates the view first. Network
   or disk persistence reconciles afterward and rolls back visibly on failure.

## Information architecture

- **Chat is the home surface.** The transcript and composer stay primary; tools,
  previews, files, review, and terminal complement the conversation.
- **Pages are durable destinations.** Chat, Skills, Messaging, and Artifacts
  remain in shell chrome. Do not hide a distinct product noun inside an
  unrelated page.
- **Route overlays are short tasks.** Settings, Command Center, Cron, Profiles,
  Agents, and Starmap render as `OverlayView` cards and return to the previous
  route on close. Model/session pickers and dialogs layer above the current
  surface; they are not navigation stacks.
- **Panes are working context.** Preview, files, review, and terminal remain
  attached to the current task. Their state survives temporary hiding and chat
  switches where the underlying tool is meant to persist.
  Activating a tool tab also restores its open state; hiding a stacked terminal
  must not leave a visible tab pointing at an inert shell.
  Review follows the focused chat's worktree and sends agent-ship actions back
  to that same conversation, including when focus moves into tool chrome.
- **One action, one home.** A command may have keyboard, palette, and visible
  affordances, but they invoke the same action and state. Do not fork behavior
  per entry point.
- **Projects own workspace cwd.** Use Sidebar → Projects for local folders and
  worktrees; do not reintroduce a per-session/right-sidebar folder-picker flow.

Profile icons and condensed profile rows offer **Open in new window** and
**Set as default** in their existing context menus. Opening a profile creates a
full peer window without switching the source window. The desktop default
applies at startup and to generic new chats; explicit profile/project actions
and profile-specific windows keep their own destinations. Changing the default
does not move existing sessions or replace the active conversation.
Ordinary **New Window** (`⌘⇧N` / `Ctrl+Shift+N`) inherits its opener's device and
profile only at startup, not as a window-specific default. Later device/profile
selections remain authoritative for new chats unless a desktop default is set.

Navigation must preserve context. A background session finishing, a tool result
arriving, or a project refresh may update badges and cached data; it must not
replace the foreground transcript or steal focus.

The boxed conversation sidebar follows Figma Desktop 10 (`147:7470`, machine
box `143:6270`), not the alternate crowded-agent card mockup. Each expanded
machine has a 6px container, 5% neutral body fill, and a brighter 7% selected
heading; the heading's lower corners join the body and round when collapsed.
Agent rows are transparent, 45px tall, with 10px horizontal padding, 7px between
groups, and 20px colored robot tiles using the exported Figma artwork. Do not
replace them with blue selection cards or large antenna-outline avatars.
Selected/hovered names brighten without painting an agent-row background.

The sidebar has three looks (`store/portal-sidebar-style.ts`, `data-portal-sidebar` on `<html>`):
**cards** (the default above), **slim** (36px one-line agent cards under a 32px machine header) and
**rows** (28px cards under a 28px header, 32px chat rows). Slim and rows put an agent's bare chat
count ("3", nothing when empty; the full "3 chats" stays the spoken description) in one right-aligned
column, with the card's menu and new chat standing over it on hover. They also fold away chrome the
list repeats: the filter moves into the search field (it stays in the header while it narrows the
list), an online machine drops its "Connected" label (Connecting and Offline keep theirs), and New
chat's keycaps and agent picker recede until the row is pointed at or focused. People choose a look
under Settings › Appearance › Theme › **Sidebar view**: Default (cards), Compact (slim) and Extra
compact (rows), drawn as 92×60 thumbnails (`settings/appearance-theme-rows.tsx`, colours from the
`--portal-thumb-*` roles) like Color mode beside it; the row's one-liner follows the thumbnail pointed
at, else the chosen one. Spacing is not on the overview: it sizes every list, so it lives in Window &
layout and Advanced › Layout.

Names, descriptions, colors, and connection status use actual owner metadata;
never invent team names, sharing counts, or connection state.

The agent name/avatar opens that owner's canonical chat without a redundant
child row. Its menu offers **New chat with this agent**, **Open agent**, and
**Hide from chat list**. Collapse remains a separate keyboard/touch control:
reserve a 16px leading gutter so its 24px target stays inside the machine card
without overlapping the avatar. Nested 31px session rows have a 1px, 20% neutral
indentation guide centered beneath the avatar, 36px from the machine's edge.
Titles align with agent names at 54px. Empty and collapsed agents have no
dangling guide. Session hover and selection brighten only the name, like agent
rows; the click target still includes the guide gutter. Reveal actions for
hover, visible keyboard focus, or an open menu, not lingering mouse focus;
touch controls remain visible. Only truncated titles need a tooltip.
Screen (an agent's own desktop) is a tool rather than a conversation, and it is reached from the
agent, with Bot Mode loaded, whichever chat is in front. The agent's menu carries **Open Screen**
and, as a setting under it with no icon of its own, **Auto-open Screen** (it opens when the agent
starts using its desktop). While a screen is running, a row under the agent's card says so in the
chat rows' own shape: "Screen", the mark green while the agent holds it and orange while a person
does, and one word for who is in control (Agent, You, Viewer) where a chat has its age; an agent
with no running screen has no row. The row reads that agent's screen status once, so it is
mounted only for the agents of the machine the list was read from, under unfolded cards. The
agent's Overview has **Screen** among its rows: a row saying where a screen that is not running
stands (not installed, stopped), and in its place, while the screen runs, the screen itself as a
live thumbnail whose caption says who holds it. Either opens the Screen and leaves the page, since
the Screen is a tab beside the chat. Every door opens the profile's own bot before an alias that
serves it. **Open Screen** in the command palette stays,
for the focused owner; classic/Bot Mode entry points remain available.

**Hidden agents** stays outside the agent list's scroll viewport so its count
and attention dot remain reachable in crowded installations. Its expanded rows
have their own bounded scroll area. **Show** restores an agent; a row needing
attention opens the source conversation when its owner-qualified route is known.
Hiding affects presentation only: chats remain searchable, work and notifications
continue, and the current conversation is not closed or replaced. Hidden agents'
pinned rows disappear from the ordinary list but remain available in search.
Visibility and expansion persist by `(connectionId, targetProfile)`; local/null
owners normalize identically. Renaming migrates preferences and deletion clears
them. Scroll position and the Hidden agents disclosure survive navigation/reload.

Attention priority is approval, input, failure, running, then unread. Use existing
owned runtime/session signals and owner-tagged schedule snapshots, not guessed
state or extra polling. Same-name agents and colliding session IDs on different
machines must not borrow each other's signals. Display elapsed time only when
the source supplies a real timestamp. An unobserved remote failure cannot be
inferred from a reachable roster entry.

Finished settings and management frames use bundled, OFL-licensed Oswald for
display headings and Mona Sans for body text. The Figma trial navigation font
is not redistributed. Redesigned geometry is root-scoped because route
overlays render outside the shell: rails, the panel width and the page columns are the layout
tokens in `tokens/space.css`. Chat uses the wide layout described below. Native titlebar sizing,
user-controlled panes, themes, and the classic layout remain functional.

Appearance starts with working Light/Dark/System previews, text size,
language, and tips controls. Advanced retains the full settings and theme
gallery, including deep links. Agent management uses owner-scoped Overview,
History, and Settings tabs. Settings has its own grouped, agent-only navigation:
184px navigation, 32px gap, and a 584px body at full width. Model selection,
fallbacks, and collapsed Advanced controls share one page; provider setup stays
available inside the model picker. Reuse the existing editors and save paths.
Auxiliary-model deep links reveal enclosing Advanced disclosures before
focusing the target or consuming the link. Activating a settings owner preserves
the requested page rather than redirecting to a new chat.
Navigation and editor bodies scroll independently; changing section/subpage resets
only the editor scroll. The Instructions card, Save footer included, fills the height left on its
page and never drops below 322px; long text scrolls inside it.
Classic dispatch preserves the same semantic destination and owner. Retained
instruction revisions and config draft/baseline/save queues live above the
presentation branch, not in duplicate hidden editors; a pending save cannot erase
a newer draft after switching presentation.
The overview header uses a 40px light Mona Sans title and the outline avatar.
**Open chat** sits beside the action menu: duplicate, set default, hide/show in
the chat list, copy the actual profile path, and a hint directing deletion to
Settings → General. Menu rows have 44px targets. Disconnection warnings reflect
the backend's actual failed/retrying/stopped states for configured, enabled channels.
Overview cards use 436:300 columns with a 24px gap, 16px section-title spacing,
44px rows, 64px activity rows, and 4px corners; narrow layouts collapse to one column.
Global desktop settings remain available outside the agent editor. New agent
opens creation directly on the captured machine rather than another management page.

### Terminology: classic vs redesign

The redesign renames five product nouns; classic keeps `main`'s wording verbatim, so turning
the **Redesigned interface** preference off restores exactly what `main` ships.

| Classic (base catalog, `main`'s wording) | Redesign |
|---|---|
| Sessions | Chats |
| Artifacts | Library |
| Profiles / bots (Hermes agents) | Agents |
| Cron / cron jobs / scheduled jobs | Routines |
| Gateways (and "host" meaning a Hermes machine) | Machines |

The swap is a wording layer, not a fork: `resolveTranslations(locale)`
(`src/i18n/registry.ts`) reads the shell from the presentation leaf
(`src/store/shell-presentation.ts`, i.e. `$portalShell`) and, in the redesigned shell,
merges `src/i18n/redesign/<locale>.ts` over the base catalog — before backend/plugin
language packs, which still win. Each overlay holds ONLY the keys whose wording differs,
typed against `Translations`; a locale inherits the English overlay where its base still
shows English. Call sites keep reading `t.x.y` / `translateNow(...)`; never branch a string on
the shell. The popped-out Browser always renders classic, so it reads classic
wording; the HUD follows the shell. **New shell wording goes in the overlay, never in the base catalog.** Redesign-only
surfaces with their own copy modules (`src/i18n/simplified-agents.ts`, `src/app/**/*-copy.ts`)
use the redesign terms directly. `src/i18n/redesign/terminology-guard.test.ts` fails on a
classic noun left in the redesign and on a redesign-only word reaching classic.

Rulings: a routine *has* a schedule ("schedule" stays the word for its timing; "cron
expression" stays the input syntax's name). Service operations say **Restart Hermes**, not
“restart the machine,” which would imply rebooting the computer. "host" stays only for a
literal hostname or SSH host; skill/plugin "library" is "catalog", so Library means only the
artifacts destination. Team Gateway and Tool Gateway remain product names; Group chats and
Channels keep their names. Actual Telegram/Discord bots, subagents, browser profiles, the
memory "user profile", sign-in sessions and session tokens, and user-authored names retain
their meanings. Protocol fields, `/profiles` and `/cron` routes, CLI commands, cron
expressions, plugin IDs, and the exact stored `Bot Chat` title are technical contracts, not
copy to rename.

Drift coverage exercises navigation into Agent and Routine editors, cancellation,
and return to the current view with the redesign enabled and disabled. Component
tests use canonical translated controls while checking ownership, routing, and
mutations; avoid source scans or snapshots that freeze incidental sentences.

Owner actions preserve the roster's backend `targetProfile`, including aliases
before Bot Mode has mounted. History uses bounded 25-row requests with offsets,
deduplicates pinned backfills, and keeps earlier pages reachable past 500 sessions.
Source/archive filters are server-side; explicit text search and cleanup walk
remaining bounded pages. Read-only previews expose Open chat, Archive, and Delete.
Cleanup previews its candidates before confirmation and rechecks owner, running
state, and eligibility before each fenced deletion. Protected/running sessions
are skipped; failed writes are never counted as deleted. Selection and confirmation
belong to one gateway/profile and are discarded when that owner changes.
History dialogs use a dimmed, unblurred backdrop, 24px content padding, display
headings, and semantic destructive colors for confirmed deletion.
Bulk pin/archive operations retain failed selections and report partial success.
Search, independent filter chips, and pagination reuse the same owner-scoped queries.
The read-only History preview is a right-edge drawer below the real titlebar,
not a centered dialog. It explicitly resets both shared-dialog translation axes;
at narrow widths it fills the available viewport without hiding its actions.
Session lists capture their serving connection before awaiting the response;
cached rows never inherit a newly selected foreground gateway. Selection follows
the focused conversation's owner. Explicit owners survive tab and window opens.
Primary-local project rows retain their legacy profile-door shape; deletion
normalizes both lookup claims and project-only targets using the tree's captured
source. Never infer that source from the newly foregrounded machine.
Conversation settings links resolve profile-only chats through the primary source,
not the ambient connection; unresolved owners cannot open another agent's settings.
The current per-window runtime caches cannot host identical stored IDs from two
owners simultaneously: conflicting opens fail visibly without reassigning the
existing chat; use separate windows for those conversations.
Tile identity comparisons live in `src/store/session-tile-identity.ts`; strip
ordering and close-to-next selection live in `src/store/session-tile-order.ts`.

Agent-profile settings use `agentProfile` in the URL; the plugin settings
contract keeps `agent` for the plugin key. Settings pin the complete gateway and
profile on entry, including links that omit an explicit connection.
Config, credentials, messaging, memory, and plugin operations retain this owner
through asynchronous work. Same-name agents on another gateway keep their own
configuration, plugin cache, conversations, and open tiles.

Keep section resolution, visibility, and model-default derivation separate from
editor composition. Refactoring these boundaries must preserve owner checks and
must not mount inactive capability editors or pending inventory content.
The agent header uses the Figma robot and display type. The directory count and
default badge come from the owning machine's actual metadata, never sample data
or a same-named agent on another machine. Each settings page supplies its own
localized description. Instructions keeps the SOUL.md heading, proportional
editor text, character count, and Save footer without changing draft ownership.
Voice groups Conversation, Listening, and Speaking; the mode selector exposes
only backend-supported values, while detailed provider/pricing help stays under
Advanced. Schema/config availability still determines which provider fields exist.

Page toolbars occupy the native titlebar band on the window canvas so open
chat/tool tabs cannot bleed through; Back is a 30px chrome button and controls
remain outside the drag region.

The redesigned shell is a window canvas with panels laid on it
(`app/redesign/portal-shell.css`; every colour, radius and size comes from the tokens in
"Portal design language" below). The titlebar band and the 54px rails show the canvas; zones
touching the window top become panels starting below the band, together one workspace frame:
a card on the canvas from one rail's edge to the other's (Figma leaves 5px beside each 60px rail;
the owner asked for less canvas around them), with `--portal-workspace-inset-end` and `-bottom` to
the window edge where there is no rail with 15px outer corners (`--portal-radius-frame`), a soft shadow
(`--portal-shadow-workspace`) and a top highlight (`--portal-shadow-workspace-highlight`). Its
panels, the developer tool panes among them, meet square inside it with no hairlines (Content
`16292:14463`; a phone keeps the full window). Behind it all lies the launch's artwork (see "Artwork" below), which the canvas
shows at full strength and every panel veils. Window Glass (macOS default) never switches the redesign off: its
rules are unlayered and beat the `@layer base` Glass rules, and only the canvas (rails, band) takes
the native material, tinted with the portal canvas at the user's Glass intensity. Titlebar, rail and
pane header buttons are chrome buttons (`--portal-surface-chrome*`); the open destination or shown
pane wears the brand selection with a brand ring. The titlebar band is a shell property: 60px in the
redesign (Figma's header; content starts at y 60), 34px classic (44px browser
touch). Electron reads the shell choice from the shared UI preferences before
creating a window and re-seats the macOS traffic lights (from x 23, over and past the rail
column) and the Windows/Linux caption overlay when it flips
(`electron/window-chrome.ts`); the popped-out Browser keeps the classic band.
The band's trailing Agent settings steps `--portal-band-trail-inset` in from the cluster's end;
over the developer rail that inset is 0 where the band runs to the window's end (macOS, the
browser), so the button stands on the rail's column, and it stays beside native caption buttons.
The band carries the leading cluster past the rail (Back and Forward through the window's own router
history, `app/shell/history-position.ts`), the open session's title pill with "+" at the stage's
leading edge, and the panel toggles at the end. Settings has its own Back rule: detail pages return
to Settings home. Home is a top-level destination with no Back button or Back action; use the rail
to switch sections. Other pages with nothing behind them return to chat.
Pages cover the chat, they do not replace it (`contrib/route-cover.tsx`): a route overlay or
workspace page paints over a chat that stays mounted, skipped by style, layout and paint
(`content-visibility: hidden`), inert and aria-hidden, so returning to Chats is a flip with its
scroll, draft and focus intact. Toasts of every kind stack at the stage's end corner, resting on a
docked composer, clear of page headers. Page content columns sit centred in their stage (the frame past a
page's sidebar panel), never closer to its edges than `--portal-frame-inset`, and Routines lists every
agent's routines in the shared page sidebar panel like Agents (see Routines below).
Workspace pages (Capabilities, Library, …) and the overlay pages lie in the same
workspace frame as the chat. Without an explicit skin pick, the redesign paints the
Hermes Portal skin and classic paints Nous (`defaultSkinName`); flipping the
shell never writes a pick.

Redesigned surfaces use neutral foreground-derived fills and strokes, not
accent-tinted greys (the colour roles below). Global settings cards and agent settings cards wear
the one card role. Settings-navigation selection is the neutral selection role;
sub-pages reveal under the active row, without per-row carets. Settings pages compose
`SettingsOverview` / `SettingsCard` / `SettingsDisclosure` (`settings-card.tsx`), which fall back to
the classic wrapper. The global rail marks its open destination with a brighter navy tile. Agent-management navigation
tiles stay translucent; agent rows and the overview header use the Figma robot with the real
owner's color.
The global rail tracks the owning agent even inside its settings editor.
Shared rail/sidebar geometry lives at the document root while the redesign is
enabled. Sibling route overlays reserve the rail with logical inline offsets
in both LTR and RTL layouts.
Checked switches use the brand-blue track and light thumb across settings
and the capability catalog; unchecked tracks are neutral 14% fills.

The global rail (rail 16292:15233) carries no brand badge: Figma hides that layer and draws the
window's traffic lights at the top of the column, so Figma starts the destinations 90px down on a 50px pitch; the
build starts them at 77px on a 45px pitch, the developer rail's own start and rhythm, so the two
rails share their rows (the lights sit in the 60px band above either way): 30px navy tiles with
16px glyphs at .4 ink, the open one a
brighter tile with its glyph in full ink; the foot (notifications, usage, Settings) carries 20px glyphs 40px off the
floor, and Routines draws a clock. The rail never moves between states and has no edge of its own. The redesigned chat sidebar
(340px, "Prod - Desktop" Panel 16292:15497) opens with its header (Top 16292:15498): the "Hermes"
wordmark in Oswald Light 30 over a mono "// NOUS RESEARCH" caption (brand marks, never translated),
and at its end a 30px search button. Search lives behind that button: it brings out a rimmed field
under New chat with the session-search shortcut's keycaps (hidden on touch), and the shortcut or the
command palette bring it out too; Escape on an empty field or the button again puts it away and ends
the search. New chat (16292:15511) is a 40px radius-3 slab with rimless mono keycaps and keeps its
agent picker at the end. The open destination's rail button folds its panel and brings it back: Chats folds the chat sidebar
("Hide chats" / "Show chats", `aria-expanded`), Agents, Schedules and Settings their page panel
("Hide panel" / "Show panel"); it stays the open destination either way, and ⌘B does the same. Picking
a destination from elsewhere never unfolds its panel: a panel the user folded stays folded through a
trip to any other page (HADESK-400). Page panels carry no fold button of their own. While a panel is folded on a wide window,
Simple mode brings it back from one floating 44×40 button at the stage's top-leading corner, under the
band (1061:7816, `app/shell/panel-reveal.tsx`), and Advanced from the band's sidebar button; below wide
the band's button is the sheet's menu in both. Dragging the sidebar's sash 72px under its 280px minimum
(`--sessions-pane-collapse-width`) folds it live as the pointer crosses and on release, writing no
width, so it returns at the width it had; a drag that stops short rests at the minimum. The zone
menu's Minimize folds it the same way rather than leaving a restore rail, so both gestures end in one
state with the same ways back. Classic defines no fold width, so its sash never folds and its
Minimize keeps the rail.

In a split chat layout, select a pane before choosing a chat in the sidebar. The chat opens in
that pane; choosing an already-open chat focuses its tab instead. Close pane merges its tabs
into another pane without deleting conversations. The last chat pane stays open.

Below New chat the sidebar follows the same panel (Centre 16292:15509): sections under sentence-case
mono captions with the disclosure chevron right after the label (Agents keeps its brand count badge at
the end), separated by whitespace only, on a 32px text inset with row fills bleeding 12px past it.
Pinned and group-chat rows are 20px of SemiBold title on a 36px pitch after a 5px leading dot slot
(empty for a read chat, open or not; brand for unread news; the status tones while a turn runs or
waits), their tags, ages and statuses in the mono font, 10px uppercase. A color the user gave a chat is
a 3x16px bar before that slot in every state, never a dot, so it cannot read as unread. The open chat, pinned or under an agent, takes the pages' brand-selection fill inside a
1px inset brand rule (HADESK-834), so it outranks the agent card that contains it. A machine is one radius-12
card at 2% ink (set 16292:15581) under a 52px header, its dot in the machine's status tone and the status
label at the end. Closing it folds the card down to that header at the same width and height; open, the
header sticks to the top of the list while its agents scroll under it. Agents are cards inside it (16292:15592): radius 9, the agent's 32px colour tile (in its
snapped Figma primary, `lib/portal-profile-color.ts`; Figma's character avatars are not adopted) over
the name and a mono second line (roster description, else the chat count), the caret at the end and the
CRT texture dodged into the fill. The open agent is the brand slab (white .10 / black .40 / blue), the
others a navy card; light draws both as a pale brand card under a 1px brand rule, solid for the open
one. An agent's chats are 40px rows across the machine card with the dot slot 30px in; the open chat takes
the brand-selection fill and full ink (no dot when settled) while the agent's other chats sit at the
ladder's floor.
An agent's card lists its three most recent chats (plus the open one and any running or unread)
over a "Show all (N)" / "Show less" row remembered per agent; search lists every match. A row under
the pointer or keyboard focus takes a 4% fill. Figma's "Recent" list is not built: it would repeat the
chats the agent cards already list. A chat row resolves the click and its title is the one focusable button, as in classic, so
plugin row decorations (`sessionRow.leading` before the title, `.trailing` before the age) and an
agent card's `sidebar.profileGroup.header` contributions sit beside that button, never in it. Row and
agent actions (ellipsis, caret, kebab) are bare glyphs that appear on hover, keyboard
focus or an open menu; touch keeps them visible. Arrow keys, Home and End walk the
visible rows; right-click opens the row menu. Captions and meta keep the AA ladder
where Figma's inks fail 4.5:1. The band's leading cluster (Back/Forward on the native app) starts at
`--portal-band-start` (x 150 past macOS traffic lights, navigation 16292:15284; else 80) and the
session pill is anchored 25px past the stage's leading edge (tab 16292:15297) with CSS anchor
positioning, so it tracks a sash drag in the same frame. Band buttons and the pill are navy tiles
(white .05 / black .60 / blue .20) with glyphs at .4. The main chat's Agent settings is the band's
trailing sliders button (settings-2 16292:15304), present wherever a conversation holds the stage;
an extra tile keeps its own in its header. The stage keeps its "machine // agent" line at its top end
in the mono caption style, though Figma draws none.
The global Agents icon uses the Figma robot silhouette tinted by `currentColor`,
sharing its peers' inactive, hover, and selected tones in both light and dark themes;
rail destinations rest at .4 ink on navy tiles and the open one takes the brighter tile with its glyph in
full ink.
The Hermes Portal skin supplies only the seeds the roles read (`--ui-base`, `--ui-bg-chrome`, the
floating `--ui-bg-elevated`, the canvas `--portal-skin-window`: navy `#0a0a1a` / `#07071a` /
`#0d0d1e` on dark); the shell's panels derive from them. Custom theme choices and classic styling
stay available.
The **Redesigned interface** preference gates the setup guide, catalog/agent
controls, composer layout, machine menu, and hidden-agent presentation as well as
the shell. One seam owns it (`src/store/shell-variant.ts`): `usePortalShell()` /
`$portalShell` say whether this window renders the redesign; `installShellAttribute()`
(main.tsx, before first render) mirrors it to `<html data-shell="portal">` and follows
every toggle (absent in classic). Every redesign selector is gated
`:root[data-shell='portal'] …`, or `:where(:root[data-shell='portal']) …` where a rule on a class
only the redesign emits must keep that class's own specificity; never gate on a mounted component
(`:has(.portal-sidebar)`) or on a shell ancestor. The popped-out Browser
window stays classic in both modes. The chromeless HUD renders the redesign with it: the same
composer and transcript, so their look carries over, and `redesign/portal-hud.css` restates only
what its floating layout needs (a navy transcript sheet, its own turn rhythm, the model kept on the
one bar, Send as its glyph). `$portalPreferred`, the
window-independent preference, is only for behaviour every window must agree on
(setup flow, metrics, session scope, the plugin SDK). Brand marks, floating
surfaces (`app/redesign/portal-floating.css`) and the control scale (`portal-controls.css`, 36px
inside pages and dialogs) belong to the redesign, not to the Hermes Portal theme, which carries
palette and typography only.
Turning it off restores classic onboarding and all classic agent rows without
migrating conversations or destroying the redesign's saved visibility.
Chat chrome leaves the keyboard tab order when covered by a route overlay, without
remounting the draft-owning host. The session-search shortcut reopens and focuses
the redesigned sidebar. Global settings keep seven primary destinations; extra
configuration remains under Advanced, with active deep links revealed.
An unqualified Settings entry opens Account & Plan (billing) in the redesign rather
than a legacy Model page tucked under Advanced; explicit destinations and the classic
default remain unchanged. The redesigned rail follows Figma 823:15804 ("does this
change anything for another agent?" → global, else Agent settings): Account & Plan,
Appearance, Notifications, Keyboard Shortcuts, Gateways & Machines, Sessions & History,
About & Updates, Advanced (device-level and remaining global pages), and an Agent
settings card. Provider accounts and keys live under Agent › Providers & Keys.
A page's list panel (Agents, Routines; `PageSidebarPanel`) wears the chat sidebar's and the
Settings column's header: its title 30px in and 30px down on a 36px line, its start row (New agent,
New routine) 122px under the panel's top where New chat starts, as New chat's borderless light/5 slab
with rimless mono keycaps, and its open row a light/5 fill with no stroke.
Every rail page keeps one page frame, laid by one rule: the page stage contract in
`redesign/portal-pages.css`. A page marks the element its content hangs off `page-stage` (plus
`data-scrolls` when that element scrolls) and sizes nothing itself; the contract centres the one
page column, `--portal-column-page` (980), in the stage, as the chat column is centred. Beside a
sidebar panel the stage is what lies past the panel's divider. Figma left-anchors the column and
draws forms at 840; the owner centres it and keeps one width, so no heading moves between Agents,
Capabilities, Library, Routines, Messaging, Webhooks and the Spawn tree, or between a page's tabs.
A stage narrower than the column keeps `--page-content-inset` (24px, 16 on a phone) on both sides.
`scripts/check_desktop_design_tokens.py` fails any stylesheet outside `tokens/` and the contract
that reads the column token (`page-column`), so a new page cannot lay its own.
Every H1 (or agent hero) tops out at the same y; header actions end
at the column's right edge. Global Settings is the exception ("Prod - Desktop" 06 · Settings/Account,
16292:16447): a 640px column centred in the stage, its H1 (Oswald Light 40/48, -1px) 104px under the
stage's top with a mono description; the column's content box is its text column, 32px inside
the 640 (the header and the scroller pad to it), so the header, section heads (14 SemiBold at .8),
forms and every page's own content start at one x, and only the card primitives (SettingsCard,
SettingsDisclosure, the empty block) bleed out to the column's edges with their rows padded back in; cards are radius 15, borderless, white .02 / black .50 / blue .10, 16px over
and under their rows, rows 12px with 16px Regular labels and mono descriptions. Its panel (16292:16359)
titles "Settings" on a 30px inset with the settings search at its end (the band's pill is gone; typing
and ⌘K still open the palette), 40px rows 4px apart in SemiBold with no stroke on the selected one, and
the Agent settings card 20px under them: radius 9, borderless, the lattice art masked in from its
leading edge. Figma's "// META INFO" caption (placeholder copy) and its Help & Feedback entry (no
destination yet) are not built; Advanced and the Documentation link stay, though Figma omits them.
An agent's page has one vertical menu (Figma 1036:7189). On Overview and History the
page sidebar panel lists the agents; on the Settings tab the same panel swaps to
"← Back to agents" (a history step back to the Overview), the agent's own row, and the
settings sections (10px group labels, 32px rows, counts at the row end), while the stage
holds the agent header, the tabs and the selected page at full width. When the panel is
folded away (the Agents rail button, ⌘B) or the window is too narrow for panels, the sections menu leads the
page in the stage instead, so every section stays reachable.

Transcript styling is isolated in `components/assistant-ui/thread/redesign.css`,
following the Figma conversation (`491:40346`; width from "Prod - Desktop" chat 16292:16175): one
centred column shared with the docked composer, as wide as the stage allows up to 960px (`--portal-column-conversation`, read as
`--portal-conversation-*` in `app/chat/stage.css`), the turns 20px inside the composer's edges
(`--portal-composer-inset`, which is also the composer's own padding, so a reply's text and the composer's text share a left edge), 30px turn gaps and 20px output gaps. User bubbles hug their text at
the right edge up to 380px, with 6px corners, 6/10px insets and a 5% (light 2%)
fill and no border; their time and restore actions sit beside the bubble. Base text
is 13px at 1.6 leading before user scaling. A pinned prompt keeps 12px of clearance
below its bubble so clipped reply lines never touch it, and reply lines dissolve over the two
lines beneath it: a still strip at the prompt's edge repaints the stage and fades out downwards
(`aui_sticky-prompt-edge`). Never soften that edge with a mask on the turns that scroll: it changes
every frame and redraws each covered reply whole. Below 640px a pinned prompt clamps to one line that
fades along its end, and carries a pin button (`store/prompt-pin.ts`) that unpins every prompt for
this app or browser: unpinned prompts stay in flow, whole and unclipped, and scroll away with their
turn. The button also shows at any width while prompts are unpinned, so the way back stays on screen;
at 640px and wider a pinned prompt shows no pin. Retain the current branded
body font, timestamp preference, and working message actions; enabled timestamps
use caption ink and sit above the bubble. Collapsed tool runs, including
single-tool runs, use the dashed [2,4] summary frame with a status dot. What Voice Chat said aloud that is not
the answer (its acknowledgement, progress lines, a live engine's own words) is a quiet scaffold row
under the prompt, or after the answer when it was said then: the wave glyph, italic scaffold label
ink, the scaffold fade (`VoiceSpokenLines`, display-only lines from `store/voice-spoken-lines.ts`).
Words the user said to a live voice that answered them itself (no Hermes turn, so no prompt
bubble) take the same row with the mic glyph and an upright "You said:" lead, right above that
reply. The stage is a
veil over the launch's artwork, lighter behind a new chat than behind a conversation. The composer has no ring: its static 2px spectrum edge
is full strength while it holds focus and dims when focus leaves; its native base
text is 14px before the
user's scale, retaining the browser minimum. Floating dialogs inherit redesigned padding, display typography, and
brand-blue primary actions and the shell's corner radius through root-scoped
rules; their classic defaults remain unchanged. Route overlays and body-portalled dialogs are siblings of the
chat shell, so their redesign styles must not require the shell as an ancestor.

Redesigned setup is a sessionless preferences/model guide. It resumes from
root `onboarding.run` / `onboarding.step`, retains a working provider, and offers
the free model only when the backend reports eligibility. Finishing settles setup
without replacing the existing draft, attachments, owner, or route; no setup
transcript is created. Explicit sessionless migration retires legacy setup
metadata/cards without deleting conversation history and
broadcasts the end once so connected classic clients leave setup immediately.
Resuming an existing guide is read-only; the first-start latch preserves newer
peer progress and cannot reopen completed setup. A completed/skipped guide with a
persisted step stays settled after a fresh renderer launch; this does not
acknowledge unrelated account-level model notices. Older runtimes show an explicit
upgrade/retry offer rather than silently dropping setup or creating a setup chat.
Local-model configuration releases the modal and leaves a **Resume setup** action.

Global Capabilities is the inventory/catalog entry; agent settings owns
enablement. Agent Tools groups On/Off switches with per-tool configuration
disclosures; the page-level Advanced disclosure retains Keys and Config.
Installations and tool enablement retain their actual agent and machine scopes.
Hosted connector accounts belong to the Nous identity: agents
sharing that identity share those accounts, and removing one affects them all.
Read-only command search must not replace an agent editor's writable inventory.

Capabilities has three tabs, in this order: Connectors, Plugins, Skills, and opens on the first.
It has no Tools tab: tools are switched per agent, in that agent's settings (the palette's Tools
row opens that page). Connectors are set up on Capabilities only, for the agent chosen in its
header: an agent's settings have no Connectors page, and the agent Overview's Connectors row and
any older link to that page open Capabilities > Connectors on that agent. An agent's Plugins page
is its installed plugins and nothing else, like a phone's list of installed apps: each row has
its switch, and Uninstall where the plugin can be removed (not bundled or package-installed ones);
it neither lists nor fetches the library, and one link in its banner goes to Capabilities >
Plugins, where installing lives. An agent's Skills page keeps its "not added" section.

Usage collection belongs to a consenting connection/profile, not merely the
foreground UI. Changing scope revokes the old metrics binding immediately;
events during rebinding are discarded, never replayed under later consent.

The redesigned composer is 640 × 148 on an empty landing (msg 16292:15670). In a populated native
conversation it keeps the 148px base height, spans the shared conversation column (up to 960px) and
docks 30px above the stage floor. Its card is navy, white .05 / blue .10 / black .80 flattened onto
the stage (white on light), with no shadow, and its resting prompt is the card's heading line (16292:15681) in
tertiary ink, not Figma's full ink: a hint in the ink of typed text reads as already typed; Figma's dim second line ("Prompt suggestions or processing...") is template
copy and is not built, with model/effort as quiet right-aligned text above the input and attachment, microphone, and labeled Send
controls below. Browser touch targets keep their larger accessibility sizing.
A new chat's project tab and the card are one outline, like the status tray and the card: the card's
fill and its hairline in each state, no line between them. The dock paints nothing
that shows on the page: on a plain page its floor is the page's own layers, on a page with a picture or
texture (artwork, Backdrop, Glass, another theme's CSS) the transcript fades out behind it instead, and
an empty chat has neither (`app/chat/stage.css`).
Gateway menus distinguish connection from inference
readiness. Simple mode keeps reconnect and lazy recent activity; Advanced adds
system/restart/logs, with 28px icon controls and destructive restart styling at rest.
A routed page waits for its code inside its own frame (`overlays/page-frame-fallback.tsx`: the
page's panel and a header at the PageHeader geometry), never an empty window; rail buttons warm their
page on hover and focus. A redesign confirm has one anatomy: no corner X, a bordered Cancel beside the
solid action, and a destructive confirm opens on Cancel. The developer tool panel (Files, Terminal,
Review, Browser) has one user-resizable width shared by every tool, never under a tool's own minimum.
It belongs to the chat on screen (`app/redesign/chat-tool-panel.ts`): a page's right side is its own
detail, so off a chat the panel and its rail are out of sight (route-collapsed: a running terminal or
a loaded Browser page stays alive), and each chat comes back with the tools it had open. A chat never
opened, or a new one, starts closed; a new chat's panel goes with it into the conversation on its
first send. Browser tabs follow their own session already; the other tools are remembered per stored
session (`hermes.desktop.chatToolPanels.v1`, the 256 most recently changed). Classic keeps one panel
for the window. Menus draw no stroke: the floating fill and its shadow raise them; popovers, dialogs
and toasts keep their hairline. A dialog's text reads at the 14px body size, its field labels too.
The rail's Settings menu lists the Settings page's destinations, in its order and under its names
(`settings/redesign-navigation.ts`), with Interface mode and Documentation below a separator.

The redesign's status bar (Figma "status bar", rev 11/16) stands in the canvas under the workspace
frame, ending at the frame's end: the readouts that describe the chat being worked in (workspace, turn
timer, context, cache hit rate, tokens per second, focus timer, approvals) and what plugins add, as
20px mono chips, then a toggle. A readout with nothing to report stays off it. Open, the frame's floor
gap grows from 15px to 40px; collapsed, the toggle floats in the frame's end corner and the bar's
items join the rest of the classic bar's as rows in the rail's System popover. It is open by default
with developer chrome only: Simple rests it collapsed, and its toggle there opens it for the session.
Open, it rests at half ink and comes to full when the pointer reaches the floor around it, the
keyboard is in it or one of its menus is open (a touch screen keeps it full).
A phone has neither bar nor toggle. It lives in `app/redesign/portal-status-bar.*` and
`store/portal-status-bar.ts`.

## Portal design language (the redesign)

The redesign (`<html data-shell="portal">`) is one small design language. Its
source is the Figma file `EuTlgG8nMQo02z5RlImIu9`, newest frame wins: 1036:7189
(Settings · General) and 1038:7284 (History preview), then agents 895/877,
settings 856, capabilities 919, the chat sidebar's Variation 1 (147:7470) and
the session shell 906:19396; Brand rev 491 supplies conversation content and
Light. Every value lives in one folder, `src/app/redesign/tokens/`, imported once
by `main.tsx` right after `styles.css` (the order matters: the root-gated tokens
tie `styles.css`'s own `:root.dark` rules on specificity and must come later).

1. **Navy, flat, layered.** One navy family: canvas → translucent panels → stage
   → cards. Depth comes from 2–5% ink layers and hairlines, not shadows; only
   floating things (menus, popovers, dialogs, toasts, the composer) cast one.
2. **One brand gesture.** `#0000F2` fills primary actions, toggles, checked
   states and the active tab underline; everything else is neutral ink. Thin
   blue (rings, links, counts) uses the lighter brand ink on dark.
3. **Display for names, sans for everything else.** Oswald Light only for H1,
   panel/dialog titles and the wordmark; Mona Sans for UI; mono for paths, ids
   and code (OFL stand-ins for Figma's Rules Compressed / Aeonik Fono Pro).
4. **A small, fixed type scale and an AA ink ladder.** Nine sizes, four text inks
   that all pass 4.5:1 on every surface.
5. **Radius by role.** 2 chip, 3 control, 4 card, 6 chat surface, 8 floating,
   9 panel corner.
6. **Rows, not boxes.** Grouped rows in one card with hairline dividers; no card
   in a card; sections separated by space, not rules.
7. **Instant navigation, quiet motion.** Navigation and selection never animate;
   hover paints at once and eases back (120ms); disclosures and popovers 180ms;
   drawers 240ms; nothing moves under reduced motion.
8. **States are derived, not drawn.** Figma draws rest and selected. Hover and
   pressed are the next ink steps, focus is one 2px brand-ink ring, disabled is
   40% opacity — the same rule for every component.

### Responsive (compact, medium, wide)

One renderer serves the desktop window and phones (the browser host), so the language has three
width classes and two breakpoints, defined once in `src/app/redesign/breakpoints.ts` (`$widthClass`,
`widthClassFor`). A custom property cannot feed a media query, so there is no breakpoint token: every
redesign query repeats the literal (`max-width: 639.98px` compact, `max-width: 1023.98px` below wide)
with a comment naming the class. Classic's sidebar dock point is the medium breakpoint; classic is otherwise untouched.

- **Wide (≥ 1024)**: the desktop layout above, pixel for pixel.
- **Medium (640–1023)**: the rail stays; the chat sidebar and page panels leave the layout and open
  as **sheets** from the band's sidebar button over a full-width stage; page columns start at the
  panel inset.
- **Compact (< 640)**: no rail column (`--portal-rail-reserve: 0`). The band is the menu, the title
  and "+" (no Back/Forward: the browser has them), 48px in the browser (44px on touch; native windows
  keep 60, where Electron seats its controls). The menu opens the desktop's left side as one sheet:
  the rail beside the chat sidebar or the page's panel, or the rail alone on a page without one.
  Page insets collapse to 16px; the developer rail has no compact form.
- **Sheets** (`app/shell/shell-sheet.ts`): full height past the rail, `--portal-sheet-width`
  (`min(20rem, 100vw − 3.5rem)`), opaque, over `--portal-surface-scrim`. A tap on the scrim, Esc, or
  any pick (navigation) closes one; focus moves into it and returns to the menu. Sheets sit under
  menus and popovers (`--portal-layer-sheet*`), so a row's menu opens over its sheet.
- **Short (max-height 30rem, `SHORT_QUERY`)**: a landscape phone or a raised keyboard puts the
  composer on one row (attach, editor, send), hides the model row until there is room, and takes the browser's compact band (48, touch 44).
- **Touch** (`(hover: none), (pointer: coarse)` on the browser host, any width): chrome buttons,
  rows, menu items, tabs and page buttons take `--portal-touch-target` (44px); switches and
  checkboxes keep their visual and extend their hit area; text fields never go under
  `--portal-type-field-touch-min` (16px, iOS zoom); hover-only affordances are shown.
- **Floating surfaces** stay inside the window (Radix's available size less a 16px gutter); on
  compact a dialog is the whole window with its footer on the floor, and toasts span the window above
  the composer.
- **Browser chrome** (`app/redesign/browser-chrome.ts`): `theme-color` follows the canvas;
  `viewport-fit=cover` lays the page under the notch, and on a device that reports a safe area the
  app root is inset by it as a whole (body-portalled dialogs read `--portal-safe-*`).

### Artwork

The redesign paints one artwork per app launch behind the whole window (Figma "Prod - Desktop" ›
Brand, frame `16292:10764`: one row per artwork; the onboarding's picker, 18695:18059, adds five).
Dark rotates, in the picker's order, Ascend, Cathedral, Forest, Angel, Sword, Throne and Lattice, then
Wing (the RGB wing), Karborn and Vanilla (the engraved wing as a trace); light rotates its own Ascend
and Vanilla, the only two the Brand page draws in light. `app/redesign/artwork.ts` picks the next one
in that order on every launch (per device, in
localStorage), so two launches in a row never repeat; every window of one launch shares the pick
through the main process's launch id (`hermesDesktop.launchId`), and in a browser each page load
is a launch. A theme switch keeps the same artwork when the other theme draws it, else the next
one it does. The pick is mirrored onto `<html data-artwork-dark/-light>` before the first paint;
classic and the popped-out Browser get none, and the transparent HUD has no canvas to show its on.

`app/redesign/portal-artwork.css` holds the art: Figma's geometry in frame pixels (the 1270×870
Background), scaled to cover the window and centred, plus its ground (`--portal-artwork-ground-*`,
which becomes `--portal-surface-canvas`). Panels are veils over it, Figma's own fills: the stage of
a new chat and a page body `--portal-surface-stage-veil`, a conversation the stronger
`--portal-surface-stage-veil-conversation`, the sidebar kind `--portal-sidebar-panel-background`.
Every painter repeats the art on its own box (`--artwork-paint`, `background-attachment: fixed`)
so nested surfaces never compound a veil; covers that cannot (`--portal-surface-stage`,
`--portal-page-background`) take the veil flattened onto the ground. With a sidebar or page nav
docked (wide), the figure artworks move right by Figma's own amount to stay on the stage; every
image carries bleed past every placement (Ascend repeats across), so no window size ever reaches an
image edge. The panels carry Figma's NOISE effects as small tiling PNGs
(`assets/portal-noise-*.png`, `--artwork-panel-noise`/`--artwork-stage-noise`): the sidebar kind in
both themes, the stage in light. Each is its `feTurbulence` SVG beside it rendered once at 2x: used
directly, the filter is recomputed for every tile the compositor rasters, which made scrolling flash.
Page-wide state a style needs goes on the root as an attribute (`useRootAttribute`), never as
`:root:has(…)`: that selector makes Chromium re-match every `:has()` rule across the document on
each DOM change. Figma's
"01 · Artwork" screens are the canvas layer on its own, not an app state. The one place to choose
the art is the first-time splash's "Make it yours" (Onboarding 18695:18059): it offers the artworks
the current mode draws, and a choice (`$artworkChoice`, a machine-level appearance preference like
the accent) is painted on every later launch instead of the rotation; someone who never chooses keeps
rotating. There is no setting to turn the art off.

### Tokens

`raw.css` holds the only colour literals (primitives: brand, status, danger, the
ink ladder of `--ui-base` alphas). The other files hold roles — what a value is
*for* — and read the primitives. Base blocks are dark; `:not(.dark)` blocks hold
light (a `.dark` block, where a file has one, overrides a base value for dark only); Glass changes
only the canvas (one rule in `color.css`). `bridge.css`
maps the roles onto the names shared components already read (`--ui-text-*`,
`--ui-stroke-*`, `--ui-bg-card`, …), so classic primitives rendered inside the
redesign follow the language without forking. Names that predate the role names
remain as aliases (`--portal-brand-fill` → `--portal-surface-brand`, …) until
their readers move. Component CSS may keep local custom properties only as
aliases of tokens (`--portal-sidebar-hover: var(--portal-raw-ink-4)`).

The tables below are generated from the CSS; do not edit them by hand. Values are the root-level
blocks'; an override under a media query (a width class, a coarse pointer) is noted with its condition.

<!-- design-tokens:begin (generated by scripts/check_desktop_design_tokens.py --write-docs) -->

#### Primitives (`raw.css`): the only colour literals

| Token | Dark | Light | Note |
|---|---|---|---|
| `--portal-raw-blue` | `#0000f2` | ″ | Figma primary/blue: fills of primary actions, toggles, checked states, the active tab underline. |
| `--portal-raw-blue-ink-dark` | `#8585ff` | ″ | The blue lightened to AA for thin marks (rings, links, counts) on navy. |
| `--portal-raw-loading-subtitle-light` | `#565883` | ″ | The loading screen's subtitle (HADESK-464): a cool slate, one step off the ink ladder so the brand headline keeps the eye. The light mode's slate is ~6:1 on #f2f2f2. |
| `--portal-raw-loading-subtitle-dark` | `#9ea0c7` | ″ | The dark mode's slate: ~7.9:1 on the navy (#07071a). |
| `--portal-raw-violet` | `#6d28d9` | ″ | "Make it yours" (Onboarding 18695:18059): the seven other colours the brand gesture can wear, in the swatches' order. Each is a fill, the ink on it, the brand ink on light and the brand ink on navy. Deep fills (violet, pink, red, orange) take white ink and are their own light ink; bright ones (yellow, green, cyan: Figma's secondary colours as drawn) take the navy ink and a darkened light ink. Every set keeps the blue's contrast duties: 4.5:1 for the on-brand ink, the brand ink on every light and dark panel, and the text on a brand selection (portal-accent-contrast.test.ts). |
| `--portal-raw-violet-ink-dark` | `#b79cff` | ″ |  |
| `--portal-raw-pink` | `#b0124f` | ″ |  |
| `--portal-raw-pink-ink-dark` | `#ff80b0` | ″ |  |
| `--portal-raw-red` | `#c40d0d` | ″ |  |
| `--portal-raw-red-ink-light` | `#b00c0c` | ″ |  |
| `--portal-raw-red-ink-dark` | `#ff8080` | ″ |  |
| `--portal-raw-orange-deep` | `#a33f00` | ″ |  |
| `--portal-raw-orange-ink-dark` | `#ff9a52` | ″ |  |
| `--portal-raw-yellow` | `#f2f200` | ″ |  |
| `--portal-raw-yellow-ink-light` | `#666000` | ″ |  |
| `--portal-raw-orb-yellow-light` | `#9e7400` | ″ |  |
| `--portal-raw-green-deep` | `#086b36` | ″ |  |
| `--portal-raw-green-ink-dark` | `#3fd68a` | ″ |  |
| `--portal-raw-cyan` | `#00f2f2` | ″ |  |
| `--portal-raw-cyan-ink-light` | `#00696b` | ″ |  |
| `--portal-raw-navy` | `#0b0b24` | ″ | The ink on a bright fill: the dark canvas navy (--portal-raw-navy-channels). |
| `--portal-raw-accent` | `var(--portal-raw-blue)` | ″ | The accent the brand gesture wears: the blue, or the person's pick (data-portal-accent, below). The navy family (veils, panels, the composer card) stays on the blue whatever the accent. |
| `--portal-raw-accent-on` | `var(--portal-raw-white)` | ″ |  |
| `--portal-raw-accent-ink-light` | `var(--portal-raw-blue)` | ″ |  |
| `--portal-raw-accent-ink-dark` | `var(--portal-raw-blue-ink-dark)` | ″ |  |
| `--portal-raw-white` | `#f2f2f2` | ″ | Figma primary/white: ink on the brand fill. |
| `--portal-raw-pure-white` | `#fff` | ″ |  |
| `--portal-raw-black` | `#000` | ″ |  |
| `--portal-raw-elevated-dark` | `#0d0d1e` | ″ | The floating fill (menus, popovers, dialogs, drawers, toasts): solid in both modes, never see-through (LB-08; Figma 878:6044 #0D0D1E on dark, white on light). |
| `--portal-raw-elevated-light` | `#ffffff` | ″ |  |
| `--portal-raw-thumb-canvas-light` | `#f3f3f6` | ″ | Appearance thumbnails (HADESK-644): the sidebar-view schematic canvas on light and on dark, and the Dark color-mode preview, which keeps its own canvas in both modes so it stays recognizable. |
| `--portal-raw-thumb-canvas-dark` | `#111129` | ″ |  |
| `--portal-raw-thumb-dark-preview` | `#0e0e22` | ″ |  |
| `--portal-raw-floating-dark` | `#202033` | ″ | Opaque navy-charcoal for model picker, filter, provider, effort, and benchmark help floating menus on dark. |
| `--portal-raw-green` | `#00f279` | ″ | Figma secondary/green (live dots and gradients); at .6 it is the connected / online ink on dark (1089:8305). |
| `--portal-raw-green-60` | `color-mix(in srgb, var(--portal-raw-green) 60%, transparent)` | ″ |  |
| `--portal-raw-mint-deep` | `#0f6d4a` | ″ | Connected / online ink on light: the green darkened to AA. |
| `--portal-raw-badge-green` | `#007a3d` | ″ | Status labels (redesign/status-label.css): each semantic pair is chosen for ≥ 4.5:1 between its ink and fill in both modes, computed in status-label.test.tsx. Dark wears the solid pill with white (or amber-on-brown) ink; light wears the pale tint with the deepened ink. |
| `--portal-raw-badge-green-tint` | `#e6f4ec` | ″ |  |
| `--portal-raw-badge-red` | `#b42318` | ″ |  |
| `--portal-raw-badge-red-tint` | `#fdecec` | ″ |  |
| `--portal-raw-badge-amber-deep` | `#5c3b00` | ″ |  |
| `--portal-raw-amber` | `#f2c230` | ″ |  |
| `--portal-raw-badge-amber` | `#8a4b00` | ″ |  |
| `--portal-raw-badge-amber-tint` | `#fff4e0` | ″ |  |
| `--portal-raw-badge-neutral-strong` | `#2b2b3d` | ″ |  |
| `--portal-raw-badge-neutral-ink` | `#e8e8f0` | ″ |  |
| `--portal-raw-badge-neutral-ink-strong` | `#3f3f46` | ″ |  |
| `--portal-raw-badge-neutral-tint` | `#ececef` | ″ |  |
| `--portal-raw-msg-chip-good-fill` | `#005a2e` | ″ | Messaging platform status chips (HADESK-411, Figma 2937:10668): the dark-mode solid pills. |
| `--portal-raw-msg-chip-good-ink` | `#e2f5ea` | ″ |  |
| `--portal-raw-msg-chip-warn-fill` | `#4d4a00` | ″ |  |
| `--portal-raw-msg-chip-warn-ink` | `#faf6c8` | ″ |  |
| `--portal-raw-msg-chip-attention-fill` | `#6b4000` | ″ |  |
| `--portal-raw-msg-chip-attention-ink` | `#fdf0dc` | ″ |  |
| `--portal-raw-msg-chip-danger-fill` | `#931a25` | ″ |  |
| `--portal-raw-msg-chip-danger-ink` | `#fce7e8` | ″ |  |
| `--portal-raw-msg-chip-neutral-fill` | `#4a4a55` | ″ |  |
| `--portal-raw-msg-chip-neutral-ink` | `#ededf0` | ″ |  |
| `--portal-raw-orange` | `#f27900` | ″ | Figma secondary/orange: pending and warning. |
| `--portal-raw-danger` | `#a22a20` | ″ | Danger fill and stroke (877:4212, 878:7066, 1038:7836) and its soft status text (877:4312). |
| `--portal-raw-danger-soft` | `#cc8a84` | ″ |  |
| `--portal-raw-danger-bright` | `#ff7373` | ″ | The danger label on dark (1038:7836): bright enough for 4.5:1 on the danger tint. |
| `--portal-raw-spectrum-red` | `#aa1515` | ″ | The composer's spectrum edge (906:19872). |
| `--portal-raw-spectrum-yellow` | `#ddd61c` | ″ |  |
| `--portal-raw-gray` | `#797979` | ″ | The neutral of a hovered sidebar row's gradient (1089:8351): the selected row's brand ramp in grayscale. |
| `--portal-raw-navy-channels` | `11 11 36` | ″ | The HUD's transcript sheet: the dark canvas navy as channels, laid at the HUD's own alphas (styles.css). Always dark, in both modes: its ink is white over someone else's window. |
| `--portal-raw-shadow-4` | `rgb(0 0 0 / 0.04)` | ″ | Shadow inks. |
| `--portal-raw-shadow-8` | `rgb(0 0 0 / 0.08)` | ″ |  |
| `--portal-raw-shadow-20` | `rgb(0 0 0 / 0.2)` | ″ |  |
| `--portal-raw-shadow-50` | `rgb(0 0 0 / 0.5)` | ″ |  |
| `--portal-raw-highlight-5` | `rgb(255 255 255 / 0.05)` | ″ | The workspace frame's top highlight (16292:14463): white at .05. |
| `--portal-raw-shadow-navy-10` | `rgb(18 20 38 / 0.1)` | ″ | Light's workspace frame shadow ink (16292:23801): a navy at .1. |
| `--portal-raw-ink-2` | `color-mix(in srgb, var(--ui-base) 2%, transparent)` | ″ | The ink ladder (LANGUAGE §1.1): Figma's light/2, 5, 10, 40 plus the page steps 3, 4, 8, 14, 22, 28 and the rail's 7 (hover) and 60 (rest ink). No other neutral alpha belongs to the language; the off-ladder steps still in use are listed in color.css and the "Still to unify" table. |
| `--portal-raw-ink-3` | `color-mix(in srgb, var(--ui-base) 3%, transparent)` | ″ |  |
| `--portal-raw-ink-4` | `color-mix(in srgb, var(--ui-base) 4%, transparent)` | ″ |  |
| `--portal-raw-ink-5` | `color-mix(in srgb, var(--ui-base) 5%, transparent)` | ″ |  |
| `--portal-raw-ink-7` | `color-mix(in srgb, var(--ui-base) 7%, transparent)` | ″ |  |
| `--portal-raw-ink-8` | `color-mix(in srgb, var(--ui-base) 8%, transparent)` | ″ |  |
| `--portal-raw-ink-10` | `color-mix(in srgb, var(--ui-base) 10%, transparent)` | ″ |  |
| `--portal-raw-ink-14` | `color-mix(in srgb, var(--ui-base) 14%, transparent)` | ″ |  |
| `--portal-raw-ink-20` | `color-mix(in srgb, var(--ui-base) 20%, transparent)` | ″ |  |
| `--portal-raw-ink-22` | `color-mix(in srgb, var(--ui-base) 22%, transparent)` | ″ |  |
| `--portal-raw-ink-28` | `color-mix(in srgb, var(--ui-base) 28%, transparent)` | ″ |  |
| `--portal-raw-ink-40` | `color-mix(in srgb, var(--ui-base) 40%, transparent)` | ″ |  |
| `--portal-raw-ink-50` | `color-mix(in srgb, var(--ui-base) 50%, transparent)` | ″ |  |
| `--portal-raw-ink-60` | `color-mix(in srgb, var(--ui-base) 60%, transparent)` | ″ |  |
| `--portal-raw-ink-85` | `color-mix(in srgb, var(--ui-base) 85%, transparent)` | ″ | The simplified composer's waveform and its high-contrast CTA (HADESK-378): the dictation bars rest at 60 and read 85 once hot; Talk / Stop fill with 90. |
| `--portal-raw-ink-90` | `color-mix(in srgb, var(--ui-base) 90%, transparent)` | ″ |  |
| `--portal-raw-voice-halo` | `rgb(214 40 110 / 0.28)` | ″ | The Talk to Hermes avatar's halo (HADESK-378): the prototype's pink, at .28, blurred under the face. The one literal the composer needed. |
| `--portal-raw-brand-8` | `color-mix(in srgb, var(--portal-raw-accent) 8%, transparent)` | ″ | Brand tints, in the accent: row selection 8, info banner 10, light brand selection 12, dark brand selection 25, info banner stroke 60. |
| `--portal-raw-brand-10` | `color-mix(in srgb, var(--portal-raw-accent) 10%, transparent)` | ″ |  |
| `--portal-raw-brand-12` | `color-mix(in srgb, var(--portal-raw-accent) 12%, transparent)` | ″ |  |
| `--portal-raw-brand-25` | `color-mix(in srgb, var(--portal-raw-accent) 25%, transparent)` | ″ |  |
| `--portal-raw-brand-60` | `color-mix(in srgb, var(--portal-raw-accent) 60%, transparent)` | ″ |  |
| `--portal-raw-danger-8` | `color-mix(in srgb, var(--portal-raw-danger) 8%, transparent)` | ″ | Danger tints (1038:7836): the tint 8, its hover and pressed steps 14 and 20, the stroke 50. |
| `--portal-raw-danger-14` | `color-mix(in srgb, var(--portal-raw-danger) 14%, transparent)` | ″ |  |
| `--portal-raw-danger-20` | `color-mix(in srgb, var(--portal-raw-danger) 20%, transparent)` | ″ |  |
| `--portal-raw-danger-50` | `color-mix(in srgb, var(--portal-raw-danger) 50%, transparent)` | ″ |  |
| `--portal-raw-agent-idle-from` | `rgb(135 145 255 / 0.08)` | ″ | The sidebar's agent cards and open chat (HADESK-861 "After B"): the dark palette's cool lavender veil for a resting agent, the brand's Cobalt ramp for the open chat, and the deeper solid Bot Mode cobalt when that agent's own Bot Chat is the focused tab. The rims are the same inks one step brighter than each fill so the card separates from the panel. |
| `--portal-raw-agent-idle-to` | `rgb(255 255 255 / 0.035)` | ″ |  |
| `--portal-raw-agent-idle-rim` | `rgb(165 172 255 / 0.2)` | ″ |  |
| `--portal-raw-agent-idle-highlight` | `rgb(190 196 255 / 0.09)` | ″ |  |
| `--portal-raw-agent-chat-from` | `rgb(64 72 255 / 0.28)` | ″ |  |
| `--portal-raw-agent-chat-to` | `rgb(44 50 195 / 0.18)` | ″ |  |
| `--portal-raw-agent-chat-rim` | `rgb(133 138 255 / 0.42)` | ″ |  |
| `--portal-raw-agent-bot-from` | `#2727b8` | ″ |  |
| `--portal-raw-agent-bot-to` | `#191a78` | ″ |  |
| `--portal-raw-agent-bot-rim` | `rgb(133 138 255 / 0.55)` | ″ |  |
| `--portal-raw-slate-selected` | `#1f202c` | ″ | The open chat's Solid Slate (HADESK-861 "After B"): a brand-free pill that sits above the agent card without borrowing the accent, with the spec's top highlight, rim and drop. |
| `--portal-raw-slate-selected-highlight` | `color-mix(in srgb, var(--portal-raw-white) 14%, transparent)` | ″ |  |
| `--portal-raw-slate-selected-shadow` | `color-mix(in srgb, var(--portal-raw-black) 45%, transparent)` | ″ |  |

#### Colour roles (`color.css`)

| Token | Dark | Light | Note |
|---|---|---|---|
| `--portal-surface-tint` | `var(--portal-raw-blue)` | ″ | The one tint the dark surfaces mix in. The Portal skin paints Figma's navy with it; a custom skin clears it so its own theme supplies an untinted surface (see [data-custom-skin] below). Keeping it a token is what lets the default dark mode stay mathematically identical to Figma while every other theme paints clean. |
| `--portal-surface-brand` | `var(--portal-raw-accent)` | ″ | Brand, in the accent (blue unless the person picked another). The fill is the same in every theme and mode, and so is the ink on it (white, or the navy on a bright accent); thin rings, underlines and small brand text use the brand ink, which lightens on dark canvases and darkens on light ones for contrast. |
| `--portal-text-on-brand` | `var(--portal-raw-accent-on)` | ″ |  |
| `--portal-loading-subtitle` | `var(--portal-raw-loading-subtitle-dark)` | `var(--portal-raw-loading-subtitle-light)` | The loading screen's subtitle (HADESK-464): the slate for this mode (see raw.css). |
| `--portal-surface-brand-hover` | `color-mix(in srgb, var(--portal-surface-brand) 86%, var(--ui-base))` | ″ | A brand-filled card under the pointer (the sidebar's Create an Account): a step toward the ink. |
| `--portal-text-brand` | `var(--portal-raw-accent-ink-dark)` | `var(--portal-raw-accent-ink-light)` |  |
| `--portal-thumb-canvas` | `var(--portal-raw-thumb-canvas-dark)` | `var(--portal-raw-thumb-canvas-light)` | Appearance thumbnails (settings/appearance-thumbnails.css, HADESK-644): canvas, the schematic's row pills and their stroke, its strong and quiet bars, the unselected frame and the selected one (brand ink: AA on either canvas) with its soft ring. |
| `--portal-thumb-pill` | `var(--portal-raw-highlight-5)` | `var(--portal-raw-pure-white)` |  |
| `--portal-thumb-stroke` | `var(--portal-raw-ink-14)` | `color-mix(in srgb, var(--ui-base) 12%, transparent)` |  |
| `--portal-thumb-bar-strong` | `color-mix(in srgb, var(--ui-base) 24%, transparent)` | `var(--portal-raw-ink-22)` |  |
| `--portal-thumb-bar` | `var(--portal-raw-ink-14)` | `color-mix(in srgb, var(--ui-base) 12%, transparent)` |  |
| `--portal-thumb-frame` | `var(--portal-raw-ink-14)` | `color-mix(in srgb, var(--ui-base) 12%, transparent)` |  |
| `--portal-thumb-frame-selected` | `var(--portal-text-brand)` | ″ |  |
| `--portal-thumb-ring-selected` | `color-mix(in srgb, var(--portal-text-brand) 25%, transparent)` | `color-mix(in srgb, var(--portal-text-brand) 10%, transparent)` |  |
| `--portal-composer-fill` | `color-mix( in srgb, var(--portal-raw-pure-white) 8%, color-mix( in srgb, var(--portal-surface-tint) 10%, color-mix(in srgb, var(--portal-raw-black) 80%, var(--ui-chat-surface-background)) ) )` | `color-mix(in srgb, var(--portal-raw-pure-white) 98%, var(--ui-chat-surface-background))` | The composer card (msg 16292:15670): white .05 / blue .10 / black .80 at .94, flattened onto the stage so the transcript never shows through. Figma's card lets 6% of the art through, which lifts it to #171635 on Wing; the opaque card takes white .08 to land there. Light draws it white (16292:27185). Its resting prompt is the card's heading line (16292:15681), a step back from typed text. |
| `--portal-composer-prompt-ink` | `var(--portal-text-tertiary)` | ″ |  |
| `--portal-composer-cta-fill` | `var(--portal-raw-ink-90)` | ″ | The composer's high-contrast CTA circle: Talk, Stop and the dictation strip's insert. Ink at .9 carrying the card's own colour — black-on-white in light, white-on-navy in dark (HADESK-378). |
| `--portal-composer-cta-ink` | `var(--portal-composer-fill)` | ″ |  |
| `--portal-surface-brand-selected` | `var(--portal-raw-brand-25)` | `var(--portal-raw-brand-12)` | Brand selection: selected destinations, segments, scope chips, choice tiles and the DEFAULT / RUNNING chips (856:3444, 1036:7318). |
| `--portal-spectrum-red` | `var(--portal-raw-spectrum-red)` | ″ |  |
| `--portal-spectrum-yellow` | `var(--portal-raw-spectrum-yellow)` | ″ |  |
| `--portal-text-primary` | `var(--ui-base)` | ″ | Text ladder. Figma steps ink 1 / .8 / .6 / .5 / .4 / .3, but .4 and .3 fail AA for the 12-13px meta and labels that use them, so the ladder's floor is 60% ink: the least alpha that keeps readable text at every real surface (sidebar, stage, page canvas, cards, popovers, selected rows), with the rungs above spaced by contrast rather than alpha (LB-08). |
| `--portal-text-secondary` | `color-mix(in srgb, var(--ui-base) 70%, transparent)` | `color-mix(in srgb, var(--ui-base) 80%, transparent)` |  |
| `--portal-text-tertiary` | `color-mix(in srgb, var(--ui-base) 64%, transparent)` | `color-mix(in srgb, var(--ui-base) 72%, transparent)` |  |
| `--portal-text-quaternary` | `color-mix(in srgb, var(--ui-base) 60%, transparent)` | `color-mix(in srgb, var(--ui-base) 64%, transparent)` |  |
| `--portal-tray-unread-icon` | `var(--portal-raw-violet-ink-dark)` | `var(--portal-raw-violet)` | Notifications tray badges (HADESK-1076): unread is violet ink on a violet tile, read is neutral ink on a neutral tile. Both pairs clear 4.5:1 against the card in each mode. |
| `--portal-tray-unread-bg` | `color-mix(in srgb, var(--portal-raw-violet) 26%, transparent)` | `color-mix(in srgb, var(--portal-raw-violet) 12%, transparent)` |  |
| `--portal-tray-read-icon` | `var(--portal-text-tertiary)` | ″ |  |
| `--portal-tray-read-bg` | `color-mix(in srgb, var(--ui-base) 8%, transparent)` | `color-mix(in srgb, var(--ui-base) 6%, transparent)` |  |
| `--portal-breadcrumb-ink` | `color-mix(in srgb, var(--ui-base) 60%, transparent)` | ″ | A page's breadcrumb trail (HADESK-387): 60% ink at rest, its parent steps 90% ink and underlined under the pointer, the current page plain text at the trail's own ink. |
| `--portal-breadcrumb-link-ink` | `color-mix(in srgb, var(--ui-base) 90%, transparent)` | ″ |  |
| `--portal-page-description-ink` | `color-mix(in srgb, var(--ui-base) 72%, transparent)` | ″ | The one-line description under a page's H1 (HADESK-387): 72% ink, the same on every page. |
| `--portal-text-quiet-opacity` | `0.6` | `0.64` | The floor as a layer opacity, for a live line that dims as a whole: full-ink regular text quieted by opacity, not a pale ink stacked under a fade (the working row, design review 2026-11-17). Never below 60%: a dimmer line stops being readable (LB-08). |
| `--portal-backdrop-opacity` | `0.8` | ″ | What the rest of the first-time splash fades to while one of its rows is lit (Figma 18924:28709, 18924:28895: everything but that row dims by a fifth): one value for the card's dimmed ink and, inverted, the navigation veil laid around the place the row points at. |
| `--portal-surface-canvas` | `var(--portal-skin-window, var(--ui-bg-chrome))` | `var(--portal-skin-window, color-mix(in srgb, var(--ui-base) 5%, var(--ui-bg-chrome)))` | Window canvas (rails, titlebar band): the skin's own canvas, else its chrome. Under the launch's artwork (portal-artwork.css) it is that artwork's ground instead. |
| `--portal-artwork-ground-vanilla` | `color-mix( in srgb, var(--portal-raw-pure-white) 2%, color-mix( in srgb, var(--portal-raw-black) 94%, color-mix(in srgb, var(--portal-surface-tint) 20%, var(--portal-raw-navy)) ) )` | ″ | The artworks' grounds (Prod - Desktop › Brand 16291:10506, each row's Background fill): brand blue under black .94 and white .05 (Vanilla 16292:10768), black .90 (Wing 16292:13812), black .96 (Angel 16292:17116, Ascend 16292:20301); Karborn lays black .98 on the blue and lightens it with a blue .10 filter (16292:35757). Light paints #f2f2f2 under both of its artworks (16292:26683). HADESK-861 "After B" darkens the rail's default (Vanilla / no artwork) ground to white .02 / black .94 / the brand tint at .20 over the navy, the first rung of the three-column ladder. |
| `--portal-artwork-ground-wing` | `color-mix( in srgb, var(--portal-raw-pure-white) 5%, color-mix(in srgb, var(--portal-raw-black) 90%, var(--portal-surface-tint)) )` | ″ |  |
| `--portal-artwork-ground-photo` | `color-mix( in srgb, var(--portal-raw-pure-white) 5%, color-mix(in srgb, var(--portal-raw-black) 96%, var(--portal-surface-tint)) )` | ″ |  |
| `--portal-artwork-ground-karborn` | `color-mix( in srgb, var(--portal-surface-tint) 10%, color-mix(in srgb, var(--portal-raw-black) 98%, var(--portal-surface-tint)) )` | ″ |  |
| `--portal-artwork-ground-light` | `var(--portal-raw-white)` | ″ |  |
| `--portal-surface-stage-veil` | `color-mix( in srgb, var(--portal-raw-pure-white) 5%, color-mix(in srgb, var(--portal-raw-black) 85%, color-mix(in srgb, var(--portal-surface-tint) 35%, transparent)) )` | `color-mix(in srgb, var(--portal-raw-pure-white) 80%, transparent)` | Panels over the artwork are veils, Figma's three-layer fills (top layer first), so the art reads through each at its own strength: navy, the brand blue under black, where the previous design put chat on a neutral (white 5% on black). The stage of a new chat and a page body (Panel/flexible 16292:18060, 16292:19906): white .05 / black .85 / blue .35 (HADESK-861 "After B": the stage's #0D0D1C rung, shared by Settings and Connections bodies). |
| `--portal-surface-stage-veil-conversation` | `color-mix( in srgb, var(--portal-raw-pure-white) 5%, color-mix(in srgb, var(--portal-raw-black) 85%, color-mix(in srgb, var(--portal-surface-tint) 35%, transparent)) )` | `color-mix( in srgb, var(--portal-raw-black) 2%, color-mix(in srgb, var(--portal-raw-pure-white) 96%, transparent) )` | A conversation strengthens it to focus the transcript (05 · Workspace/Chat 16292:18949): white .05 / black .85 / blue .35 (HADESK-861 "After B"). |
| `--portal-surface-stage` | `color-mix( in srgb, var(--portal-raw-pure-white) 5%, color-mix( in srgb, var(--portal-raw-black) 85%, color-mix(in srgb, var(--portal-surface-tint) 35%, var(--portal-surface-canvas)) ) )` | `color-mix( in srgb, var(--portal-raw-black) 2%, color-mix(in srgb, var(--portal-raw-pure-white) 96%, var(--portal-surface-canvas)) )` | The stage flattened onto the canvas: what covers inside a conversation paint (the docked composer's floor, overlays on the transcript) where the art itself is not repainted. |
| `--portal-sidebar-background` | `color-mix( in srgb, var(--portal-raw-pure-white) 2%, color-mix( in srgb, var(--portal-raw-black) 85%, color-mix(in srgb, var(--portal-surface-tint) 30%, var(--portal-surface-canvas)) ) )` | `color-mix(in srgb, var(--portal-raw-pure-white) 98%, var(--portal-surface-canvas))` | The chat sidebar's opaque fill (the shared sidebar surface, sheets): its veil flattened onto the canvas. HADESK-861 "After B": white .02 / black .85 / blue .30 — the sidebar's #0A0A17 rung, between the rail and the stage. |
| `--portal-page-background` | `color-mix( in srgb, var(--portal-raw-pure-white) 5%, color-mix( in srgb, var(--portal-raw-black) 85%, color-mix(in srgb, var(--portal-surface-tint) 35%, var(--portal-surface-canvas)) ) )` | `color-mix(in srgb, var(--portal-raw-pure-white) 80%, var(--portal-surface-canvas))` | Routed pages lay their nav and body on the window canvas like chat (06 · Settings/Account 16292:19723): the band shows the art, the body is the new chat's stage, flattened here for what covers it. HADESK-861 "After B" keeps Settings, Connections and every page body on the stage's rung. |
| `--portal-page-sidebar-background` | `var(--portal-sidebar-background)` | ″ |  |
| `--portal-surface-collection` | `color-mix( in srgb, var(--portal-raw-pure-white) 2%, color-mix(in srgb, var(--portal-raw-black) 65%, color-mix(in srgb, var(--portal-surface-tint) 10%, transparent)) )` | `color-mix(in srgb, var(--portal-raw-black) 5%, transparent)` | A collection's cards and table on a page body (Library 1163:18113, 1163:18155): white .02 / black .50 / blue .10 over the stage. |
| `--portal-surface-elevated` | `var(--portal-raw-elevated-dark)` | `var(--portal-raw-elevated-light)` | Menus, popovers, dialogs, drawers, toasts: the solid floating fill (#0D0D1E on dark, #FFFFFF on light). Solid, never see-through (LB-08). |
| `--portal-surface-floating` | `var(--portal-raw-floating-dark)` | `var(--portal-surface-elevated)` | Model picker, filter, provider, effort, and help floating menus: opaque #202033 on dark, elevated white on light. |
| `--portal-surface-card` | `color-mix( in srgb, var(--portal-raw-pure-white) 7%, color-mix(in srgb, var(--portal-raw-black) 55%, color-mix(in srgb, var(--portal-surface-tint) 20%, transparent)) )` | `color-mix(in srgb, var(--portal-raw-black) 5%, transparent)` | Cards of grouped rows (1036:7576, 18563:9589): HADESK-861 "After B" lifts them off the page as content groups — white .07 / black .55 / blue .20, no outer rim. |
| `--portal-settings-card` | `var(--portal-surface-card)` | `color-mix(in srgb, var(--portal-raw-black) 5%, transparent)` | Global Settings' and Connections' cards share that lifted fill (18563:9589); their dividers light/10 and section heads at .8 ink. |
| `--portal-settings-divider` | `var(--portal-raw-ink-10)` | ″ |  |
| `--portal-welcome-card` | `color-mix( in srgb, var(--portal-raw-pure-white) 2%, color-mix(in srgb, var(--portal-raw-black) 60%, color-mix(in srgb, var(--portal-surface-tint) 20%, transparent)) )` | `color-mix(in srgb, var(--portal-raw-pure-white) 85%, transparent)` | The first-time splash's cards (Onboarding 18695:17163 "Information", the artwork cards): white .02 / black .60 / blue .20 over the stage. |
| `--portal-surface-brand-card` | `var(--portal-raw-brand-10)` | ″ | Hermes' answer to a message held until sign up (18695:18641): the accent at 10%. |
| `--portal-badge-ok-fill` | `var(--portal-raw-badge-green)` | `var(--portal-raw-badge-green-tint)` | Status labels (redesign/status-label.tsx): dark wears the solid pill with crisp ink, light the pale tint with the deepened ink; every pair is ≥ 4.5:1 in both modes, computed in status-label.test.tsx. The waiting names are the settings and agent badges' aliases. |
| `--portal-badge-ok-ink` | `var(--portal-raw-pure-white)` | `var(--portal-raw-badge-green)` |  |
| `--portal-badge-error-fill` | `var(--portal-raw-badge-red)` | `var(--portal-raw-badge-red-tint)` |  |
| `--portal-badge-error-ink` | `var(--portal-raw-pure-white)` | `var(--portal-raw-badge-red)` |  |
| `--portal-badge-warn-fill` | `var(--portal-raw-badge-amber-deep)` | `var(--portal-raw-badge-amber-tint)` |  |
| `--portal-badge-warn-ink` | `var(--portal-status-attention)` | ″ |  |
| `--portal-badge-neutral-fill` | `var(--portal-raw-badge-neutral-strong)` | `var(--portal-raw-badge-neutral-tint)` |  |
| `--portal-badge-neutral-ink` | `var(--portal-raw-badge-neutral-ink)` | `var(--portal-raw-badge-neutral-ink-strong)` |  |
| `--portal-badge-waiting-fill` | `var(--portal-badge-warn-fill)` | ″ |  |
| `--portal-badge-waiting-ink` | `var(--portal-badge-warn-ink)` | ″ |  |
| `--portal-choice-rim` | `color-mix(in srgb, var(--portal-raw-black) 80%, transparent)` | `color-mix(in srgb, var(--portal-raw-pure-white) 80%, transparent)` | The dark rim inside a colour swatch and a chosen artwork card (18695:18079): black .80. |
| `--portal-settings-section-ink` | `color-mix(in srgb, var(--ui-base) 80%, transparent)` | ″ |  |
| `--portal-settings-link` | `var(--portal-raw-ink-5)` | ″ | The column's Agent settings card (16292:16428): light/5. |
| `--portal-surface-selected` | `var(--portal-raw-ink-10)` | ″ | Neutral selection: list rows, nav rows (1036:7409), with --portal-stroke-selected. |
| `--portal-surface-row-hover` | `var(--portal-raw-ink-7)` | ″ | A row under the pointer on a panel, the stage or a card: hover 7%, selected 10%, one level per state everywhere (LB-08). |
| `--portal-surface-skeleton` | `var(--portal-raw-ink-8)` | ″ | Content still loading (skeleton bars, tiles and rows): one quiet ink block on any surface. |
| `--portal-surface-chrome` | `color-mix( in srgb, var(--portal-raw-pure-white) 5%, color-mix(in srgb, var(--portal-raw-black) 60%, color-mix(in srgb, var(--portal-surface-tint) 20%, transparent)) )` | `color-mix(in srgb, var(--portal-raw-pure-white) 20%, transparent)` | 30px chrome buttons and the session pill: the band's navy tile, white .05 / black .60 / blue .20 (16292:15285, 16292:15297), the glyph at .4; hover and pressed brighten a step each. |
| `--portal-surface-chrome-hover` | `color-mix( in srgb, var(--portal-raw-pure-white) 8%, color-mix(in srgb, var(--portal-raw-black) 60%, color-mix(in srgb, var(--portal-surface-tint) 30%, transparent)) )` | `var(--portal-raw-ink-5)` |  |
| `--portal-surface-chrome-pressed` | `color-mix( in srgb, var(--portal-raw-pure-white) 10%, color-mix(in srgb, var(--portal-raw-black) 60%, color-mix(in srgb, var(--portal-surface-tint) 40%, transparent)) )` | `var(--portal-raw-ink-10)` |  |
| `--portal-text-chrome` | `var(--portal-raw-ink-40)` | `color-mix(in srgb, var(--ui-base) 48%, transparent)` |  |
| `--portal-status-chip-fill` | `var(--portal-surface-chrome)` | `color-mix(in srgb, var(--portal-raw-pure-white) 60%, transparent)` | The status bar's chips (tab 1262:39845): the band's chrome tile in dark, white .6 in light. |
| `--portal-hud-ink-user` | `color-mix(in srgb, var(--portal-raw-blue-ink-dark) 55%, var(--portal-raw-pure-white))` | ″ | Your own lines in the HUD's transcript: the brand ink lightened to body-text contrast on its navy sheet. One value in both modes; the sheet is always dark. |
| `--portal-rail-fill` | `transparent` | ″ | The global rail's buttons (Figma 2366:20518): no fill at rest (canvas shows through), 60% rest ink, 7% fill on hover, and 10% fill with full ink when selected. |
| `--portal-rail-fill-hover` | `var(--portal-raw-ink-7)` | ″ |  |
| `--portal-rail-fill-selected` | `var(--portal-raw-ink-10)` | ″ |  |
| `--portal-rail-ink` | `var(--portal-raw-ink-60)` | ″ |  |
| `--portal-rail-ink-selected` | `var(--portal-text-primary)` | ″ |  |
| `--portal-panel-action` | `var(--portal-raw-ink-5)` | `var(--portal-raw-ink-2)` | A list panel's start row (New agent, New routine) wears New chat's slab (16292:15511): light/5, no rim; dark/2 on light. |
| `--portal-panel-action-hover` | `var(--portal-raw-ink-8)` | `var(--portal-raw-ink-5)` |  |
| `--portal-surface-control` | `var(--portal-raw-ink-5)` | `var(--portal-raw-ink-3)` | Secondary and icon buttons (877:4189) at rest, hover and pressed: one ink step each. |
| `--portal-surface-control-hover` | `var(--portal-raw-ink-8)` | `var(--portal-raw-ink-5)` |  |
| `--portal-surface-control-pressed` | `var(--portal-raw-ink-10)` | `var(--portal-raw-ink-8)` |  |
| `--portal-surface-field` | `var(--portal-raw-ink-4)` | `var(--portal-raw-ink-2)` | Inputs, search, segmented tracks (895:9670). |
| `--portal-surface-select` | `var(--portal-raw-ink-8)` | `var(--portal-raw-ink-4)` | Select triggers (856:3456). |
| `--portal-surface-floating-hover` | `var(--portal-raw-ink-7)` | ″ | A menu item under the pointer, on the elevated surface. |
| `--portal-surface-scrim` | `var(--portal-raw-shadow-50)` | `var(--portal-raw-shadow-20)` | The modal scrim: a plain dim, never a blur. |
| `--portal-surface-danger-solid` | `var(--portal-raw-danger)` | ″ | Danger, one family (1038:7836). The confirm of a destructive dialog (878:7066) is the solid slab with white ink (7.3:1); every other destructive mark (outline buttons, menu items, banners) is the 8% tint with a 50% stroke and the danger ink, which keeps 4.5:1 on that tint: #FF7373 on dark (≈7:1), the slab's own red on light (≈6:1). |
| `--portal-text-on-danger` | `var(--portal-raw-pure-white)` | ″ |  |
| `--portal-surface-danger` | `var(--portal-raw-danger-8)` | ″ |  |
| `--portal-surface-danger-hover` | `var(--portal-raw-danger-14)` | ″ |  |
| `--portal-surface-danger-pressed` | `var(--portal-raw-danger-20)` | ″ |  |
| `--portal-stroke-danger` | `var(--portal-raw-danger-50)` | ″ |  |
| `--portal-text-danger` | `var(--portal-raw-danger-bright)` | `var(--portal-raw-danger)` |  |
| `--portal-stroke-hairline` | `var(--portal-raw-ink-10)` | ″ | Strokes. Card edges, the panel-to-stage edge, page footer rules (1038:7803). |
| `--portal-stroke-divider` | `var(--portal-raw-ink-10)` | ″ | Between rows inside a card and under the page tabs (877:4229, 1038:7499): one level, 10% (LB-08). |
| `--portal-stroke-edge` | `var(--portal-raw-ink-10)` | ″ | The chat sidebar's edge and header rule (Var1 147:7470: light/10). |
| `--portal-stroke-control` | `color-mix(in srgb, var(--ui-base) 18%, transparent)` | `color-mix(in srgb, var(--ui-base) 26%, transparent)` |  |
| `--portal-stroke-field` | `color-mix(in srgb, var(--ui-base) 24%, transparent)` | `color-mix(in srgb, var(--ui-base) 32%, transparent)` |  |
| `--portal-stroke-strong` | `var(--portal-raw-ink-28)` | ″ | Selects, checkbox and radio at rest. |
| `--portal-stroke-selected` | `var(--portal-raw-ink-5)` | ″ |  |
| `--portal-stroke-floating` | `var(--portal-raw-ink-10)` | ″ |  |
| `--portal-stroke-floating-menu` | `var(--portal-raw-ink-14)` | ″ | 1px 14%-ink perimeter stroke for model picker, filter, provider, effort, and help floating menus. |
| `--portal-status-online` | `var(--portal-raw-green-60)` | `var(--portal-raw-mint-deep)` | Status inks, one set for the whole redesign (sidebar machines, dots, chips, page status text): online is secondary/green at .6 (1089:8305, the newest sidebar), pending Figma's orange, failed its soft red; each passes 4.5:1 on its mode's panels. |
| `--portal-status-pending` | `var(--portal-raw-orange)` | `color-mix(in srgb, var(--portal-raw-orange) 70%, var(--portal-raw-black))` |  |
| `--portal-status-attention` | `var(--portal-raw-amber)` | `var(--portal-raw-badge-amber)` |  |
| `--portal-status-error-ink` | `var(--portal-raw-danger-soft)` | `var(--portal-raw-danger)` |  |
| `--portal-badge-online-fill` | `color-mix(in srgb, var(--portal-status-online) 12%, transparent)` | ″ | Status badges (components/ui/badge.tsx success / warn): the status ink on a tint of itself, so each mode's ink brings its own tint. |
| `--portal-badge-pending-fill` | `color-mix(in srgb, var(--portal-status-pending) 12%, transparent)` | ″ |  |
| `--portal-surface-alert` | `var(--portal-raw-ink-2)` | ″ | Alerts (components/ui/alert.tsx): the redesign card, ink 2 under an ink 5 hairline; the variant speaks through its icon's status ink only. |
| `--portal-stroke-alert` | `var(--portal-raw-ink-5)` | ″ |  |
| `--portal-surface-keycap` | `var(--portal-raw-ink-4)` | ″ | Keycaps (components/ui/kbd.tsx and the New agent row, 1038:7401): ink 4 under a 1px ink 14 rim. |
| `--portal-stroke-keycap` | `var(--portal-raw-ink-14)` | ″ |  |
| `--portal-pr-merged-ink` | `var(--portal-raw-violet-ink-dark)` | `var(--portal-raw-violet)` | GitHub pull-request state inks (chat PR link chips and their hover card): merged violet, open green, closed red, draft the muted tertiary ink; each is the swatch set's AA ink for its mode. |
| `--portal-pr-open-ink` | `var(--portal-raw-green-ink-dark)` | `var(--portal-raw-green-deep)` |  |
| `--portal-pr-closed-ink` | `var(--portal-raw-red-ink-dark)` | `var(--portal-raw-red-ink-light)` |  |
| `--portal-pr-draft-ink` | `var(--portal-text-tertiary)` | ″ |  |
| `--msg-chip-good-fill` | `var(--portal-raw-msg-chip-good-fill)` | `var(--portal-raw-badge-green-tint)` | Messaging platform status chips (HADESK-411, Figma 2937:10668). |
| `--msg-chip-good-ink` | `var(--portal-raw-msg-chip-good-ink)` | `var(--portal-raw-badge-green)` |  |
| `--msg-chip-warn-fill` | `var(--portal-raw-msg-chip-warn-fill)` | `var(--portal-raw-badge-amber-tint)` |  |
| `--msg-chip-warn-ink` | `var(--portal-raw-msg-chip-warn-ink)` | `var(--portal-raw-badge-amber)` |  |
| `--msg-chip-attention-fill` | `var(--portal-raw-msg-chip-attention-fill)` | `var(--portal-raw-badge-amber-tint)` |  |
| `--msg-chip-attention-ink` | `var(--portal-raw-msg-chip-attention-ink)` | `var(--portal-raw-badge-amber)` |  |
| `--msg-chip-danger-fill` | `var(--portal-raw-msg-chip-danger-fill)` | `var(--portal-raw-badge-red-tint)` |  |
| `--msg-chip-danger-ink` | `var(--portal-raw-msg-chip-danger-ink)` | `var(--portal-raw-badge-red)` |  |
| `--msg-chip-neutral-fill` | `var(--portal-raw-msg-chip-neutral-fill)` | `var(--portal-raw-badge-neutral-tint)` |  |
| `--msg-chip-neutral-ink` | `var(--portal-raw-msg-chip-neutral-ink)` | `var(--portal-raw-badge-neutral-ink-strong)` |  |
| `--msg-chip-brand-fill` | `var(--portal-surface-brand)` | `var(--portal-raw-brand-12)` |  |
| `--msg-chip-brand-ink` | `var(--portal-text-on-brand)` | `var(--portal-raw-accent-ink-light)` |  |
| `--portal-focus-ring-color` | `var(--portal-text-brand)` | ″ |  |
| `--portal-surface-brand-pressed` | `color-mix(in srgb, var(--portal-surface-brand) 80%, var(--portal-raw-black))` | ″ | Interactive control state fills and strokes. |
| `--portal-surface-brand-tile-hover` | `color-mix(in srgb, var(--portal-surface-brand) 85%, var(--portal-raw-black))` | ″ |  |
| `--portal-surface-brand-tile-pressed` | `color-mix(in srgb, var(--portal-surface-brand) 70%, var(--portal-raw-black))` | ″ |  |
| `--portal-surface-brand-chip-hover` | `color-mix(in srgb, var(--portal-surface-brand) 85%, var(--portal-text-on-brand))` | ″ |  |
| `--portal-surface-control-toggled` | `color-mix(in srgb, var(--portal-surface-brand) 22%, transparent)` | ″ |  |
| `--portal-surface-switch-hover` | `color-mix(in srgb, var(--ui-base) 20%, transparent)` | ″ |  |
| `--portal-stroke-checkbox-hover` | `color-mix(in srgb, var(--ui-base) 45%, transparent)` | ″ |  |
| `--portal-surface-card-inline` | `color-mix(in srgb, var(--ui-base) 5%, var(--ui-chat-surface-background))` | `color-mix(in srgb, var(--ui-base) 2%, var(--ui-chat-surface-background))` |  |
| `--portal-sidebar-panel-background` | `color-mix( in srgb, var(--portal-raw-pure-white) 2%, color-mix(in srgb, var(--portal-raw-black) 85%, color-mix(in srgb, var(--portal-surface-tint) 30%, transparent)) )` | `color-mix(in srgb, var(--portal-raw-pure-white) 98%, transparent)` | The chat sidebar, side tool panels and page navs (Panel 16292:18203): white .02 / black .85 / blue .30 (HADESK-861 "After B": one rung with the sidebar's own fill), so the art still reads through. |
| `--portal-orb-mask-blue` | `var(--portal-raw-blue)` | ″ | Agent orb cyanotype duotone masks (Figma Artwork 17032:1351). |
| `--portal-orb-mask-violet` | `var(--portal-raw-violet)` | ″ |  |
| `--portal-orb-mask-pink` | `var(--portal-raw-pink)` | ″ |  |
| `--portal-orb-mask-red` | `var(--portal-raw-red)` | ″ |  |
| `--portal-orb-mask-orange` | `var(--portal-raw-orange-deep)` | ″ |  |
| `--portal-orb-mask-yellow` | `var(--portal-raw-yellow)` | `var(--portal-raw-orb-yellow-light)` | High-contrast light-mode orb masks & swatches for yellow, green, and cyan (HADESK-233). |
| `--portal-orb-mask-green` | `var(--portal-raw-green)` | `var(--portal-raw-badge-green)` |  |
| `--portal-orb-mask-cyan` | `var(--portal-raw-cyan)` | `var(--portal-raw-cyan-ink-light)` |  |
| `--portal-orb-ring` | `var(--portal-stroke-hairline)` | ″ |  |
| `--portal-tab-ink` | `color-mix(in srgb, var(--ui-base) 72%, transparent)` | ″ | Page tabs (Foundations 03.1, HADESK-236): 72% rest, 90% hover/selected, 60% count, 20%/90% underline. |
| `--portal-tab-ink-active` | `color-mix(in srgb, var(--ui-base) 90%, transparent)` | ″ |  |
| `--portal-tab-count-ink` | `color-mix(in srgb, var(--ui-base) 60%, transparent)` | ″ |  |
| `--portal-tab-underline-hover` | `color-mix(in srgb, var(--ui-base) 20%, transparent)` | ″ |  |
| `--portal-tab-underline-active` | `color-mix(in srgb, var(--ui-base) 90%, transparent)` | ″ |  |
| `--portal-nav-brand-ink` | `color-mix(in srgb, var(--ui-base) 98%, transparent)` | ″ | Global nav sidebar (HADESK-265 / Figma 2660:22050). |
| `--portal-nav-ink` | `color-mix(in srgb, var(--ui-base) 72%, transparent)` | ″ |  |
| `--portal-nav-ink-active` | `color-mix(in srgb, var(--ui-base) 90%, transparent)` | ″ |  |
| `--portal-nav-count-ink` | `color-mix(in srgb, var(--ui-base) 60%, transparent)` | `color-mix(in srgb, var(--ui-base) 63%, transparent)` | Counts need AA on the light canvas and on the 10% selected fill (HADESK-326): 63% clears 4.5:1 on both; dark keeps the 60% default. |
| `--portal-nav-fill-hover` | `var(--portal-raw-ink-5)` | ″ |  |
| `--portal-nav-fill-selected` | `var(--portal-raw-ink-10)` | ″ |  |
| `--portal-nav-handle-hover` | `color-mix(in srgb, var(--portal-surface-brand) 60%, transparent)` | ″ |  |
| `--portal-nav-collapse-outline` | `color-mix(in srgb, var(--portal-surface-brand) 35%, transparent)` | ″ |  |
| `--portal-nav-collapse-tint` | `color-mix(in srgb, var(--portal-surface-brand) 6%, transparent)` | ″ |  |

#### Type (`type.css`)

| Token | Dark | Light | Note |
|---|---|---|---|
| `--portal-font-display` | `var(--dt-font-chosen, 'Oswald'), var(--portal-font-cjk,) var(--dt-font-sans)` | ″ | H1, panel, dialog and drawer titles, the wordmark. |
| `--portal-font-body` | `var(--dt-font-chosen, 'Mona Sans'), var(--portal-font-cjk,) var(--dt-font-sans)` | ″ | Every other line of UI. |
| `--portal-font-mono` | `var(--dt-font-mono)` | ″ | Raw data only: code, paths, ids, slugs and backend output, where columns and glyph shapes carry meaning. The theme's mono, the bundled JetBrains Mono standing in for Aeonik Fono. |
| `--portal-font-signal` | `var(--dt-font-chosen, var(--dt-font-mono)), var(--portal-font-cjk,) var(--dt-font-mono)` | ″ | Signal text drawn in the mono face (Figma's Nous/Uppercase and Nous/Metadata: tags, statuses, eyebrows, keycaps, captions, status-bar chips, an agent's own words). It is read, not parsed, so a chosen font leads it too; without one it is the mono face Figma draws. |
| `--portal-type-loading-headline-size` | `clamp(30px, 3.2vw, 34px)` | ″ | The loading screen's headline (HADESK-464): Oswald Regular, 34px at a wide window, down to 30 at a narrow one, on the display tracking step. |
| `--portal-tracking-loading-headline` | `-1px` | ″ |  |
| `--portal-type-display-xl-size` | `2.5rem` | ″ | Page H1, agent name (1036:7378). |
| `--portal-type-display-lg-size` | `1.875rem` | ″ | Panel title, sub-page H2, dialog and drawer title (1036:7476, 1038:7797). |
| `--portal-type-display-md-size` | `2.25rem` | ″ | Messaging platform drawer title (HADESK-411, Figma 2937:10668: Oswald Light 36/44). |
| `--portal-type-display-sm-size` | `1.25rem` | ″ | Global nav brand mark (HADESK-265 / Figma 2659:20401: Oswald Light 20/24, -1%). |
| `--portal-type-section-size` | `0.875rem` | ″ | Section heading, stat value (1036:7481). |
| `--portal-type-body-size` | `0.875rem` | ″ | Row label, button, tab, input value (label 500, body 400); a dialog's body, its field labels and its lists (design review 2026-11-17: 14px body in the redesign). |
| `--portal-type-ui-size` | `0.875rem` | ″ | Nav row, sidebar row, menu item, description. Figma draws 13px (1036:7410); the designer asked for 14 after seeing it in the app (2026-11-13). |
| `--portal-type-meta-size` | `0.75rem` | ″ | Timestamps, row meta, the composer's model row (906:19738). |
| `--portal-type-micro-size` | `0.75rem` | ″ | Nav counts, tags, the "You" label (1036:7434). |
| `--portal-type-tray-title-size` | `1.75rem` | ″ | The notifications tray's title and card title (HADESK-1076): Oswald Regular 28/32 over Mona Sans 16/22. The rest of the tray rides the 14px body and 12px meta steps. |
| `--portal-type-tray-card-title-size` | `1rem` | ″ |  |
| `--portal-type-keycap-size` | `0.6875rem` | ″ | Keycaps (1038:7401): one step under micro, so ⌘ N sits inside its 20px cap. |
| `--portal-type-composer-size` | `0.9375rem` | ″ | The simplified composer's own two steps (HADESK-378, Yuna's prototype): the editor is 15/22, the queued line and the sub-row's pills ride the prototype's 13. |
| `--portal-type-composer-line` | `1.375rem` | ″ |  |
| `--portal-type-compact-size` | `0.8125rem` | ″ |  |
| `--portal-type-caption-size` | `0.75rem` | ″ | UPPERCASE group labels, table headers, stat labels, menu labels (1036:7408). |
| `--portal-type-chip-size` | `0.75rem` | ″ | UPPERCASE DEFAULT / RUNNING / EMPTY chips (1036:7318). |
| `--portal-type-field-touch-min` | `16px` | ″ | The smallest text a field may use on a coarse pointer in the browser: iOS Safari zooms into any focused field under 16px (px, not rem: the zoom rule reads CSS pixels). |
| `--portal-settings-h1-line` | `3rem` | ″ | Global Settings (16292:16447): the H1 at Figma's display tracking (Oswald ExtraLight); row labels in the 14px body; descriptions in Mona Sans (the mono face is for raw data only). |
| `--portal-settings-h1-tracking` | `var(--portal-tracking-title)` | ″ |  |
| `--portal-settings-row-label-size` | `0.875rem` | ″ |  |
| `--portal-settings-row-label-line` | `1.4` | ″ |  |
| `--portal-settings-section-line` | `1.25rem` | ″ | Section heads: Nous/Compact SemiBold on a 20px line, at the UI step (Figma's 13 drawn at 14). |
| `--portal-settings-meta-font` | `var(--portal-font-body)` | ″ |  |
| `--portal-weight-display` | `400` | ″ | Weights (HADESK-332): Oswald display headers stay Regular 400; Mona Sans shifts up one step (400 -> 500, 500 -> 600, 600/700 unchanged) for legibility on dark surfaces. |
| `--portal-weight-light` | `300` | ″ |  |
| `--portal-weight-regular` | `500` | ″ |  |
| `--portal-weight-medium` | `600` | ″ |  |
| `--portal-weight-semibold` | `600` | ″ |  |
| `--font-weight-normal` | `500` | ″ |  |
| `--font-weight-medium` | `600` | ″ |  |
| `--portal-tracking-title` | `-1px` | ″ | Tracking per role: display headers take -1px (HADESK-332), small UI opens up, captions and chips open most. |
| `--portal-tracking-overview` | `-1px` | ″ |  |
| `--portal-tracking-display` | `-1px` | ″ |  |
| `--portal-tracking-ui` | `0.01em` | ″ |  |
| `--portal-tracking-chip` | `0.04em` | ″ |  |
| `--portal-tracking-caption` | `0.06em` | ″ |  |

#### Space and layout (`space.css`)

| Token | Dark | Light | Note |
|---|---|---|---|
| `--portal-rail-width` | `5rem` | ″ | The global rail and the developer rail: 74px, 15px either side of a 44px button, the inset the band's trailing cluster keeps from the window. Figma draws 60 (1036:7202); the owner asked for less canvas around the rails, then for a larger hit target around the rail's glyphs. app/shell/titlebar.ts mirrors the number for the band's lead. |
| `--portal-developer-rail-width` | `3.25rem` | ″ | The right developer rail holds 30px chrome buttons (no macOS lights): 52px gives 11px each side. |
| `--portal-rail-reserve` | `var(--portal-rail-width)` | ″ | What the rail takes from the layout: its width, none on compact, where it rides the sheet. `(max-width: 639.98px)`: `0px`. |
| `--portal-rail-top` | `4.9375rem` | ″ | The global rail's destinations start clear of the macOS traffic lights, which the native window seats at the top of the rail's own column. The workspace frame is no longer held down by a band, so this inset alone keeps the lights out of the rail's buttons. |
| `--portal-rail-button` | `2.5rem` | ″ |  |
| `--portal-rail-glyph` | `1.25rem` | ″ |  |
| `--portal-rail-gap` | `0.5rem` | ″ |  |
| `--portal-chrome-glyph` | `1.25rem` | ″ | The band's and developer rail's chrome glyphs: 20px, the size the global rail's destinations carried before their buttons grew. |
| `--portal-rail-popover-offset` | `calc( (var(--portal-rail-width) - var(--portal-rail-button)) / 2 + var(--portal-space-tight) )` | ″ | A rail menu or popover opens one tight gap past the rail's edge, whatever the rail button's size (44px, the touch target too): the distance from the button's end to the rail's, plus that gap. |
| `--portal-panel-reveal-width` | `2.75rem` | ″ | The way back to a folded sidebar or page panel in Simple mode (1061:7816): a 44×40 floating button at the stage's top-leading corner, clear of the band. Advanced keeps it in the band. |
| `--portal-panel-reveal-height` | `2.5rem` | ″ |  |
| `--portal-panel-reveal-inset` | `1rem` | ″ |  |
| `--portal-panel-reveal-glyph` | `1.125rem` | ″ |  |
| `--portal-sheet-width` | `min(var(--sessions-pane-width), calc((100vw - 3.5rem) / var(--browser-ui-scale, 1)))` | ″ | Below wide the chat sidebar and page panels are sheets over the stage: the sidebar's width, leaving a 56px strip of scrim to tap. Divide (100vw - 3.5rem) by --browser-ui-scale so Webapp zoom > 100% keeps the dismiss scrim at 56 screen px instead of clipping past the viewport edge or bloating it. |
| `--portal-sheet-panel-width` | `calc(var(--portal-sheet-width) - var(--portal-rail-width) + var(--portal-rail-reserve))` | ″ | The sheet's panel past the rail: the whole sheet on medium (the rail stays in the layout), the sheet less the rail on compact (the rail rides the sheet). |
| `--portal-sheet-panel-max-width` | `calc((100vw - 3.5rem) / var(--browser-ui-scale, 1) - var(--portal-rail-width))` | ″ | The widest a sheet's panel may be: from the rail's edge to the scrim strip. A plugin pane's sheet keeps the width the pane declares, up to this. Divided by --browser-ui-scale like the sheet width, so Webapp zoom > 100% keeps the plugin sheet and its scrim on screen. |
| `--portal-touch-target` | `2.75rem` | ″ | The smallest hit area on a coarse pointer (WCAG 2.5.5); a control's visual may stay smaller. |
| `--portal-target-min` | `1.5rem` | ″ | The smallest hit area on a fine pointer (WCAG 2.5.8, HADESK-322): every icon and text control is at least 24px square, however small its glyph; a dense row keeps its rhythm with negative block margins rather than a shrunken target. |
| `--portal-space-compact` | `0.75rem` | ″ | A phone's tighter rhythm (compact and short windows): the composer's padding and gaps, its dock's floor, and on touch its control rows, whose 44px targets overlap the padding. |
| `--portal-space-tight` | `0.5rem` | ″ |  |
| `--portal-composer-single-row` | `3.125rem` | ″ | The simplified composer's resting row (HADESK-378). |
| `--portal-composer-row-touch` | `1.75rem` | ″ |  |
| `--portal-safe-top` | `env(safe-area-inset-top, 0px)` | ″ | The browser's safe area (notch, home indicator) once the page is laid out under it (viewport-fit=cover, app/redesign/browser-chrome.ts); zero on every other host. The app root is inset by it as a whole (portal-shell.css), so only body-portalled surfaces (dialogs) read these. |
| `--portal-safe-bottom` | `env(safe-area-inset-bottom, 0px)` | ″ |  |
| `--portal-safe-start` | `env(safe-area-inset-left, 0px)` | ″ |  |
| `--portal-safe-end` | `env(safe-area-inset-right, 0px)` | ″ |  |
| `--portal-panel-width` | `var(--portal-sidebar-width, var(--sessions-pane-width))` | ″ | ONE sidebar column for every rail destination: page panels (Agents, Routines, Settings) take the chat sidebar's width — the user's sash width once they size it (published by the pane tree as --portal-sidebar-width), else its default — so switching destinations never moves the panel edge, its divider or the stage's content edge. |
| `--portal-panel-width-compact` | `clamp(11rem, 34cqi, 13rem)` | ″ | Narrow split route tiles (portal-layout.css <= 48rem): keep list panels readable without crushing detail panes. |
| `--portal-frame-inset` | `1.25rem` | ″ | The page-frame contract: a page's content column sits centred in its stage (the frame past the page's sidebar panel, where it has one), as the chat column does, and never closer to the stage's edges than this inset. Figma left-anchors the column; the owner centres it. `(max-width: 639.98px)`: `1rem`. |
| `--portal-workspace-inset-top` | `0.375rem` | ″ | The workspace frame's gaps: the content container sits 6px from the window's top, end and floor and flush against the global rail's edge on the leading side. Only that outer container rounds (15px, --portal-radius-frame); the columns inside it keep square corners and are divided by 1px hairlines. The same gaps apply on every section, chat or not. |
| `--portal-workspace-inset-end` | `0.375rem` | ″ |  |
| `--portal-workspace-inset-bottom` | `0.375rem` | ″ |  |
| `--portal-status-bar-rest-opacity` | `0.95` | ″ | The status bar ("status bar", rev 11/16: Frame 403 1262:39850) stands in the floor under the frame: 20px chips 9px apart, 12px off the window's floor and 8px under the frame, whose floor gap grows to 40px while the bar is open. Collapsed (1264:40699), its toggle floats 7px inside the frame's end corner. Open, it rests a step back so the floor stays quiet, and comes to full under the pointer or the keyboard. The step is small: at half ink the readouts could not be read over the artwork until the pointer found them. |
| `--portal-status-bar-height` | `1.25rem` | ″ |  |
| `--portal-status-bar-gap` | `0.5625rem` | ″ |  |
| `--portal-status-bar-floor` | `0.75rem` | ″ |  |
| `--portal-status-bar-open-inset` | `2.5rem` | ″ |  |
| `--portal-status-bar-corner` | `0.4375rem` | ″ |  |
| `--portal-status-bar-glyph` | `0.8125rem` | ″ |  |
| `--portal-welcome-glyph` | `1rem` | ″ | The first-time splash's glyph (Onboarding 18695:17165): 16 on a place's row. |
| `--portal-notice-strip-height` | `1.5rem` | ″ | The notice strip (app/shell/butterbar.tsx: the terms) is one 24px row at the window's floor, under the frame; while it shows, the status bar stands on it rather than over it. |
| `--portal-column-page` | `61.25rem` | ″ | The one column every rail page shares (Capabilities 919:9281: 980): Agents, Capabilities, Library, Routines, Messaging, Webhooks and the Spawn tree all centre it in their stage through the page stage contract (portal-pages.css), which is its only reader outside this folder (scripts/check_desktop_design_tokens.py). Figma draws forms and details at 840 (1036:7189); the owner keeps one width so no heading moves between pages. Then the conversation shared by the transcript and the docked composer: as wide as its stage allows, up to 960. The composer's card is the column's width and the turns stand inside it by the card's own inset, so a reply starts where the composer's text does and a prompt ends inside the card's far edge. Figma draws 440 (chat 16292:16175) and the column was 640; at either, a wide window left most of the stage empty beside a narrow column, and dragging the sidebar narrower gave the chat nothing. It now takes the room there is, as classic's does, with a cap so a line never runs the width of a wide monitor. `(min-width: 1440px)`: `72rem`; `(min-width: 1760px)`: `80rem`. |
| `--portal-column-conversation` | `60rem` | ″ |  |
| `--portal-column-conversation-gutter` | `1rem` | ″ |  |
| `--portal-composer-inset` | `1.25rem` | ″ | `(max-width: 639.98px)`: `var(--portal-space-compact)`. |
| `--portal-column-landing` | `40rem` | ″ | The 640 column: the landing's composer before the first message (16292:14822), and what stands on the stage in its place (the splashes, the held exchange, the offers over the composer). |
| `--portal-tool-panel-width` | `23.75rem` | ″ | The developer tool panel's default width (Files, Terminal, Review and Browser share one width, redesign/developer-tool-panel.ts): room for an 80-column terminal beside the conversation. |
| `--developer-tool-panel-collapse-width` | `calc(17.5rem - 4.5rem)` | ″ | Dragging the panel's sash this far under its minimum (the Overview tab's 17.5rem floor) folds the panel away — the right side's mirror of --sessions-pane-collapse-width — as the ⌘\ toggle does; a drag that stops short rests at the minimum. Classic has no such width, so its sash never folds. |
| `--page-content-inset` | `1.5rem` | ″ | The least a page's column keeps clear of its stage's sides, when the stage is narrower than the column. `(max-width: 639.98px)`: `1rem`. |
| `--portal-scroll-edge-fade` | `1.5rem` | ″ | How far a sideways scroller's trailing edge fades while more follows (portal-pages.css). |
| `--page-content-max-width` | `calc(var(--portal-column-page) + 2 * var(--page-content-inset))` | ″ |  |
| `--portal-directory-column-gap` | `clamp(1.5rem, calc(10cqw - 2.5rem), 4rem)` | ″ | Two-column directory grids (Agents, Connections › Apps, Connections › Messaging) scale their column gap with their wrapper's available content width: 24px at 640px, 40px at 800px, and 64px from 1040px up (HADESK-605). |
| `--portal-scrollbar-size` | `0.5rem` | ″ | The app's compact scrollbar (rail, inline code/thinking blocks) vs page-surface scrollbar (Settings, Agent Settings, Routines, Library): page scrollers carry a 14px hit lane with a transparent 3px border so the visual pill stays 8px while staying easy to grab on Wayland. |
| `--portal-page-scrollbar-size` | `0.875rem` | ″ |  |
| `--portal-page-scrollbar-gutter` | `var(--portal-page-scrollbar-size)` | ″ | What `scrollbar-gutter: stable` really reserves beside a page scroller: the size above where the browser draws the styled scrollbar, 0 under overlay scrollbars. Measured at boot onto <html> (page-scrollbar-gutter.ts); a page stage gives this back, never the size (portal-pages.css). |
| `--portal-page-end-space` | `2rem` | ″ |  |
| `--portal-page-top` | `3rem` | ″ | The page header (PageHeader, app/redesign/page-header.tsx), one geometry for every routed page so its H1 sits at the same y on all of them: 48 from the top of the content area (HADESK-387), a title block that always reserves the agent header's 68 (877:4166: 56 tile, or H1 44 + 6 + one 13px line), 24 to the tabs and from the tabs to the content (877:4166 gap 24), 32h tabs (877:4200) and the page rhythm of 24 between sections and after a heading with no tabs. A detail page's breadcrumb (12/16 + 8 above the H1) sits inside that 48 band: its container starts at --portal-page-top-breadcrumb so the H1 never moves. `(max-width: 639.98px)`: `1.5rem`. |
| `--portal-page-title-block` | `4.25rem` | ″ |  |
| `--portal-page-header-gap` | `1.5rem` | ″ |  |
| `--portal-page-rhythm` | `1.5rem` | ″ |  |
| `--portal-page-tab-height` | `2rem` | ″ | `(hover: none), (pointer: coarse)` on `html[data-hermes-desktop-host='browser'][data-shell='portal']`: `var(--portal-touch-target)`. |
| `--portal-breadcrumb-line` | `1rem` | ″ | The breadcrumb's line and the gap under it: together the band a detail page's trail takes out of the page top, so the H1 below it stays at --portal-page-top (0 on compact, where the page top is the same 24 the trail needs). |
| `--portal-breadcrumb-gap` | `0.5rem` | ″ |  |
| `--portal-page-top-breadcrumb` | `calc( var(--portal-page-top) - var(--portal-breadcrumb-line) - var(--portal-breadcrumb-gap) )` | ″ |  |
| `--portal-panel-title-top` | `1.875rem` | ″ | A page's list panel (Agents, Routines) shares the chat sidebar's and the Settings column's header (Top 16292:15498, 16292:16360): its title 30px in and 30px down on a 36px line, its first control 122px under the panel's top, where New chat and the Settings rows start. |
| `--portal-panel-title-inset` | `1.875rem` | ″ |  |
| `--portal-panel-title-line` | `2.25rem` | ″ |  |
| `--portal-panel-first-row` | `7.625rem` | ″ |  |
| `--portal-settings-column` | `40rem` | ″ | Global Settings ("Prod - Desktop" 06 · Settings/Account, Panel/flexible 16292:16447) and shared page cards (HADESK-379): a 640px column centred in the stage, its header 48px under the stage's top (HADESK-387: the same top as every page), or the page top less the breadcrumb band when a subpage shows one; every card bleeds 24px (16px under 640px) past the text edge with 8px block padding, and rows pad 12px top and bottom with no side padding so every page shares one text edge. `(min-width: 1440px)`: `52rem`; `(min-width: 1760px)`: `58rem`. |
| `--portal-settings-top` | `3rem` | ″ | `(max-width: 1023.98px)`: `var(--portal-page-top)`. |
| `--portal-settings-inset` | `1.5rem` | ″ | `(max-width: 639.98px)`: `1rem`. |
| `--portal-sheet-bleed` | `1.5rem` | ″ | The Messaging platform sheet's card and banner bleed past its text edge (HADESK-528, Foundations 02/06): 24px at the 640 sheet, 16px under 640, matching the page's cards. `(max-width: 639.98px)`: `1rem`. |
| `--portal-card-pad-block` | `0.5rem` | ″ |  |
| `--portal-settings-card-pad` | `1rem` | ″ |  |
| `--portal-settings-row-pad` | `0.75rem` | ″ |  |
| `--portal-settings-nav-inset` | `1.875rem` | ″ | The column's panel (Panel 16292:16359): the title on a 30px inset, 30px down, 20px over 40px rows 4px apart; the Agent settings card 20px under them (16292:16428). |
| `--portal-settings-nav-gap` | `0.25rem` | ″ |  |
| `--portal-settings-related-gap` | `1.25rem` | ″ |  |
| `--portal-settings-link-width` | `17.125rem` | ″ |  |
| `--portal-settings-nav-title-line` | `2.25rem` | ″ | Its title is Nous/Identity: 30px on a 36px line (16292:16363). The rows start 122px down: Figma's "// META INFO" caption under the title is placeholder copy and not built, its room is kept. |
| `--portal-settings-nav-head-gap` | `3.5rem` | ″ |  |
| `--portal-dialog-action-height` | `2.75rem` | ″ | The actions of a dialog or drawer footer (1038:7792): taller than the page's 36px buttons. |
| `--portal-session-tab-inset` | `1.5625rem` | ″ | The band's title pill starts 25px past the stage's leading edge (tab 16292:15297 at x 425, the stage at 400), after the Back/Forward group. |
| `--portal-band-trail-inset` | `0.8125rem` | ″ | The band's trailing Agent settings (settings-2 16292:15303) steps 13px in from the trailing cluster's end, which stands 12px off the window or beside the native caption buttons: 25px from the window's end, 10px inside a frame that ends 15px from it. |
| `--portal-row-chrome` | `1.875rem` | ″ | Row heights: 30 chrome buttons (906:19469), 40 panel list rows (1038:7408). `(hover: none), (pointer: coarse)` on `html[data-hermes-desktop-host='browser'][data-shell='portal']`: `var(--portal-touch-target)`. |
| `--portal-row-panel` | `2.5rem` | ″ | `(hover: none), (pointer: coarse)` on `html[data-hermes-desktop-host='browser'][data-shell='portal']`: `var(--portal-touch-target)`. |
| `--portal-row-trim` | `0px` | ″ | What Compact spacing takes off each side of a list row whose height is its padding or its own fixed floor (menus, page panel rows, side panel rows, Agents rows): nothing at the default, so such a row subtracts it twice from its comfortable size and keeps that size exactly. |
| `--portal-icon-size` | `1rem` | ″ | Shared icon glyph box and chat stage/composer/transcript spacing tokens. |
| `--portal-composer-dock-floor` | `1.875rem` | ″ |  |
| `--portal-composer-dock-fade` | `1rem` | ″ |  |
| `--portal-stage-header-height` | `0px` | ″ | Zero: the chat bar (Engineer mode) is an in-flow row at the top of the chat column, so the transcript reserves no header band. The conversation therefore starts at the column's own top edge, and nothing fades beneath a label row that no longer exists. |
| `--portal-chat-bar-height` | `3rem` | ″ | The Engineer-mode chat bar at the top of the chat column (48px): chat tabs and their `+` (another chat tab), the status pill, the side-panel toggle and the View menu share one row. |
| `--portal-composer-row` | `1.125rem` | ″ |  |
| `--portal-composer-gap` | `1rem` | ″ |  |
| `--portal-conversation-turn-gap` | `1.875rem` | ″ |  |
| `--portal-conversation-prompt-clearance` | `0.75rem` | ″ |  |

#### Shape: radii, strokes, shadows (`shape.css`)

| Token | Dark | Light | Note |
|---|---|---|---|
| `--portal-radius-tray-count` | `6px` | ″ | The tray's own steps (HADESK-1076): the unread count's 6px rounded rectangle and the 8px card badge tile. The notice card itself takes the 10px sheet-card step. |
| `--portal-radius-tray-badge` | `8px` | ″ |  |
| `--portal-radius-tray-qr` | `8px` | ″ | The mobile app card's QR tile: the tray's one white square. |
| `--portal-radius-chip` | `2px` | ″ | Chips, counts, segments, tags (877:4186). |
| `--portal-radius-control` | `3px` | ″ | Buttons, inputs, selects, checkboxes, keycaps, chrome buttons, page-panel rows (1036:7409). |
| `--portal-radius-card` | `4px` | ″ | Cards, tables, banners, menus (1036:7576, 878:6044). |
| `--portal-radius-tile` | `12px` | ″ | Media cards and the collections they sit beside (Library 1163:18113: 12px; its table draws 15, held to the card's step). |
| `--portal-radius-sheet-card` | `0.625rem` | ″ | Messaging platform drawer cards and banners (HADESK-528, Foundations 06: 10px). |
| `--portal-radius-surface` | `6px` | ″ | Chat content (bubble, tool row, code card) and chat-sidebar rows (491:40655, 147:7470). |
| `--portal-radius-floating` | `8px` | ″ | Popovers, dialogs, choice tiles (616:1685). |
| `--portal-radius-panel` | `9px` | ″ | The outer top corner of panels, the stage and the composer (906:19804). |
| `--portal-radius-composer` | `0.75rem` | ″ | The redesigned composer's one rounded rectangle (HADESK-378). |
| `--portal-radius-connector-card` | `1rem` | ″ | Chat in-transcript connector and catalog-install cards (HADESK-1188): the quiet 16px surface the card's rows sit on; the rows carry the dividers, not the card. |
| `--portal-radius-composer-control` | `0.625rem` | ″ | The composer's 36px icon buttons — plus, mic, ×, ■, Mute, … (HADESK-378, Yuna's 10px). |
| `--portal-radius-frame` | `15px` | ″ | The workspace frame: the one card the chat sidebar and the stage (or a page's nav and body) sit in, inset from the window (Content 16292:14463). Global Settings' cards round the same (Card 16292:16456). |
| `--portal-radius-settings-card` | `var(--portal-radius-frame)` | ″ |  |
| `--portal-radius-settings-link` | `9px` | ″ | The Settings column's Agent settings card (16292:16428). |
| `--portal-radius-settings-nav-row` | `9px` | ″ | The Settings column's rows and its search tile (18563:12472, 18563:12431). |
| `--portal-radius-settings-search` | `var(--portal-radius-surface)` | ″ |  |
| `--portal-shadow-settings-link` | `0 1px 4px var(--portal-raw-shadow-20)` | ″ |  |
| `--portal-radius-round` | `999px` | ″ | Switch tracks, swatches, dots. |
| `--portal-focus-ring-width` | `2px` | ″ | The one focus ring: 2px of brand ink as an outline, so it never replaces a control's own stroke shadow. Outset by default; a context whose scroller or overflow would clip an outset ring (sidebar, page nav) sets --portal-focus-ring-offset to the inset value on its container and every control inside follows. |
| `--portal-focus-ring-outset` | `1px` | ″ |  |
| `--portal-focus-ring-inset` | `calc(-1 * var(--portal-focus-ring-width))` | ″ |  |
| `--portal-focus-ring-offset` | `var(--portal-focus-ring-outset)` | ″ |  |
| `--portal-opacity-disabled` | `0.4` | ″ | Disabled controls and muted inactive chrome (DESIGN.md, "States are derived"). |
| `--portal-shadow-floating` | `0 8px 24px var(--portal-raw-shadow-50)` | `0 1px 2px var(--portal-raw-shadow-4), 0 8px 24px var(--portal-raw-shadow-8)` | Menus, popovers, dialogs (878:6044): one soft drop shadow. |
| `--portal-shadow-composer` | `none` | ″ | The composer card casts none (msg 16292:15670). |
| `--portal-shadow-workspace` | `0 -4px 30px var(--portal-raw-shadow-20)` | `0 8px 12px var(--portal-raw-shadow-navy-10)` | The workspace frame lifted off the artwork (16292:14463): a soft shadow up and around it. |
| `--portal-shadow-workspace-highlight` | `inset 0 1px 2px var(--portal-raw-highlight-5)` | `none` | ...and its inner highlight along the top (inner shadow, 16292:14463): white .05, 1px down, 2px soft. |

#### Motion (`motion.css`)

| Token | Dark | Light | Note |
|---|---|---|---|
| `--portal-motion-fast` | `120ms` | ″ | `(prefers-reduced-motion: no-preference)`: `var(--theme-portal-fast, 120ms)`. |
| `--portal-motion-tab` | `150ms` | ″ |  |
| `--portal-motion-base` | `180ms` | ″ |  |
| `--portal-motion-slow` | `240ms` | ″ |  |
| `--portal-motion-transition-base` | `var(--portal-motion-base)` | ″ | Use the transition aliases for themeable durations; keep keyframes on the stock scale. `(prefers-reduced-motion: no-preference)`: `var(--theme-portal-base, var(--portal-motion-base))`. |
| `--portal-motion-transition-slow` | `var(--portal-motion-slow)` | ″ | `(prefers-reduced-motion: no-preference)`: `var(--theme-portal-slow, var(--portal-motion-slow))`. |
| `--portal-motion-tray-wing` | `600ms` | ″ | The notifications tray's wing artwork fades in once, with the tray (HADESK-1076). |
| `--portal-motion-spin` | `1.2s` | ″ |  |
| `--portal-motion-orbit` | `2.2s` | ″ |  |
| `--portal-ease-indicator-spin` | `steps(29)` | ″ | The live status glyph's turn advances 24 times a second (29 steps of the 1.2s spin, 53 of the 2.2s orbit) instead of on every display frame. At 11px a step moves the arc under a pixel, so it still reads as a smooth turn, while a 144Hz screen renders the glyph 24 times a second, not 144 (HADESK-759). Keep each count at its period × 24 and aligned with portal-status-glyph.tsx. |
| `--portal-ease-indicator-orbit` | `steps(53)` | ″ |  |
| `--portal-motion-type-erase-step` | `14ms` | ″ |  |
| `--portal-motion-type-out` | `70ms` | ″ |  |
| `--portal-motion-type-in-step` | `32ms` | ″ |  |
| `--portal-motion-type-in` | `260ms` | ″ |  |
| `--portal-motion-title-reveal` | `650ms` | ″ |  |
| `--portal-motion-dictation-bar` | `260ms` | ″ | The simplified composer (HADESK-378): its 50px row, the dictation strip's 120ms bar cadence and 260ms bar settle, the 3.2s placeholder hold with its 300ms exit, 45ms word stagger and 260ms first-word delay, and the Talk to Hermes avatar's breathing (5.5s listening, 2.6s talking). |
| `--portal-motion-placeholder-exit` | `300ms` | ″ |  |
| `--portal-motion-placeholder-in` | `300ms` | ″ |  |
| `--portal-motion-placeholder-stagger` | `45ms` | ″ |  |
| `--portal-motion-placeholder-delay` | `260ms` | ″ |  |
| `--portal-motion-breath` | `5.5s` | ″ |  |
| `--portal-motion-breath-talking` | `2.6s` | ″ |  |
| `--portal-motion-morph` | `9s` | ″ | The avatar's organic border-radius morph (rest / while it talks) and the artwork's drift. |
| `--portal-motion-morph-talking` | `6s` | ″ |  |
| `--portal-motion-drift` | `14s` | ″ |  |
| `--portal-ease` | `cubic-bezier(0.2, 0.8, 0.2, 1)` | ″ |  |
| `--portal-ease-type-in` | `cubic-bezier(0.2, 0.7, 0.2, 1)` | ″ |  |
| `--portal-ease-type-fade` | `cubic-bezier(0.3, 0.6, 0.4, 1)` | ″ |  |
| `--portal-ease-reveal` | `cubic-bezier(0.25, 0.8, 0.25, 1)` | ″ |  |

#### Layers (`layers.css`)

| Token | Dark | Light | Note |
|---|---|---|---|
| `--portal-layer-tray-veil` | `2` | ″ | The notifications tray's scroll veil, over the list but under its pinned header (HADESK-1076). |
| `--portal-layer-frame-corners` | `2` | ″ | Layout-tree corner-spandrel masks: over layout-cover's z-index: 1 top highlight without clipping. |
| `--portal-layer-dock` | `5` | ″ | The docked composer's own top layer (its spectrum edge over the card). |
| `--portal-layer-stage-overlay` | `20` | ″ | What floats over the transcript inside the stage (the conversation header row). |
| `--portal-layer-sheet-scrim` | `44` | ″ | Sheets below wide (the chat sidebar, a page panel) and their scrim: over the stage and the band, under menus and popovers (z-50), so a row's menu opens over its sheet. The rail joins a compact sheet from outside the page layer, so it alone sits just over route pages and z-50 surfaces. |
| `--portal-layer-sheet` | `45` | ″ |  |
| `--portal-layer-sheet-rail` | `51` | ″ |  |
| `--portal-layer-page` | `46` | ″ | Full-page route overlays (Settings, Agents, Routines, …): over the layout frame and root sheet scrim, under the global nav resize handle and z-50 sheets, menus, popovers and status bar. |
| `--portal-layer-nav-resize` | `47` | ″ | Global nav trailing-edge resize handle: straddles the rail seam over full-page route overlays while staying under z-50 modal sheets, menus, popovers and dialogs. |
| `--portal-layer-status-bar` | `50` | ″ | The status bar stands in the canvas on route pages too, and under the menus and popovers opened after it. |
| `--portal-layer-spotlight` | `52` | ″ | A splash row's spotlight on the nav (app/discovery/nav-spotlight.tsx): over the rail, the chat sidebar and their sheets, which it points into; it is never hit. |
| `--portal-layer-popover` | `55` | ″ | Hover/focus popovers floating beside the sidebar: above sheets and the rail. |

#### Bridge (`bridge.css`): portal roles under the names shared components read

| Token | Dark | Light | Note |
|---|---|---|---|
| `--theme-fill-primary-accent-mix` | `0%` | ″ | Brand marks belong to the shell, not the skin: neutral fills and rows take no accent tint. |
| `--theme-fill-secondary-accent-mix` | `0%` | ″ |  |
| `--theme-fill-tertiary-accent-mix` | `0%` | ″ |  |
| `--theme-fill-quaternary-accent-mix` | `0%` | ″ |  |
| `--theme-fill-quinary-accent-mix` | `0%` | ″ |  |
| `--theme-row-hover-accent-mix` | `0%` | ″ |  |
| `--theme-row-active-accent-mix` | `0%` | ″ |  |
| `--theme-control-hover-accent-mix` | `0%` | ″ |  |
| `--theme-control-active-accent-mix` | `0%` | ″ |  |
| `--ui-text-primary` | `var(--portal-text-primary)` | ″ |  |
| `--ui-text-secondary` | `var(--portal-text-secondary)` | ″ |  |
| `--ui-text-tertiary` | `var(--portal-text-tertiary)` | ″ |  |
| `--ui-text-quaternary` | `var(--portal-text-quaternary)` | ″ |  |
| `--ui-bg-card` | `var(--portal-surface-card)` | ″ |  |
| `--ui-stroke-primary` | `var(--portal-stroke-strong)` | ″ |  |
| `--ui-stroke-secondary` | `var(--portal-raw-ink-14)` | ″ | Ink 14 in both modes; the field role is 14 / 18 (Phase B). |
| `--ui-stroke-tertiary` | `var(--portal-stroke-hairline)` | ″ |  |
| `--ui-stroke-quaternary` | `var(--portal-stroke-hairline)` | ″ |  |
| `--sidebar-edge-border` | `var(--portal-stroke-edge)` | ″ |  |
| `--ui-sidebar-surface-background` | `var(--portal-sidebar-background)` | ″ |  |
| `--ui-chat-surface-background` | `var(--portal-surface-stage)` | ″ |  |
| `--ui-editor-surface-background` | `var(--portal-surface-stage)` | ″ |  |
| `--radius-scalar` | `0.6` | ″ | Tailwind rounded-* in shared components: the redesign's squarer scale. |
| `--terminal-panel-min-width` | `min(22rem, 40vw)` | ″ |  |
| `--global-nav-width` | `var(--portal-rail-reserve)` | ″ |  |
| `--page-nav-row-height` | `var(--portal-row-panel)` | ″ |  |
| `--composer-width` | `var(--portal-column-conversation)` | ″ |  |
| `--dialog-body-padding` | `1.5rem` | ″ |  |
| `--dialog-body-gap` | `1.5rem` | ″ |  |
| `--titlebar-control-size` | `var(--portal-row-chrome)` | ″ | Figma's 30×30 chrome buttons (r3, 16px glyphs): titlebar, rails, pane headers; breadcrumb spacing 906:19467. |
| `--titlebar-control-height` | `var(--portal-row-chrome)` | ″ |  |
| `--titlebar-icon-size` | `1rem` | ″ |  |
| `--titlebar-control-gap` | `0.625rem` | ″ |  |
| `--ui-green` | `var(--portal-status-online)` | ″ | One status family: shared components' success inks read the redesign's online green. |

#### Chat sidebar (`sidebar.css`): the Variation 1 variant's own roles

| Token | Dark | Light | Note |
|---|---|---|---|
| `--sessions-pane-width` | `21.25rem` | ″ |  |
| `--sessions-pane-min-width` | `17.5rem` | ″ | Below this the New-chat split and the agent cards start to truncate (sash drags); the sash reaches 40px past the default. |
| `--sessions-pane-max-width` | `23.75rem` | ″ |  |
| `--sessions-pane-collapse-width` | `calc(var(--sessions-pane-min-width) - 4.5rem)` | ″ | Dragging the sash this far under the minimum folds the sidebar away (1054:22350), as ⌘B does; a drag that stops short of it rests at the minimum. Classic has no such width, so it never folds. |
| `--portal-sidebar-head-top` | `1.875rem` | ″ | The header (Top 16292:15498): the wordmark and its caption on a 30px inset, 30px under the panel's top edge, the search button 28px from its end edge; 24px over New chat (its own 12 plus the list's 12px top pad). `(max-width: 639.98px)`: `1rem`. |
| `--portal-sidebar-head-bottom` | `1.5rem` | ″ | `(max-width: 639.98px)`: `1rem`. |
| `--portal-sidebar-head-start` | `1.875rem` | ″ | `(max-width: 639.98px)`: `1rem`. |
| `--portal-sidebar-head-end` | `1.75rem` | ″ | `(max-width: 639.98px)`: `0.75rem`. |
| `--portal-sidebar-wordmark-size` | `2rem` | ″ | Chats column title (Figma 2659:20401: Oswald Light 32/36, -1px). `(max-width: 639.98px)`: `1.5rem`. |
| `--portal-sidebar-wordmark-line` | `2.25rem` | ″ | `(max-width: 639.98px)`: `1.75rem`. |
| `--portal-sidebar-wordmark-tracking` | `-1px` | ″ |  |
| `--portal-sidebar-wordmark-gap` | `0.625rem` | ″ |  |
| `--portal-sidebar-inset` | `2rem` | ″ | The list (Centre 16292:15509): section captions and row text on a 32px inset; New chat and row fills bleed 12px past it (the 300px New chat in a 340px panel); 12px between the actions and the first section. `(max-width: 639.98px)`: `1rem`. |
| `--portal-sidebar-bleed` | `0.75rem` | ″ | `(max-width: 639.98px)`: `0.375rem`. |
| `--portal-sidebar-gutter` | `calc(var(--portal-sidebar-inset) - var(--portal-sidebar-bleed))` | ″ |  |
| `--portal-sidebar-actions-gap` | `0.75rem` | ″ |  |
| `--portal-sidebar-row` | `2rem` | ″ | A caption sits 10px under what precedes it and 16px over its first row's text; rows are 20px of text 16px apart (36 pitch, 04 · Workspace/Agent); an agent's chats are 40px (16292:15602). |
| `--portal-sidebar-pin-row` | `2.25rem` | ″ |  |
| `--portal-sidebar-chat-row` | `2.5rem` | ″ |  |
| `--portal-sidebar-row-gap` | `0px` | ″ |  |
| `--portal-sidebar-chat-fill-gap` | `0.25rem` | ″ | HADESK-467: 4px of background between two lit chat fills. The fills inset by half of it on each edge; the rows keep their pitch, so the hit areas stay edge to edge. |
| `--portal-sidebar-section-gap` | `0.5rem` | ″ |  |
| `--portal-sidebar-label-top` | `0.625rem` | ″ |  |
| `--portal-sidebar-label-bottom` | `0.5rem` | ″ |  |
| `--portal-sidebar-dot` | `0.3125rem` | ″ | The 5px leading dot, 12px before the title (16px past its box in Figma's item). |
| `--portal-sidebar-dot-gap` | `0.75rem` | ″ |  |
| `--portal-sidebar-caption` | `var(--portal-type-meta-size)` | ″ | Tags, ages and statuses: Figma's Nous/Uppercase at 0.6px tracking, on the shared 12px meta step (LB-08, HADESK-322: no redesign label under the 11px floor; Figma draws 10). |
| `--portal-sidebar-caption-tracking` | `0.06em` | ″ |  |
| `--portal-sidebar-meta-font` | `var(--portal-font-signal)` | ″ |  |
| `--portal-sidebar-label-font` | `var(--portal-font-signal)` | ″ | Section captions: Nous/Metadata, the mono signal font in sentence case (16292:15526); 14px where Figma draws 13, as every 13px UI step (type.css › --portal-type-ui-size). |
| `--portal-sidebar-label-size` | `var(--portal-type-ui-size)` | ″ |  |
| `--portal-sidebar-label-line` | `1rem` | ″ |  |
| `--portal-sidebar-label-glyph` | `1rem` | ″ |  |
| `--portal-sidebar-row-weight` | `500` | ″ | Row titles: Nous/Compact at 20px line (16292:15538) — Medium 500 at rest, SemiBold 600 when open (HADESK-332). |
| `--portal-sidebar-row-line` | `1.25rem` | ″ |  |
| `--portal-sidebar-hover` | `var(--portal-raw-ink-4)` | ″ |  |
| `--portal-sidebar-press` | `color-mix(in srgb, var(--ui-base) 7%, transparent)` | ″ |  |
| `--portal-sidebar-row-radius` | `var(--portal-radius-control)` | ″ | Chat rows (1252:38769): the open chat takes the brand selection inside a 1px brand rule (HADESK-834), a row under the pointer a 1.5px light/20 rule; ink is full for those, unread chats and the flat rows, the floor for an agent's other chats (Figma's .4 fails AA). |
| `--portal-sidebar-row-ink` | `var(--ui-text-primary)` | ″ |  |
| `--portal-sidebar-chat-ink` | `var(--ui-text-quaternary)` | ″ |  |
| `--portal-sidebar-row-selected-ink` | `var(--ui-text-primary)` | ″ |  |
| `--portal-sidebar-chat-radius` | `var(--portal-radius-surface)` | ″ |  |
| `--portal-sidebar-row-selected` | `var(--portal-surface-brand-selected)` | ″ | HADESK-834: the open chat (pinned or an agent's) takes the pages' AA brand-selection surface, so it reads above the agent card, which is only the active container. The inset rule traces the pill inside its rounded edge rather than drawing a second box around it. |
| `--portal-sidebar-row-selected-rule` | `color-mix(in srgb, var(--portal-text-brand) 45%, transparent)` | `color-mix(in srgb, var(--portal-text-brand) 38%, transparent)` |  |
| `--portal-sidebar-row-selected-shadow` | `inset 0 0 0 1px var(--portal-sidebar-row-selected-rule)` | ″ | The open chat's inset rule (and, in the dark palette, its lift); a mode or skin replaces the whole shadow, never a piece of it. |
| `--portal-sidebar-row-hover-rule` | `var(--portal-raw-ink-20)` | ″ |  |
| `--portal-sidebar-row-hover-rule-width` | `1.5px` | ″ |  |
| `--portal-sidebar-card` | `var(--portal-raw-ink-5)` | ″ |  |
| `--portal-sidebar-action` | `var(--portal-raw-ink-5)` | `var(--portal-raw-ink-2)` | New chat (16292:15511): 40px, radius 3, light/5 (dark/2 on light), 12px sides, 10px gap, a 16px glyph; rimless light/5 keycaps (16292:15520) in the mono font at 11px, 60% ink. The search button (16292:15507) is a 30px square on the same fill. |
| `--portal-sidebar-action-key` | `var(--portal-raw-ink-5)` | ″ |  |
| `--portal-sidebar-action-rim` | `var(--portal-raw-ink-10)` | ″ |  |
| `--portal-sidebar-action-pad` | `0.75rem` | ″ |  |
| `--portal-sidebar-action-gap` | `0.625rem` | ″ |  |
| `--portal-sidebar-action-weight` | `500` | ″ |  |
| `--portal-sidebar-key-font` | `var(--portal-font-signal)` | ″ |  |
| `--portal-sidebar-key-ink` | `var(--ui-text-tertiary)` | ″ |  |
| `--portal-sidebar-search-button` | `var(--portal-row-chrome)` | ″ |  |
| `--portal-sidebar-machine-fill` | `var(--portal-raw-ink-2)` | ″ | An open machine is one card (set 16292:15581): radius 12, light/2, 5px in from the rows on each side, its header 16px over and under its name; its agents 6px inside it. |
| `--portal-sidebar-machine-radius` | `12px` | ″ |  |
| `--portal-sidebar-machine-pad` | `0.3125rem` | ″ |  |
| `--portal-sidebar-machine-head` | `2.5rem` | ″ |  |
| `--portal-sidebar-agent-inset` | `0.375rem` | ″ | Agent cards (16292:15592; HADESK-505 / HADESK-861 "After B"): radius 9, 10px leading pad + 6px inset (16px total leading, matching 16px trailing), 12px over and under, a soft drop shadow and a 1px top highlight. The resting card is a cool lavender veil; the open chat is the brand's Cobalt ramp, and an agent whose own Bot Chat is the focused tab wears the deeper solid Bot Mode cobalt. Light: blue .10 / white .80 under a 1px brand rule, the open one brand .35, the others brand .10 (16292:25188, 16292:25226), the CRT texture at 90%. The fill roles are gradient IMAGE layers: the card's ground composites them as a layer, so a flat fill is wrapped the same way. |
| `--portal-sidebar-agent-radius` | `9px` | ″ |  |
| `--portal-sidebar-agent-pad-block` | `0.75rem` | ″ |  |
| `--portal-sidebar-agent-pad-start` | `0.625rem` | ″ | `(max-width: 639.98px)`: `0.5rem`. |
| `--portal-sidebar-agent-pad-end` | `1rem` | ″ | `(max-width: 639.98px)`: `0.25rem`. |
| `--portal-sidebar-agent-gap` | `0.75rem` | ″ | `(max-width: 639.98px)`: `0.5rem`. |
| `--portal-sidebar-agent-action-gap` | `0.25rem` | ″ | `(max-width: 639.98px)`: `0`. |
| `--portal-sidebar-agent-avatar` | `2rem` | ″ | `(max-width: 639.98px)`: `1.75rem`. |
| `--portal-sidebar-agent-avatar-radius` | `var(--portal-radius-round)` | ″ |  |
| `--portal-sidebar-agent-shadow` | `inset 0 1px 0 var(--portal-raw-agent-idle-highlight), 0 1px 4px var(--portal-raw-shadow-20)` | `0 0 transparent` |  |
| `--portal-sidebar-agent-fill` | `linear-gradient( 135deg, var(--portal-raw-agent-idle-from), var(--portal-raw-agent-idle-to) )` | `linear-gradient( color-mix(in srgb, var(--portal-raw-blue) 10%, color-mix(in srgb, var(--portal-raw-pure-white) 80%, transparent)), color-mix(in srgb, var(--portal-raw-blue) 10%, color-mix(in srgb, var(--portal-raw-pure-white) 80%, transparent)) )` | Light's cards are one flat blue .10 / white .80 wash: wrapped as a gradient so the card's ground can composite it as an image layer in every mode (HADESK-861). |
| `--portal-sidebar-agent-fill-open` | `linear-gradient( 115deg, var(--portal-raw-agent-chat-from), var(--portal-raw-agent-chat-to) )` | `var(--portal-sidebar-agent-fill)` |  |
| `--portal-sidebar-agent-fill-bot` | `linear-gradient( 125deg, var(--portal-raw-agent-bot-from), var(--portal-raw-agent-bot-to) )` | `var(--portal-sidebar-agent-fill)` |  |
| `--portal-sidebar-agent-rule` | `var(--portal-raw-agent-idle-rim)` | `color-mix(in srgb, var(--portal-raw-blue) 10%, transparent)` |  |
| `--portal-sidebar-agent-rule-open` | `var(--portal-raw-agent-chat-rim)` | `color-mix(in srgb, var(--portal-raw-blue) 35%, transparent)` |  |
| `--portal-sidebar-agent-rule-bot` | `var(--portal-raw-agent-bot-rim)` | `var(--portal-sidebar-agent-rule-open)` |  |
| `--portal-sidebar-agent-hover` | `var(--portal-raw-ink-4)` | ″ |  |
| `--portal-sidebar-agent-texture-opacity` | `0.05` | `0.9` |  |
| `--portal-sidebar-agent-subtitle` | `var(--ui-text-quaternary)` | ″ |  |
| `--portal-sidebar-agent-subtitle-open` | `var(--ui-text-secondary)` | `var(--ui-text-quaternary)` | On the open agent's brand slab the floor needs .7 to hold 4.5:1. |
| `--portal-sidebar-chats-pad` | `0.375rem` | ″ | An agent's chats (list 1250:37633): 6px over and under, rows as wide as the agent's card, the dot 24px into the row, the title 22px after it, the age 14px from the row's end. |
| `--portal-sidebar-chat-start` | `0.75rem` | ″ | `(max-width: 639.98px)`: `0.5rem`. |
| `--portal-sidebar-chat-end` | `0.625rem` | ″ | `(max-width: 639.98px)`: `0.5rem`. |
| `--portal-sidebar-chat-dot-gap` | `0.625rem` | ″ |  |
| `--portal-sidebar-chat-title` | `calc( var(--portal-sidebar-chat-start) + var(--portal-sidebar-dot) + var(--portal-sidebar-chat-dot-gap) )` | ″ |  |
| `--portal-sidebar-branch-indent` | `1.5rem` | ″ | Branched chat rows (Figma 3159:10891 / 3159:10935): indented 24px from the parent's leading edge with zero connector lines/elbows; 32px pill on a 36px pitch (4px gap) and 10px inner horizontal padding. |
| `--portal-sidebar-branch-row` | `2rem` | ″ |  |
| `--portal-sidebar-branch-gap` | `0.25rem` | ″ |  |
| `--portal-sidebar-branch-pad` | `0.625rem` | ″ |  |
| `--portal-sidebar-branch-arrow-slot` | `1rem` | ″ | The corner arrow before a nested chat's title (3159:10935): a 10x11 glyph in a 16px slot, tertiary ink quieted to Figma's .42 so the marker reads without competing with the title. |
| `--portal-sidebar-branch-arrow-ink` | `color-mix(in srgb, var(--ui-text-tertiary) 42%, transparent)` | ″ |  |
| `--portal-sidebar-dot-ink` | `var(--ui-text-quaternary)` | ″ | A draft row's ring and the project draft chat's dot; a read session row draws no dot. |
| `--portal-sidebar-label` | `var(--ui-text-quaternary)` | ″ | Captions, tags, subtitles and ages take the ladder's floor where Figma's .3-.4 fail AA. |
| `--portal-sidebar-meta` | `var(--ui-text-quaternary)` | ″ |  |
| `--portal-sidebar-green` | `var(--portal-status-online)` | ″ |  |
| `--portal-sidebar-orange` | `var(--portal-status-pending)` | ″ |  |
| `--portal-device-dot` | `0.375rem` | ″ | Device row (HADESK-435): a 6px dot, the name, the folded count, a reserved 88px status slot, New agent, and the disclosure at the far right. The dropdown is 300 wide with 16px insets and 36px detail/action rows; it borrows the sidebar's popover radius and the floating shadow. |
| `--portal-device-heading-gap` | `0.25rem` | ″ | `(max-width: 639.98px)`: `0.125rem`. |
| `--portal-device-status-slot` | `5.5rem` | ″ | `(hover: none), (pointer: coarse)`: `1.75rem`. |
| `--portal-device-menu-width` | `18.75rem` | ″ |  |
| `--portal-device-menu-radius` | `var(--portal-sidebar-popover-radius)` | ″ |  |
| `--portal-device-row` | `2.25rem` | ″ |  |
| `--portal-sidebar-amber` | `var(--portal-status-attention)` | ″ |  |
| `--portal-sidebar-popover-radius` | `10px` | ″ |  |
| `--portal-sidebar-count-fill` | `var(--portal-raw-brand-25)` | `var(--portal-raw-brand-10)` |  |
| `--portal-sidebar-count-radius` | `10px` | ″ |  |
| `--portal-sidebar-offer-fill` | `var(--portal-sidebar-card)` | ″ | The usage-stats offer (1370:34567): the agent card's light/5, radius and drop on the sidebar's opaque fill, so rows never show through; 16px pads, the text on the list's 32px inset past the lattice art, which lightens in at Figma's .8 (light multiplies it in, inverted, so the streak reads dark on white). |
| `--portal-sidebar-offer-ground` | `var(--portal-sidebar-background)` | ″ |  |
| `--portal-sidebar-offer-radius` | `var(--portal-sidebar-agent-radius)` | ″ |  |
| `--portal-sidebar-offer-shadow` | `var(--portal-sidebar-agent-shadow)` | ″ |  |
| `--portal-sidebar-offer-pad` | `1rem` | ″ |  |
| `--portal-sidebar-offer-gap` | `0.75rem` | ″ |  |
| `--portal-sidebar-offer-text-gap` | `0.375rem` | ″ |  |
| `--portal-sidebar-offer-title-ink` | `var(--ui-text-primary)` | ″ |  |
| `--portal-sidebar-offer-body-ink` | `var(--portal-sidebar-meta)` | ″ |  |
| `--portal-sidebar-offer-share-ink` | `var(--ui-text-primary)` | ″ |  |
| `--portal-sidebar-offer-decline-ink` | `var(--portal-sidebar-meta)` | ″ |  |
| `--portal-sidebar-offer-art-blend` | `lighten` | `multiply` |  |
| `--portal-sidebar-offer-art-filter` | `none` | `invert(1) hue-rotate(180deg)` |  |
| `--portal-sidebar-offer-art-opacity` | `0.8` | ″ |  |

<!-- design-tokens:end -->

### Page header (`app/redesign/page-header.tsx`)

Every routed page with a title or tabs renders `PageHeader` (Agents and an agent's Overview /
History / Settings, Capabilities, Library, Messaging, Routines, Spawn tree, Webhooks, every global
Settings page), so the H1, its description, the actions and the tab bar sit at one place on all of
them. The geometry is `--portal-page-*` in `tokens/space.css`: the column top 18 (16 on compact), an
H1 row (H1, actions at its end), the description 6 under it spanning the column, an optional leading
tile (the agent avatar) beside both; with tabs the title block always reserves 68 (877:4166), so the
tab bar is at one y whether a page has a description or not, then 24 to the tabs, 32h tabs and 24 to
the content; without tabs the content follows after the page rhythm, 32. `PageTabs` is a WAI-ARIA
tab list (arrows, Home, End; roving focus) whose tabs all take the widest tab's width, and a count
reserves three digits while it loads, so switching tabs or a count arriving never moves a neighbour.
On compact the actions take their own row and the tabs keep their own widths in one row that scrolls sideways when it must (44px on touch).
Two optional slots extend the title block: `eyebrow` (a caption line over the H1, the agent's home
path) and `badge` (a chip beside the H1 that stays out of the heading's accessible name, the agent's
machine). `PageTabs variant="segmented"` (the agent page, 18563:12870) draws the same tab list as one
filled track (control fill, r6, 3px inset, 36 tall) whose selected tab is filled in the brand colour;
roles, roving focus and keys are the underline bar's.
A page that loads in fills its first paint with placeholders shaped like the loaded content
(`SettingsCardSkeleton`: the card's 64px rows and 48px add row), never arbitrary spacers.

The page's edges are one rule, read from these tokens and the page stage contract: the column's first
row (a breadcrumb, else the H1) starts `--portal-page-top` under the stage's top, never inside that
inset; its sides keep `--page-content-inset` at least (16 on compact); the header ends in its own gap
(24 under tabs, the page rhythm without), which the content under it never adds to; and a page
scroller ends `--portal-page-end-space` above the floor. Global Settings keeps its own frame
(`--portal-settings-*`), and a conversation keeps the chat column.

### Page hero (`app/redesign/page-hero.tsx`)

A band of artwork behind the top of a page's stage that fades into the page. Three pages carry one:
the agent page (`tide`, 18563:12658), Account & Plan (`stream`, 18563:12067) and Machines (`veil`,
18563:12326); no other Settings page does. `<PageHero art="…" />` takes the art as a variant
(`PageHeroArt`) and renders one decorative, `aria-hidden`, pointer-transparent box. Mount it as a
child of the stage, after any page sidebar panel and before the header; the stage must be its
containing block (`position: relative`: the agent page's `.agent-management`, Settings'
`[data-slot='overlay-main']`, which takes `relative` only while it shows a band). The box sits at the
stage's top from `--page-stage-nav` (0 where the page has none) at Figma's own geometry per art
(`--page-hero-min-width`, the panel width Figma draws it on, and `--page-hero-height`). The band keeps
that height on every stage (scaled in proportion it covered the whole page on a wide window) and a
narrower stage crops it at the far side. On a wider one `stream`, a band across the top, stretches
sideways; `tide` and `veil`, whose light is in the far top corner, stay Figma's size in that corner,
clear of the page's column (`tide` fades its top line in over 6rem where its box starts). Its following siblings become `position: relative` so they paint over it. The page frame
placeholder carries it too (`PageFrame.hero`), so it does not pop in when the page's code lands.

Each art is two baked images in `src/assets/` (`page-hero-<art>-dark.avif`, `-light.avif`) with
Figma's fade already in them, painted with one blend mode and nothing else: dark `screen`s a
navy-on-black image (black is a no-op), light `multiply`s a tinted-on-white one (white is a no-op), so
the band fades into whatever veil the stage paints. No mask, filter, gradient or fixed attachment at
paint time; it sits still while the page scrolls, and scrolling over it measured no cost against the
same page without it. `tide` is baked from the source image and Figma's mask (light: the art
excluded from the panel, then lightened with the brand blue, divided back out of the light ground);
`stream` and `veil` from Figma's own 2x renders of the panel's mask group with the panel's ground
taken back out (inverse screen for dark, a divide for light, the light grain floor lifted), cropped
where the art ends with a 48px fade. Keep each under ~150KB (tide 101/35KB, stream 50/16KB, veil
42/52KB, dark/light). A new art is a new `PageHeroArt` value plus its geometry and two
`--page-hero-art` rules in `page-hero.css`. A control drawn over the band needs a solid fill of its
own: a translucent ink fill vanishes over the art's brightest part (the agent header's overflow
button takes `--portal-surface-elevated`).

A page whose header opens with an eyebrow line (the agent page) starts its stage at
`--portal-page-eyebrow-top`, one eyebrow above `--portal-settings-top`, so its H1 lands where a
Settings page title does; below wide both are the page top.

### Routines (`app/routines/`)

The rail's Routines destination follows Figma "Routines final rev" (1081:29252) and is **the only place a
routine is created or changed**. It lists every agent's routines on this window's machine (the shared
`$cronJobs` snapshot, which the redesign's sidebar sync keeps at every profile). The panel (the shared
page-panel frame: panel at the rail's edge, `--page-nav-width`) holds New routine and the routines
themselves, as Chats lists chats, under NEEDS ATTENTION / SCHEDULED / PAUSED (/ FINISHED, only when a run
limit completed one) with a status dot and the agent's name as a tag; a search appears once the list
outgrows a glance. There is no overview row or table. With nothing selected the stage shows the first
routine in the panel's order (below wide, where the panel is a sheet, it shows the list itself until one
is opened); with no routines it is the empty state with New routine.

One routine on the stage: the breadcrumb (Routines › agent) at the page top like every page's first row,
the H1 with its status chip, and three actions, each with a tooltip on hover and keyboard focus: Run now
(Run routine while paused; Stop while a run is live), a Pause / Resume icon button and an Edit pencil.
Under it, while the last run went wrong, a danger-tint banner names which run ("Yesterday's run
failed"), its chip, the reason as one plain sentence (the backend's text behind Details), Dismiss and Retry.
Dismiss (also the × on a failed row under NEEDS ATTENTION) hides that one run's alert wherever the app counts
it; it is kept by machine, agent, routine and run (`routine-dismissal.ts`), never sent to the backend, and the
next failed run shows again. An overdue routine has no Dismiss: that is a live condition, not a run. One
card holds the instruction (mono, folding past eight lines) beside Frequency, Last ran, Next run and Send
results to, read in the app's own moment words; one column on compact. Run history is When · Duration ·
Outcome; outcome chips only where the backend recorded one (never a guessed success); each row's View
(View error for a failed run; a run with no chat says its reason in place) shows on hover, on focus and
always on touch. The history loads a batch of 20 as its end scrolls into view, up to the endpoint's 100.

**The sheet** (`routine-sheet.tsx`, `components/ui/sheet` from the stage's end, 640 wide, the whole
window on compact; the page's control language via `data-page-surface`) creates and edits. Create:
Agent (only when there is more than one), Start from Blank or Template, and nothing else until one is
picked. Template is the catalog for that agent by category with a search; picking one fills every field
from the job its defaults make (`prefill` on `/api/cron/blueprints`, skills kept). Then Name (optional),
Instruction, Frequency (a frequency "at" a time, read back in words under it once set; none picked at
first), Send results to, and Advanced collapsed (model, missed runs, run limit, remember last run, each
description in its info tooltip). The footer sits on the sheet's opaque fill: Cancel, Create in chat (a
new chat with the agent, its composer seeded), Create routine, and above them "First run: …" once a
frequency is set (`lib/routine-first-run.ts`). A created routine is selected and toasts. Edit is the same
sheet titled Edit "<name>", without Start from, the agent read only with its tooltip, and Delete routine /
Cancel / Save & update routine; Delete swaps the footer for "Delete this routine?" with Keep it (focused)
and Delete. Esc, the scrim and × close it and focus returns to its opener.

**Delete with Undo** (`routine-held-delete.ts`): a delete is held, not done, while its banner ("<name>
deleted." with Undo and ×, the stage's first row above the breadcrumb) is up. The routine is paused on its
owner and hidden, and the list lands on the next routine. Undo resumes it only if it was on; ×, deleting
another routine, leaving Routines or closing the window make the delete final. The hold is written down
first, so a window that closes or crashes mid-hold is finished on the next launch; Undo drops that note
before resuming, and a delete that fails shows the routine again, paused, never hidden.

An agent's Settings › Routines and its Overview's Routines are read only: each routine opens on the Routines
page, and New routine starts one there for that agent. A chat's items pane lists the routines of the chat's
agent first (a Routines section and tab; rev 11/16, 1264:40927), each with its schedule in words and an
error dot while it needs attention, and opens one on the Routines page. The chat list carries no routines;
runs never join Chats. The sidebar's scheduled-jobs section and the statusbar's Cron item are classic
only, and classic keeps `CronView`.

### Discovery: splashes and the notifications tray (`app/discovery/`)

Onboarding and discovery (Figma "Hermes web app onboarding and discovery", Phase 1) live in the
redesign only. A **splash** fills the chat area, never the window: it is the workspace pane's cover
(`KeptChatRoutes`' `cover`), so whatever it covers is inert and gets its focus back, while the rail
and the chat sidebar stay live and any click in them closes it (the click still goes where it was
going); it takes focus when opened from the tray and closes on Escape (`useSplashFrame`). Every
splash is the stage itself in the welcome's language: the launch's artwork under the stage veil,
edge to edge, and the 640 column with an eyebrow, the display title, one card of rows and the way
out. The rename splash ("Hermes got a new look", Figma E5 18677:29814, `SplashSurface`) is the
first: one row per rename in the alias table ("Sessions → Chats"), its line and the person's own
count; a row a pointer, focus or tap reaches rings its real place in the nav with a dashed elbow
(`NavSpotlight`, `--portal-layer-spotlight`), following that place every frame and drawing nothing
when it is not on screen; nothing is lit at rest. Escape, its button or a nav click marks it seen
through the one guidance seam (`store/guidance-ledger.ts`).

The **notifications tray** ("Notifications & updates", Figma E6 18677:29931) is the rail's bell
(above the account and status controls) opening a rail popover; Figma draws a sheet, the redesign
keeps the popover. Its items are a typed table (`TRAY_ITEMS` in `tray-items.tsx`): each publishes a
state atom (`null` = not listed; `news` = a token for what it announces) and a row, usually the
shared `TrayCard` (glyph, title, line, the action with its chevron), all in one welcome card. Under
the card: Open introduction (while the rename splash can be reopened), Mark all read (while a row
says New) and the footnote. The bell carries a brand-ink dot while any listed item has news not yet
seen; opening the tray sees it, and the rows that were new say so until it closes or Mark all read.
Community posts from the frames are not built.

The **usage-stats offer** (Figma 1335:32952, 1365:34379) is the redesign's place for classic's
composer strip: a card at the foot of the chat sidebar (`usage-stats-card.tsx`, its own slot under
the list on the sidebar's opaque fill, so no row hides under it or shows through), shown wherever the
sidebar is and nowhere else, waiting while the free-tier notice is up. Share with Nous and No thanks
save the answer through the same path as the strip; Details opens "Help improve Hermes", a short
dialog (`usage-stats-dialog.tsx`, painted by the classic consent host, so every rule about when to
ask holds) whose Share stats answers and whose Not now, × and Escape only close it; the re-ask reason
shows there. The card's × answers nothing: it moves the question into the tray (`deferred` in the
guidance ledger, so it survives reloads) until it is answered or the tray item's × clears it
(`store/usage-stats-offer.ts`). The copy promises a random ID, never anonymity.

A Webapp tab that was open when a newer build was deployed (E4 18677:29704) says so in the chat,
over the composer in the developer-view offer's place (`update-ready-notice.tsx`: the info line,
Refresh now and Later), and in the tray, and never reloads under the person: the new build loads at
the next new chat while nothing is running, on the next visit, or from "Refresh now"
(`store/new-version.ts`, `lib/deployed-build.ts`). Later puts the chat's notice away for the page;
the tray keeps it.

The desktop updater's dialog (`updates-overlay.tsx`, shared with classic) takes the welcome's
language in the redesign only while it pitches or installs an update (E2 18677:29477, E3
18677:29591, `updates-portal-views.tsx`): the column's width, the title and line, the update's real
notes (or changelog) as numbered rows, Update now and Maybe later, the release notes link; while
installing, each updater stage reached as a row, done or under way, over the real progress. A Windows
app update stops once to list the running work that will keep Hermes closed (`$updateRunningWork`) in the
same notice a backend update uses, in both looks. In a window too short for the pitch the body scrolls
under the pinned actions, and that notice is scrolled into view, since the next press confirms. Every other view of the dialog is classic's.

The **first-time splash** ("Welcome to Hermes", Figma "Prod - Desktop" › Onboarding 18695:17147) is
the second splash, for a new install (the verdict the rename splash records as `not_applicable`). It
is not a card on the stage but the stage itself (its veil over the art, edge to edge). The navigation
stays as it is while the splash is up, as under the rename splash: a sidebar that came and went with
a row's hover moved the whole page. Step 1 is a 640 column: eyebrow, display
title, one line, then Chats, Agents, Connections and Routines as rows in one card
(`--portal-welcome-card`); each row shows its line and its example together, never swapping one for
the other under the pointer. The card opens at rest, no row lit. The row a pointer, focus or tap last
reached is the place: it takes the card's selected fill, its name goes SemiBold and its glyph full,
while the heading, the other rows and the way on dim to `--portal-backdrop-opacity` (a fifth). Its
place glows on its own rail button (`data-splash-highlight`; `nav-spotlight.tsx`) instead of the
rename splash's dashed connector, and Chats always points at the rail's Chats button, never the chat
sidebar's agent group (Figma 18924:28898: a highlighted chat section must not read as opening the
sidebar). Connections is the redesign's word for the rail's Capabilities destination. Leaving the
list with the pointer clears the place; keyboard focus keeps it until focus leaves the list. The open
destination's selection stands down in the rail while a splash is up; the glow sits on the button
itself, so it holds at any UI scale. "Make it yours" leads to step 2: the accent's eight swatches
and Light / Dark in one card, "Make it beautiful" (the artworks the mode draws, as cards that run
the stage's width and fade off both sides), and the way in: Sign up and Look around where sign up is
required, one button elsewhere. A quiet Back on the eyebrow's line returns to step 1. Every control
is a native button or radio group; there is no ×: a nav click, Escape or the step's buttons close it.

The colours are the redesign's **accent** (`store/portal-accent.ts`, `<html data-portal-accent>`): the
brand gesture's fill, the ink on it, its ink and its tints (`--portal-raw-accent*`, `--portal-raw-brand-*`)
take the pick; the bright ones (yellow, green, cyan) carry the canvas navy as their on-brand ink and a
darkened light-mode ink, so no component special-cases them. The navy family (canvas, veils, panels,
the composer card, the sidebar's agent slabs) and the skin's own primary (`--dt-primary`, which a
shared component's default button outside pages and dialogs still paints) stay as they are. Every
accent keeps the blue's AA duties in both modes (`tokens/portal-accent-contrast.test.ts`).

A newcomer's empty chat is headed in two lines ("Welcome to Hermes Agent" over "What would you like
your agent to work on?", Figma 18695:18388; the heading names the hosted Portal where sign up is
required) and the composer asks for a task instead of rotating starters
(`app/discovery/starter-ideas.tsx`). The
starter-idea strip the spec drew under it (four ideas with their glyphs, then Hide) was removed
(HADESK-65). Where the visitor must sign up before anything runs (`store/visitor-access.ts`; no page
served today asks it), the composer's model
row is "Sign up to start", the chat sidebar's foot is "Create an Account" (before the usage-stats card,
which waits for it), and what they send is held, not sent: the chat shows their message and Hermes'
local answer with the way to sign up (`held-exchange.tsx`, 18695:18570), never as a transcript, and the
held message runs first once they are signed in.

As a newcomer settles in (Figma Onboarding 03, `$landingMoment` in `store/starter-ideas.ts`), the
heading follows: "Welcome back." after a first finished task (C4, C5), and "Good to see you again."
when their newest chat has been still for 30 days (C8; the next finished task settles it). At two
finished chats
"How's Hermes going so far?" (`check-in.tsx`, C7) takes the heading's place until it is answered or
dismissed; Dismiss puts it in the tray. Someone in Simple whose chat produced a code artifact is
offered the developer view (`developer-view-offer.tsx`, C6: Advanced, previewed while its row is
hovered, focused or tapped through the interface mode's in-memory override, stored only by Turn on)
once. Section 03 has its own 36px buttons (`.discovery-landing-action`).

A sign up that comes back without signing the visitor in (`?hermes_sign_in=failed`, read once) opens
**"Let's try signing in again"** (`sign-in-recovery.tsx`, 18732:33066 / 18695:19224) over the chat, the
first splash in line: the welcome splash's stage, column and card, with one row per step and a status
badge (`--portal-badge-*`: Your account UNVERIFIED, Your request SAVED only while a message is held,
Opening Hermes WAITING). Try again, Use another email and "Request a new one." all start sign up again
(the hand-off takes no hint for either); a nav click or Escape puts it away, back to the ordinary
signed-out app. It is the one place a failed sign in is told: the held answer and the tray's card stay
as they were. There is no "verified" screen: nothing tells the app that a visitor just came back signed
in while it is still opening.

### The chat sidebar is a variant

The chat sidebar (`app/chat/sidebar/portal/**`) is matched to "Prod - Desktop" (Panel 16292:15497).
Where it draws a state differently from the page language (row hover ink 4, the open chat marked by ink
alone, mono sentence-case captions, the r10 brand count pill, rimless mono keycaps, agent cards, its
inset focus rings), the sidebar keeps those values as its own named roles in `tokens/sidebar.css`
(`--portal-sidebar-*`) instead of the page roles. That is deliberate, not drift: change the sidebar there, and never point
page components at `--portal-sidebar-*`.

### Still to unify

Phase B unified cards (U1: 2% fill, 5% hairline, r4), page rhythm (U2: 32), page tabs (U3), in-card
dividers (U4: ink 3, light ink 5), row hover outside the sidebar (U5), danger (U10), display-lg (U11),
the text ladder outside the sidebar (U12), dialogs and drawers (U13: 24 padding and gap, 44px footer
actions), page focus rings (U16), brand selection (U17: 25% / light 12%), control and floating
states (U18) and units (U19: the guard finds no px or rem font size, line height or radius and its
baseline is empty; the agent pages, `agent-settings.css` and `settings-editor.css`, state every
length in rem or a token, with only strokes in px). Keycaps (U9: ink 4 under a 1px ink 14 rim, r3,
11px, on pages and the New agent row), badges (U21: status tones in `--portal-status-online` /
`--portal-status-pending`, brand tones in the brand roles), alerts (U22: the ink 2 / ink 5 / r4
card on pages and in dialogs, one status ink per variant on its icon) and field sizes (U23: 24 /
28 / 36 / 40px for xs / sm / default / lg, a danger stroke on an invalid field) are unified through
their data slots in `portal-controls.css`. What remains, one reviewable change per row:

| # | Role | Today: value · where | Winner |
|---|---|---|---|
| U6 | Neutral selection | the pane tab-strip's active tab (ink 5, no stroke) | ink 5 + 0.5px ink 5 stroke (1036:7409) |
| U7 | Caption | new-session picker label 0.08em/500/brand ink; gateway menu `tracking-[0.08em]` | 10/1.4, `--portal-tracking-caption` 0.06em, 400, tertiary (1036:7408) |
| U8 | Chip and Count | new-session tag 0.06em/500/r3; RUNNING/EMPTY chip line boxes | Chip h14 9/0.04em r2, Count h14 10/500 r2 (1036:7318, 856:3474) |
| U14 | Small text in mixed TSX | 14 sizes between 0.6 and 0.82rem and 0.07–0.2em tracking in the classic/portal branches | caption / micro / meta / ui sizes |
| U15 | Radius by role | `0.5rem` / `0.375rem` (agent overview menu and items), Tailwind `rounded-*` in redesign TSX (G2 warnings) | the seven `--portal-radius-*` roles |
| U20 | Spacing drift | off-grid insets: the catalog filter row's 15px gap (`catalog-discovery.css`); the agent sheet's 5px window inset and the agent directory's 35px section gap (`agent-settings.css`, kept exact in rem) | the 4px scale; Figma optical offsets keep `/* token-exempt */` |

### Rules of thumb

- A new colour must be a role in `color.css`. A new alpha is not allowed: pick
  the nearest ink step.
- A new size must be a type role. If none fits, the design or the language is
  wrong: change the language (here and in `tokens/`) first.
- Cards never nest. A card inside a disclosure body loses its fill and stroke.
- Blue means action or selection, never decoration.
- Status colour lives in dots, chips and one status label — never in row fills
  (except the chat sidebar's attention rows).
- A Figma one-off (a 23px optical offset) is encoded in the component with a
  `/* token-exempt: why */` comment, not as a token.
- Redesign-only TSX uses token-backed classes (the `ds-` utilities: `text-ds-caption`,
  `rounded-ds-card`, `bg-ds-card`, `text-ds-text-3`, from `tokens/tailwind.css`), not arbitrary
  visual values such as a literal rem size, a px radius or an inline colour mix: the
  `hermes-desktop/no-portal-arbitrary` lint warns on them.
- Status ink in any TSX, mixed included, is a status role: `ds-success`, `ds-warning`, `ds-danger`
  (`text-ds-warning`, `bg-ds-success/15`, `border-ds-danger/40`), not Tailwind's emerald / amber /
  red / rose scale. Under the redesign they read `--portal-status-online`,
  `--portal-status-attention` and `--portal-text-danger`; classic falls back to `--ui-green`,
  `--ui-status-warning` and the skin's `--dt-destructive`, each with its own light and dark value,
  so no `dark:` twin is needed. Diff, syntax, ANSI and chart colours are not statuses and keep
  their palettes (`app/redesign/status-roles.test.ts` lists each one).

### How to change a token

1. Edit the one line in `src/app/redesign/tokens/<group>.css` (dark in the base
   block, light in the `:not(.dark)` block).
2. Regenerate the tables: `python scripts/check_desktop_design_tokens.py --write-docs`
   (`scripts/check` fails while they are stale).
3. Look at it in dark, light and Glass, on the states the role appears in.
4. If the change unifies a "Still to unify" row, delete the legacy token and its row, and
   lower the guard's baseline (`--write-baseline`) in the same change.

`scripts/check` runs `check_desktop_design_tokens.py`: outside `tokens/`, redesign
CSS that restates a colour, an ink mix, a radius, a font size, tracking, a px
line height, a duration or a z-index fails once a file's count rises above its
ratchet (`scripts/desktop_design_tokens_baseline.json`, which may only go down),
and a `var(--portal-…)` naming an undefined token always fails.

### Adding a surface without drift

What is true today; extend this as the guards grow.

1. **Start from what exists.** A page is `PageHeader` / `PageTabs` on the page stage
   (`portal-pages.css`); a settings-like list is `SettingsCard` and its rows; controls, menus,
   dialogs and popovers are `components/ui/*`, which take the redesign's look through their
   `data-slot` (`portal-controls.css`, `portal-floating.css`). The in-app gallery
   (`app/redesign/design-system/`) shows every primitive; look there before writing a new row, chip,
   table or empty state.
2. **Put the stylesheet under the guard.** A stylesheet only the redesign renders goes on
   `_REDESIGN_ONLY` in `scripts/check_desktop_design_tokens.py` (every rule judged). In a stylesheet
   classic also renders, gate each rule on `:root[data-shell='portal']` (only gated rules are
   judged, and classic is untouched). A stylesheet on neither path is not checked at all.
3. **Write values as tokens.** Colour, ink mix, radius, font size, tracking, px line height,
   duration and z-index come from `src/app/redesign/tokens/`; in TSX use the `ds-` utilities. The
   guard rejects a new literal of those kinds in a judged rule, a `--portal-*` property given a
   literal outside `tokens/`, and a `var(--portal-…)` that nothing defines. A file's baseline count
   may only go down, so a new file starts at zero.
4. **A value with no token.** If it is a role the language lacks, add the token in `tokens/` (one
   role, named for what it is for, not its value), regenerate the tables (`--write-docs`) and use
   it. If it is a one-off the design asks for (an optical offset), keep the literal with
   `/* token-exempt: why */`.
5. **Not yet guarded, so on you:** spacing (padding, margin, gap), font weight, disabled opacity,
   and older `--ui-*` names in redesign-only CSS. Use the page and row tokens in `space.css` where
   one fits.
6. **Lint.** `hermes-desktop/no-portal-arbitrary` warns on arbitrary visual Tailwind values in
   redesign-only TSX; a new redesign-only folder joins its `files` list in `eslint.config.mjs`.

## Surfaces & elevation

Floating panels (base `Dialog`, route overlays, boot/install/update surfaces,
model-picker, onboarding, prompt overlays, notifications) use:

```
shadow-nous           /* downward-weighted, layered contact→ambient falloff */
border-(--stroke-nous) /* currentColor hairline, theme-adaptive */
```

Both are CSS vars in `src/styles.css` — tune in one place, everything inherits.
Don't add per-overlay `shadow-[…]` or `border-(--ui-stroke-secondary)`
one-offs; if elevation needs to change, change the token.

Menus and popovers use their own shared `shadow-md` +
`--ui-stroke-secondary` primitive treatment. Every floating list —
`DropdownMenu`, `Select`, and Popover + cmdk pickers
(`<PopoverContent variant="menu">` + `<Command variant="menu">`) — paints
through `src/components/ui/menu.ts`, so a list reads the same wherever it
opens. Typed fields with suggestions use `ComboboxInput`, never
`<input list>` + `<datalist>` (Chromium paints that as its own OS popup).

Drag affordances may use tokenized
dashed targets and local blur. These are semantic surface classes, not licenses
for call-site shadow or border inventions.

**Queued cards:** `CardStack` (`src/components/ui/card-stack.tsx`) consumes a live,
keyed list, retaining the current item when more arrive. Inline and floating
approvals and both toast placements share its gesture handling and geometry.
The Cursor-reference treatment uses one 96%-scale silhouette 7px above the
front, 220ms promotion, and 180ms upward clearance; no rotation or lateral throw
on button/keyboard decisions. Consumers supply the existing surface tokens and
own the exact-request response. Gestures never grant approval. Departing cards
are immediately inert; toasts can expand to the full live list. One persistent
transcript-level host owns approvals, independent of tool rows and assistant
message boundaries. Prepared approvals can precede tool.start: execution must
not relocate or remount the stack. While approvals remain, a real activity line
above the cards changes from awaiting approval to current-turn command status;
represented execution rows appear only when explicitly expanded. Empty text
continuations must not introduce paragraph gaps. Keep inline approvals beside
the conversation and let genuine content scroll normally; do not inject padding
or write scroll offsets to pin the decision. Preview this order with delayed
start and completion events, not pre-created tool rows. Final approval removal
retires both the painted card and its measured layout footprint; restoring tool
rows must not insert their full height before the outgoing stack can settle.
No completion callback may clear the measurement of a newly arrived card.
Reduced motion settles immediately without retaining empty clearance.

## Window background behavior

Settings → Appearance → Window layout offers **Minimize to tray**, off by default and
local to this desktop installation. When enabled, minimizing ordinary windows
hides them without stopping their work. Close, Alt+F4, and Cmd+Q keep their
normal behavior. The tray's **Show Hermes** restores hidden windows;
**Quit Hermes** asks and tears down like any other quit (see **Leaving the app**).
On macOS the tray lives in the menu bar; the Dock icon hides only when no normal
window remains visible and returns on restore. If the tray is unavailable,
ordinary minimize/close behavior is retained rather than hiding an unreachable app.

## Window glass

Glass defaults to **29% Tint, Sidebar only** in both light and dark appearances.
Fade defaults to zero so the content column and text stay opaque. Native frost
keeps its platform/appearance defaults. Explicitly saved settings take precedence;
changing defaults must not overwrite a user's existing choices. Where the OS has no
glass material (Windows before 11 22H2) the untouched window is solid. The shared
`apps/shared/src/translucency.ts` resolver owns these defaults for both the
renderer and Electron's first window paint.

## Stroke & color tokens

| Token                                        | Use                                                                                         |
| -------------------------------------------- | ------------------------------------------------------------------------------------------- |
| `--ui-stroke-primary…quaternary`             | hairlines, in descending strength                                                           |
| `--ui-stroke-tertiary`                       | the default in-panel divider / list hairline — and every bordered surface in the transcript |
| `--stroke-nous`                              | the overlay hairline (pairs with `shadow-nous`)                                             |
| `--ui-text-primary / -secondary / -tertiary` | text hierarchy                                                                              |
| `--ui-bg-quaternary`                         | soft control fill (secondary button)                                                        |
| `--ui-widget-surface-background`             | fill for inline chat widgets (`WIDGET_SHELL_CLASS`)                                         |
| `--chrome-action-hover`                      | hover fill for quiet controls                                                               |
| `--theme-primary`, `--ui-accent`             | brand/accent                                                                                |

Never hardcode `border-gray-*`, `bg-white`, `text-black`, etc. The two tiles in
`BrandMark` (white in light mode, `#0d1117` in dark) are the sanctioned literals
(the mark needs a fixed backdrop).

## Buttons — one component

`src/components/ui/button.tsx` is the single source. Pick a `variant` + `size`;
do **not** pass `h-*`, `px-*`, `py-*`, or icon-size overrides.

**Variants:** `default` (primary), `destructive`, `secondary` (soft fill —
the default non-primary look), `outline` (transparent + 1px inset ring, no
fill/shadow), `ghost`, `floating` (a control loose from any surface — opaque
popover fill + `shadow-md`, hover lifts the glyph only), `link`, `text`
(boxless quiet inline — "Cancel", "Clear"), `textStrong` (bold underlined
inline affordance — "Change", "Open logs").
`grip` is the quiet, fill-free drawer handle; pair it with size `grip` for a
48×16 hit area around a small horizontal ridge.

**Sizes:** `default`, `xs`, `sm`, `lg`, `inline` (flush, zero box — for buttons
that sit inside a heading/sentence; replaces `h-auto px-0 py-0`), `micro`
(status-stack/table-footers), and the icon family `icon` / `icon-xs` /
`icon-sm` / `icon-lg` / `icon-titlebar`.
`touch` provides a 44px minimum target for compact mobile navigation.

**Tooltips only when hover teaches something new.** `<Tip>` is for discovery,
not a tax on every icon. Ask: does hover reveal something the user cannot
already see or infer? If not, skip the tip; keep an `aria-label` for a11y.

Tip unlabeled chrome when the job (or a keybind / truncated path / host /
other detail) is not already on screen — toolbar / titlebar / statusbar icons,
`TipKeybindLabel` shortcuts, ownership chips, unlabeled icon grids.

Do **not** tip:

- Menu triggers (kebabs / ⋯ / `ActionsMenu` / `DropdownMenuTrigger`) — the
  affordance is "open menu"; verbs live in the menu. Never tip
  `"Actions for ${row title}"` / `"Project actions"` / `"Actions"`.
- Close / dismiss X buttons — the glyph is the label (`aria-label` only).
- Controls whose visible label already says what the tip would ("click to…",
  paraphrases of the same words, timer labels restating "Running").

Never use native HTML `title=` on buttons — unstyled, ~500ms OS delay, clashes
with the themed `Tip`. `src/components/ui/__tests__/no-native-title.test.ts`
fails on any `<button>` / `<Button>` that still carries `title=`.

**Tooltip timing.** A hover is not a click — the cursor crosses triggers on
the way somewhere else. `Tip` waits 200ms before the first open so a sweep
does not flash a trail. After a tip has opened the page is warm: the next
trigger within 300ms opens instantly. The cooldown starts on close, so a
hover a second later waits again. Once triggered, entrance has no animation.
Exit fades over 100ms and moves 0.125rem toward the anchor; reduced motion
disables the exit animation. `OverflowTip` stays on its own longer delay
(list titles must not trail while scanning). Bubbles use a 0.25rem radius.

**Tooltip placement.** Choose intent through `placement`: `control` above (default), `toolbar` below, `row` to the right, and `left-rail` / `right-rail` inward. Explicit `side` and `align` override the preference. Radix flips and shifts for collisions, keeps the arrow attached, and hides detached triggers. Controls and toolbars use their owning pane as a boundary; row descriptions and rails may extend into the window. Use `boundary="viewport"` for an intentional escape. For clipped text inside a row, pass `rowSelector` to `OverflowTip` so the tooltip opens beside the whole row and leaves the row's own buttons uncovered. Short labels size to content; descriptions wrap within 24rem and the available space, in one rounded bubble.

**Slash descriptions.** Keep autocomplete rows single-line and ellipsized, but reveal the complete catalog description to the right of the hovered row. Use the shared bounded tooltip, collision padding, and word wrapping; it must not intercept row selection. Catalog and completion producers preserve the full author-supplied description.

**Model search.** Model filters and their highlighted labels treat hyphens, dots, underscores and spaces equivalently. Preserve original label spelling inside marks. The shared highlighter remains literal for other surfaces such as the command palette; model callers explicitly opt in. Model identifier search does not use dictionary spellcheck.

**Keybind hints in tooltips.** On a tipped button bound to a rebindable hotkey,
use `<TipKeybindLabel actionId="..." />` — it reads the i18n label and the
current combo from `$bindings`. Pass `text={...}` only when the label is
context-dependent (e.g. "Show" / "Hide"). Never hardcode combos; always use
`useKeybindHint` or `TipKeybindLabel`.

Notes:

- Text buttons are square (no radius) and sized by padding + line-height (no
  fixed heights). Only icon buttons carry the shared 4px radius.
- SVGs inherit `size-3.5` (`size-3` at `xs`). Don't re-set icon size.
- Polymorph with `asChild` when the button must render as a link/Slot.

## Badges — one component

`src/components/ui/badge.tsx`. Variants: `default` (tinted primary), `muted`,
`success`, `warn`, `destructive`, `outline`, `solid` (primary fill — icon-corner counts).
Sizes: `default`, `xs`, `overlay` (titlebar glyph counts). The badge carries its
`data-variant`; the redesign paints the tones from it (`portal-controls.css`): `success` /
`warn` in the online / pending status inks on their own tint, `default` / `solid` in the
brand roles, `destructive` in the danger family. Pass a variant, not colour classes: the
redesign repaints by variant, so a colour override on a call site does not reach it.

## Profile rail

The profile rail keeps its create/import actions outside the scrolling squares.
Clipped horizontal edges reuse `edgeMask(edges, 'x')` from `fade-scroll.tsx`;
the default axis remains vertical for `FadeScroll`. Fitting content is unmasked,
and profile drag gestures temporarily remove the mask so the dragged square stays legible.

## Context-sensitive dialogs

Sudo password dialogs keep the backdrop unblurred (`DialogContent`'s
`blurBackdrop={false}`) and show the complete, selectable command before the
password field. Long commands wrap and scroll; missing backend context is
explicit, never inferred from another tool row. Other dialogs retain the shared
blurred backdrop.

## Form controls

- **`controlVariants`** (`src/components/ui/control.ts`) is the shared shape for
  `Input` / `Textarea` / `SelectTrigger`. New text-entry controls compose it, and carry
  `data-field-size` (their size): the redesign gives each size its own height from it (xs 24,
  sm 28, default 36, lg 40px) and strokes an `aria-invalid` field in the danger family.
- **`SearchField`** — borderless, underline-on-focus, auto-width. The only
  search input. Don't build boxed search bars; don't wrap it in a bordered tile.
  Empty lists hide their search field.
- **`SegmentedControl`** — the choice control for small mutually-exclusive sets
  (color mode, tool-call display, usage period). Replaces radio piles and
  pill rows.
- **`Switch`** (`size="xs"`) — bare, with `aria-label`. No bordered text wrapper.
- **`FanMenu`** (`src/components/ui/fan-menu.tsx`) — one hub control that
  fans sibling toggles out on hover: `direction` `vertical` | `horizontal`
  (split around the hub) | `arc`. Discs are `Button` `floating` off /
  `default` on; tips face outside the fan according to its geometry. Use it where a row of rarely
  touched toggles is costing input width (the composer's voice controls).

## Layout

In the browser-hosted Desktop, composer controls retain 44px targets on
coarse-pointer surfaces. Its collapse stages budget the actual control-size
token; below the two-target width budget, the context menu and Send occupy
separate rows rather than clipping or shrinking. Native Desktop keeps the
compact stages sized for 24px controls.
The voice engine split-button uses `--composer-voice-menu-size`: compact on
desktop, matching `--composer-control-size` on touch surfaces.
Narrow browser touch layouts show the current session tab with an open-tab
count. Its menu exposes every tab, while the new-tab action remains beside it.
In the browser-hosted Desktop, outside taps dismiss narrow sidebar overlays;
cancelled or scrolling gestures do not. Native Desktop keeps its overlay until
Escape, the toggle or hover-out. Touch transcript gestures select a pane without
focusing its composer.

- **Gutters:** `PAGE_INSET_X` (`src/app/layout-constants.ts`) for page side
  padding; `PAGE_INSET_NEG_X` to bleed a child to the edge. Don't hardcode
  `px-6`/`px-8` on pages.
- **Master/detail overlays:** `OverlaySplitLayout` + `OverlaySidebar` /
  `OverlayMain`. Cron, profiles, etc. ride this — don't rebuild a titlebar
  shell.
- **Settings subpages:** `OverlayNav` keeps navigation and disclosure separate:
  labels navigate; the shared `DisclosureCaret` button opens a branch without
  changing the page. Active paths reveal automatically, inactive paths stay
  folded unless manually opened. General comes first wherever present; parent
  labels and parent URLs open the first ordered subpage, never an overview or
  the last visited child. Explicit child links retain their destination;
  every parent and child uses the same Settings breadcrumb, without a duplicate
  icon-and-title heading. Page-level `SectionHeading page` retains actions and
  counts under breadcrumb-owned chrome; embedded callers keep their headings.
  Narrow windows keep every destination available in the shared navigation dropdown.
  Search and saved field links resolve to the owning child before highlighting.
- **Rows:** `ListRow` (settings `primitives.tsx`) for label/description/action
  rows. Flat, flush-left; no per-row indentation that fights flush headers.
- **No dividers between rows** unless the list genuinely needs them; prefer
  spacing. When you do need one, it's a single `--ui-stroke-tertiary` hairline.

## Panel titlebars

Top-edge panels extend into the native titlebar band. Their tab strips remain
inside their own zones so tab drops, focus, and split boundaries use the same
geometry. Panels without room beside the measured window controls place their
tabs on a full-width row below the controls. Minimized row groups use vertical
restore rails, including groups with multiple tabs; a zone that folds on a deep sash drag (the
redesign's chat sidebar) minimizes to that fold instead. Sidebar buttons and shortcuts
restore minimized or fully hidden side groups without changing the selected tab.
Lower panels keep local headers. Empty header space moves the window;
tabs and actions remain no-drag, with native-control space reserved from the
existing traffic-light and Window Controls Overlay measurements.

On macOS, native traffic lights use a 12-point left inset in every titled window.
Keep the renderer's startup fallback insets aligned with that position so the
adjacent toolbar and panel reservations do not jump when native state arrives.
Windows/Linux retain their previous toolbar startup fallback until native state arrives.

The left cluster shows sidebar, settings, layout editor, and HUD controls. Flip
and the right-sidebar toggle sit on the right; haptics remain in settings.
In Simple interface mode only sidebar, settings and the layout editor render,
and the reserved cluster width shrinks with them (`TITLEBAR_FIXED_TOOLS` is the
one table both the buttons and the width reservation read).
Holding Cmd (Ctrl off macOS) reveals small slot numbers over the target strip's
status dots after 400ms, without changing tab widths. Hints follow the same
binding and hovered/focused-zone resolver as the number shortcuts.

Tab close buttons fade the label with a content mask, not a painted gradient.
The tab reads its surface token directly so glass tint is painted only once.
Close glyphs keep a 24px hit area, including session tabs wrapped in context menus.
`PaneTab` owns its `data-slot` marker after forwarded props so composition cannot
disable that width or the label mask.

Sticky user messages clip covered scrolling content, including the gap above
them. Their wrappers stay unpainted; only the rounded user bubble owns a fill.
Clipping follows the pinned prompt and its live height without changing layout,
so glass and message-bubble transparency do not reveal scrolling text.

## Feedback & empty/error/loading states

- **Loading:** `Loader` (`src/components/ui/loader.tsx`) — animated math/ascii
  curves (`lemniscate-bloom` for long ops). Never ship the literal text
  "Loading…".
- **Errors:** `ErrorState` + the canonical `ErrorIcon` (no bg chip). One look
  for the React boundary, in-dialog errors, and the boot-failure banner. Pass
  nodes for title/description so Radix `DialogTitle`/`Description` can flow
  through for a11y.
- **Logs:** `LogView` — no bg, hairline border, tight padding, small mono.
  Every place we surface raw logs uses it.
- **Empty:** `EmptyState` for plain page bodies; `PanelEmpty` for overlay
  master/detail empties with an icon and action. Don't hand-roll a third
  centered empty.
- **Confirmation:** `ConfirmDialog` is the only way we ask "are you sure". It
  opens focused on Confirm, so `Enter` confirms and `Esc` cancels, and it owns
  the pending → done → close beat and the inline error — a call site passes an
  async `onConfirm` and nothing else. A third way out (e.g. "Remove from
  sidebar" beside "Delete worktree") goes in the one `secondaryAction` slot.
  Never `window.confirm`: it's an unstyled blocking Chromium modal. A handler
  that wants the answer inline instead of a mounted dialog calls `confirm()`
  from `src/store/confirm.ts`, which renders this same primitive through the
  single `ConfirmHost` at the shell — the way `notify()` backs notifications.
- **Leaving the app:** quitting or closing a window asks when it would lose
  something: unsaved file edits, unsaved text in a Browser page, or, when the app
  owns a server that stops with it (some SSH connections), a running chat. A
  chat that keeps running on its gateway is not a reason to ask. The question is
  the same `ConfirmDialog`, opened on the safe answer (`electron/app-question.ts`).
  Restarting to update asks about file edits the same way. The native box stays for
  a window that cannot show it, for a reload, and for prompts raised before any
  window exists.

## Chat typography

Appearance → Typography keeps **UI Scale** as whole-window zoom (100% by
default). **Chat Text Size** is a separate desktop-local multiplier (110% by
default) on conversation text and the composer editor, including floating and
inline-edit composers.
It does not resize the sidebar, settings, toolbars, media, or pane geometry.
Conversation size and line-height tokens are derived inside the transcript/editor
from their root base tokens; do not multiply the global tokens or nest CSS zoom.
In the redesign the working row under a running turn ("Working on …", "waiting for the first stream
chunk") is regular-weight text in full ink, quieted as a whole by `--portal-text-quiet-opacity` (the
ladder's floor, 50% dark / 64% light), never a pale ink under a second fade; its timer takes the brand
ink beside the brand pixel.

## Chat, tools & boot surfaces

- The transcript and composer are built on `@assistant-ui/react`. Extend the
  existing components under `src/components/assistant-ui` and
  `src/app/chat/composer`; do not fork a second markdown, message, tool-call, or
  approval renderer for one feature.
  The composer's local `ComposerStateInput` retains the hidden, non-tabbable
  plain-textarea binding; the visible contentEditable owns interaction, without
  an invisible autosizing input's layout work.
- `ComposerHeartField` in `src/app/chat/index.tsx` owns pet-visibility
  subscriptions: reaction hearts rise from the composer only when neither the
  in-window nor popped-out pet is present.
- **Inline widgets** — a tool result that renders as a panel the user reads or
  acts on (clarify, artifact card) wears `WIDGET_SHELL_CLASS`
  (`src/components/chat/widget-shell.ts`): shared radius, the
  `--ui-widget-surface-background` fill, no border. Its actions sit _outside_
  the panel, below it. Don't give one widget its own radius or fill.
- Bordered surfaces in the transcript (tables, fences, callouts, attachments)
  use `--ui-stroke-tertiary`. Not `border-border` — that's the app-wide
  default and reads too hot against the thread.
- Interactive directive chips in the composer expose their action on hover.
  The action stays visible for a 500ms grace period while the pointer crosses
  from the chip to the floating pill; leaving both dismisses it.
- A tool result may expose an inline action that opens a preview. It must not
  open the rail automatically.
- Tool rows reserve destructive red for explicit failures. Missing read paths and
  ambiguous exit-1 results use neutral notices, with details still available.
  Errors described inside returned data are not tool failures. Expanded failures
  show the actual explanation; supporting output keeps its normal text color.
- Nested transcript scrollers keep their height caps and hand vertical scrolling
  back to the thread at either edge (`overscroll-behavior-y: auto`), even when
  their content fits. Only the outer thread contains vertical overscroll;
  horizontal code/output boundaries may remain contained. Thinking previews
  follow new tokens only while near the bottom, preserving the user's reading
  position until they scroll back down.
- Composer status groups start collapsed except todos. Progress updates and queue
  pause/resume preserve the user's disclosure choice. Error banners meet the
  stack's top edge without a blank padding strip. File and preview links remain
  visible at the bottom of the stack, below the queue and all status groups.
  A centered ridge on the composer's top edge hides/reveals the entire stack,
  including the git row, with a short downward/upward drawer slide. Its choice
  persists per conversation and owner, not globally. Hidden sections stay
  mounted but inert so their disclosure choices survive; reduced motion is instant.
- Popping out a composer makes it the window's only visible composer. It keeps
  its viewport placement while a click or keyboard focus selects a chat pane;
  moving the pointer never does. Drafts, attachments and
  queues stay session-owned. Docking restores the individual pane composers.
  In either placement, the pointer over another chat leaves typing focus where it
  is: a held key, Enter above all, must never reach a chat the pointer merely
  crossed. Moving within the chat already in use hands typing focus back to its
  editor with its caret, unless a key is held down. Delayed focus callbacks
  cannot replace the chosen chat, and a live transcript selection is never
  cleared. Movement within the same pane
  must not flush React; deliberate Tab navigation and clicked controls still work.
  An inline message edit is a typing target of its own: opening one keeps focus
  in the edit editor, and neither its mount-time focus nor mouse movement while
  it is open hands the caret back to the pane composer.
  Active dictation or voice conversation pins the recipient until capture ends,
  keeping the microphone's stop controls and shortcut attached to its owner.
- Status-stack rows use `StatusRow` with a leading `dismiss` action, a state
  icon and optional trailing actions. `StatusDismissButton` owns the Codicon
  close button for previews, background tasks and queued prompts; do not swap
  it for a trash icon or a CSS glyph. Icons and controls align to the first text
  line, including messages with attachment metadata.
- `status-stack.css` owns the shared columns and `0.25rem` nesting step. Rows
  own their padding and full-width hover fill. `StatusControlRow` uses the same
  columns for goal/loop/heartbeat details; `StatusPendingIcon` supplies the
  dashed marker for tasks and criteria. The first row keeps its normal padding;
  the stack adds no extra top inset.
- Keep the rounded status card stationary, with the bounded scroll viewport
  inside it. The outer scroll boundary uses `overscroll-behavior-y: contain`;
  nested rosters and transcripts use `auto` so wheel input can hand off at an
  edge without trapping it or scrolling the chat behind the stack.
- Install, onboarding, connecting, boot failure, and reauthentication are
  distinct states with shared visual primitives. Preserve their recovery
  semantics when unifying appearance.
- A profile switch never covers the conversation. `ChatSwitchIndicator`
  escalates by elapsed time: nothing under 2s, a quiet corner pill tinted with
  the target profile's colour until 10s, then an inline strip above the thread
  saying sends will wait. A rejected rail switch ends in that strip's terminal
  failure with Retry; the rail square shows busy/failed, and the composer names
  where a send will go while the switch is pending. Paint-first sync (#89843)
  is the same component's quiet pill.
  `ProfileSquareContent` in `sidebar/profile-switcher.tsx` owns the square's
  spinner and badges; failure takes precedence over its inactive-session dot.
  The enclosing button retains the accessible state and drag/selection gestures.
  Retrying the same failed profile restarts the quiet grace period; an earlier
  attempt's stalled indicator must not carry into the new attempt.
  Send assurances follow the captured draft route or existing session owner,
  not an older activation still holding the switch queue. A new draft, source,
  or selected conversation invalidates the old Retry, including saved callbacks;
  retrying a still-current intent preserves its draft and captured source.
  Slash profile selections claim their intent before metadata lookup; stale
  lookups, activations, and launch-restore rollbacks cannot replace a newer draft.
- Guide startup has a dedicated landing screen with the shared long-operation
  Loader and a localized startup label. It remains active until the guide's
  saved conversation is loaded. No greeting, composer, Skip setup, or statusbar
  appears early. Reduced motion uses a static BrandMark and the same label.
  On readiness, reveal the real conversation and fade controls in over 100ms.
  Never fabricate progress, delay readiness for motion, or replace a resumed
  conversation with a new greeting.
- Respect `AppShell` overlay ownership. Persistent terminal/content layers,
  route overlays, dialogs, and boot surfaces must not compete through ad-hoc
  z-index literals. Pick a rung of the ladder in `styles.css` instead —
  `--z-modal-backdrop` / `--z-modal` / `--z-modal-popover`, `--z-over-modal`
  (toasts, tooltips, command surfaces) and `--z-over-modal-content`,
  `--z-switcher-backdrop` / `--z-switcher`, then the boot chain
  `--z-connecting` → `--z-onboarding` → `--z-setup` → `--z-crash`, then
  `--z-app-question` (whether to quit). Plain `z-10`/`z-20` are still right for stacking _within_ one component.

## Iconography & brand

- **Tabler** is the default component/chrome set. Import its curated aliases and
  `iconSize` scale from `src/lib/icons.ts`; do not import icon packages directly
  in feature code.
- **`Codicon`** is the compact editor/tool/status vocabulary. Use
  `src/components/ui/codicon.tsx`, including `codiconIcon()` where a
  Tabler-shaped component is required.
- Pick the vocabulary by semantic context and reuse the existing icon for an
  action. Do not introduce a third icon set or mix styles within one control
  group.
- **The redesign (portal shell) draws every one of those glyphs from
  Pixelarticons**, the brand set the Figma frames use. The swap is central:
  `src/lib/pixel-icons.ts` maps each Tabler alias and codicon name to its pixel
  twin (the Figma frame's icon where one draws the control), `src/lib/icons.ts`
  aliases and `Codicon` pick the set from the shell, and classic is untouched.
  A new alias or codicon needs a mapping entry (`KEEP_CLASSIC` for a brand or
  language mark); the type and `pixel-icons.test.tsx` fail without one. A role
  that the redesign draws differently from a shared glyph gets its own alias
  (`Gateway`: the classic globe, the redesign's `server`). Directional glyphs
  mirror in RTL from `RTL_MIRRORED`, not per component.
- **`BrandMark`** (`src/components/brand-mark.tsx`) is the brand glyph — the
  `nous-girl` mark on a fixed tile, theme-aware: black girl on white in light
  mode, white girl on the `#0d1117` dark tile in dark mode (keyed off
  `renderedMode` so bright surfaces in dark skins stay on the light mark).
  The marks are generated by `scripts/generate_icons.py` from the girl SVGs
  - squircle backgrounds (`assets/nous-girl-*.svg` × `assets/backgrounds/`).
    It replaced scattered Sparkles glyphs in updates / onboarding / about. Use it
    for hero/brand moments; don't reintroduce decorative star/sparkle icons.

## Motion

- Visible windows keep animating when another app takes focus. Hidden/minimized
  windows and inactive panes may pause; background polling stays focus-gated.
- Animated integer counts reuse `AnimatedInt` in `src/components/ui/diff-count.tsx`.
  Its spring updates the DOM directly without per-frame React renders.
- Quick, functional transitions (~100ms on controls). Respect
  `prefers-reduced-motion` for anything beyond a fade.
- Hover paints instantly; only the return eases. Put the transition on the
  resting state and drop it while hovered (`transition-colors duration-100
hover:transition-none`, or the CSS equivalent on `:hover`). A group that
  dims siblings goes instant too. Exceptions are named, e.g. the catalog
  card's arc border fades in and out.
- Choreographed exits (e.g. onboarding's "matrix" fade-down) stagger per-element
  then settle the surface — the outer container's fade is _delayed_ so it
  doesn't swallow the inner animation. Don't let a global fade race the detail.
- Motion follows state; it never delays state. Selection, drag targets, cancel,
  and pressed feedback paint in the current frame.
- Do not animate layout geometry with `transition-all` on a hot interaction.
  Name the properties, avoid backdrop-filter repaints during movement, and
  remove animation before masking a performance problem.

## Direct manipulation & performance

The app should feel instant under real load — long transcripts, several panes,
live streams. Design toward that:

- Direct manipulation paints first; persistence reconciles after and rolls back
  visibly on failure.
- Keep interaction feedback cheap: hot-path state stays local or narrowly
  derived, not wired into heavy trees; pointer work coalesces per frame.
- One drop region has one visual owner, and drop targets speak one affordance
  language across files, sessions, tabs, and panes. Overlapping targets resolve
  to the active one instead of stacking overlays.
- Forgiving geometry beats pixel-perfect triggers; edge actions live near their
  edge, not clustered in the center.
- Expensive stateful surfaces stay mounted when hidden. Visibility is not
  lifecycle.

Prove speed with realistic content. A fast empty-state demo says nothing about a
long transcript or a busy terminal.

## Keyboard & cancellation

- Keyboard ownership follows focus. The focused surface wins its keys; shell
  shortcuts must not steal a terminal's or editor's bindings.
- Zone tabs have one keyboard entry point at the selected tab. Arrows follow
  the strip's orientation; Home/End move focus, Enter/Space activate, and Tab
  leaves the tabs. Delete invokes an available close action and retains focus
  on a surviving sibling. Restoring a vertical rail retains its tab focus.
  The collapsed rail keeps the zone context menu on its outer surface; its
  inner tab list owns vertical keyboard navigation.
- Tab-header focus belongs to navigation: session activation and queued composer
  focus retries must not redirect it. Explicit composer focus still works.
  Entering a split's tab strip selects its visible chat as the typing recipient
  without moving focus into the editor; hidden tabs must not receive that input.
- Sidebar keyboard stops are real controls: session title, reorder handle and
  actions, not timestamps. Focus uses existing theme tokens, stays distinct from
  selection, and reveals hover-only controls. Focused/open actions replace their
  metadata tail; real metadata actions remain independently reachable.
- Focusing the Sessions sidebar preserves the last active chat's visual emphasis.
  Dimming still distinguishes session panes; sidebar navigation must not desaturate
  the chat or transfer its active highlight to a hidden primary tab.
- Focused and hovered chat panes both retain full color and opacity. Only panes
  that are neither focused nor hovered recede, with 20% desaturation.
- Register global shortcuts through the shared layer, not ad-hoc listeners.
- One cancel gesture does one thing: cancel the active interaction, or close the
  topmost dismissable surface — never both, never the control underneath.
- Cancellation is synchronous in the UI even if cleanup is async: overlays,
  cursors, and pending gesture state clear at once.
- Flows that deliberately cannot be dismissed (install/onboarding, destructive
  confirmation) must make that explicit.

## i18n

- Every user-facing string goes through `useI18n()` (`src/i18n/context.tsx`).
  No literals in JSX.
- **Update all locales together** — every catalog registered in
  `src/i18n/catalog.ts`. A string change in `en.ts` that skips the others is a
  regression (drifted punctuation, stale labels). Keep trailing-punctuation and
  tone consistent across all of them. `fr`, `de`, and `es` are complete
  `Translations` objects, so a key missing there fails the type check; the
  `defineLocale()` overlays fall back to English instead.
- **Sparse locales** (`ar`, `ru`) override the English base through
  `defineLocale()`. Large catalogs are split by topic: the Arabic source lives
  in `src/i18n/ar_<topic>.ts`, recomposed by `src/i18n/ar.ts`.
- **Shell wording** — the base catalog is classic's wording. Wording that differs only
  in the redesigned shell goes in `src/i18n/redesign/<locale>.ts` for every locale
  (see Terminology above), never in the base catalog and never as a `portal ? a : b`
  string at the call site.

## State (TypeScript)

The detailed state contract lives in the scoped
[`AGENTS.md`](./AGENTS.md). Visual code follows these essentials:

- Shared/cross-component state → small **nanostores**, not prop-drilling.
  Each feature owns its atoms; shared atoms live in `src/store`.
- Rendering components subscribe with `useStore`; non-render actions read with
  `$atom.get()`.
- Subscribe to derived coarse facts instead of high-frequency source atoms when
  the component does not render the full value.
- Colocated action modules over god hooks. A hook owns one narrow job.
- Keep persistence beside the atom that owns it. Route roots stay thin.
- Prefer `interface` for public props; extend React primitives
  (`React.ComponentProps<'button'>`, `Omit<…>`).

## Affordances

- `cursor-pointer` at the primitive level (Button, dropdown/select) — don't
  hardcode it per call site.
- Keep keyboard focus visible through existing control primitives and theme
  tokens; never globally suppress outlines or focus rings. Preserve native
  focus indicators on controls without a themed replacement. Titlebar actions
  have no active-background state.
- Each control has one focus treatment: its existing ring, outline, or field
  border. Suppress the native outline only when that replacement is visible.
  In forced-colors mode, use one system-color outline on the focused control
  (or its field wrapper); don't outline unfocused menu rows or containers.
  Keep command-picker input and selected-row fallback outlines inset so scroll
  and group clipping cannot cut off their edges.
  Inline message editors delegate focus chrome to their card border, just like
  the main composer; their inner contenteditable must not add a second outline.
- Keyboard users can activate image viewers and return to their available
  opener when the viewer closes. Composer focus-follow must preserve focus
  returning from a floating layer while updating the owning chat surface.
- `Esc` closes every dismissable overlay/dialog (install/onboarding excluded);
  close is an x-icon, not the word "Close".

## Before you add something — checklist

- [ ] Reuse a primitive (`Button`, `SearchField`, `SegmentedControl`,
      `ListRow`, `Loader`, `ErrorState`, `LogView`, `ConfirmDialog`) instead of
      forking one?
- [ ] Tokens (`--ui-*`, `shadow-nous`, `--stroke-nous`) — zero raw colors /
      one-off shadows?
- [ ] No `className` overriding a primitive's padding / size / radius / chrome?
- [ ] Tips only where hover teaches something new (no kebab / menu-trigger
      tips; unlabeled chrome that needs discovery gets `<Tip>` + `aria-label`)?
- [ ] No native `title=` on buttons?
- [ ] Keybind hints on tipped buttons use `useKeybindHint` / `TipKeybindLabel`?
- [ ] Overlay uses `shadow-nous` + `border-(--stroke-nous)`, no hard border?
- [ ] Flat — no card-in-card, no gratuitous row dividers?
- [ ] No automatic navigation, focus steal, or pane opening from background
      events?
- [ ] Direct manipulation paints immediately and rolls back cleanly on failure?
- [ ] Hot interactions avoid broad subscriptions, layout thrash, and
      `transition-all`?
- [ ] Keyboard ownership and single-action `Esc` behavior are correct?
- [ ] All registered locales updated for any new/changed string?
- [ ] `cursor-pointer`, focus ring, and `Esc`-to-close behave?
- [ ] Touched a primitive, token, or variant? Its named-contract entry in this
      file is updated in the same change.
- [ ] A new file in `src/components/ui/`? It has an entry in the design system
      page's registry (`src/app/redesign/design-system/registry/`), or a line in
      its `NOT_SHOWN` table saying why not.
