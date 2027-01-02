/**
 * Kanban — the founding plugin use case, now pure SDK-consumer work: a
 * first-class `/kanban` board page + sidebar nav row + a live statusbar count,
 * all reusing the existing `plugins/kanban/dashboard/plugin_api.py` REST router
 * through `ctx.rest` (namespace-scoped to `/api/plugins/kanban`). No new
 * backend, no core edits.
 *
 * Ships OFF by default (`defaultEnabled: false`): it inventories in
 * Capabilities ▸ Plugins and registers nothing until the user flips the switch.
 */

import './kanban.css'

import {
  cn,
  Codicon,
  type HermesPlugin,
  host,
  type KeybindContribution,
  KEYBINDS_AREA,
  PALETTE_AREA,
  type PaletteContribution,
  type RouteContribution,
  ROUTES_AREA,
  SIDEBAR_NAV_AREA,
  type SidebarNavContribution,
  STATUSBAR_AREAS,
  Tip,
  useQuery,
  useValue
} from '@hermes/plugin-sdk'

import { $boardSlug, bindApi, fetchStats, statsKey, useKanbanScope } from './api'
import { KanbanBoardPage } from './board'
import {
  DEPENDENCY_NEXT_ACTION,
  DEPENDENCY_PIN_ACTION,
  DEPENDENCY_PREVIOUS_ACTION,
  DEPENDENCY_RETURN_ACTION,
  DEPENDENCY_SCOPE_ACTION,
  returnToDependencySource,
  stepOfHovered,
  togglePinOfHovered,
  toggleScopeOfHovered
} from './dependency-overlay'
import { KANBAN_LOCALES } from './i18n'
import { $newTaskLane, useKanban } from './ui'

// Live "N running / ready" pill — one glance at fleet activity from anywhere,
// clicks through to the board. Reads the per-status counts (`/stats`), not the
// board: it is on every page, and a long-lived board is megabytes per event.
// Hidden when nothing is in flight (or unloaded).
function KanbanCount() {
  const k = useKanban()
  const scope = useKanbanScope()
  const slug = useValue($boardSlug)

  // Under the board key prefix, so the socket and every board edit refresh it
  // with the page; slow socketless heartbeat.
  const { data: stats } = useQuery({
    queryFn: () => fetchStats(slug),
    queryKey: statsKey(scope, slug),
    refetchInterval: 60_000
  })

  if (!stats) {
    return null
  }

  const count = (name: string) => stats.by_status[name] ?? 0
  const active = count('running') + count('ready')

  if (active === 0) {
    return null
  }

  return (
    <Tip label={k.countTip(count('running'), count('ready'))}>
      <button
        className={cn(
          'inline-flex h-full items-center gap-1 rounded-none px-1.5 text-[0.6875rem] tabular-nums transition-colors',
          'text-(--ui-text-tertiary) hover:bg-(--chrome-action-hover) hover:text-foreground'
        )}
        onClick={() => host.navigate('/kanban')}
        type="button"
      >
        <Codicon name="project" size="0.7rem" />
        <span>{active}</span>
      </button>
    </Tip>
  )
}

const plugin: HermesPlugin = {
  id: 'kanban',
  name: 'Kanban',
  description: 'Multi-agent task board — board page, sidebar entry, and a live in-flight count in the status bar.',
  defaultEnabled: false,
  register(ctx) {
    ctx.i18n.register(KANBAN_LOCALES)
    ctx.onDispose(bindApi(ctx.rest, ctx.storage, ctx.socket, { os: ctx.os, t: ctx.i18n.t }))

    // The plugin command pattern: ONE action id (`kanban.newTask`) wired into
    // two areas — a keybind (dispatch + rebindable panel row) and a palette row
    // whose `action` field points back at it, so ⌘K shows the live combo. The
    // handler is route-independent: it navigates to the page and parks the
    // request in `$newTaskLane`, so the hotkey works from anywhere, not just
    // while the board happens to be mounted.
    //
    // ⌘⌥N / Ctrl+Alt+N: `mod+n` is `session.new` and `mod+shift+n` is
    // `session.newWindow`, both core built-ins a plugin can't shadow. Adding
    // Alt keeps the "N for new" mnemonic on a chord core leaves free — it uses
    // `alt` only for the `mod+alt+1…9` profile slots, never with a letter. That
    // makes ⌘⌥<letter> the natural namespace for plugin commands.
    const newTask = () => {
      $newTaskLane.set('triage')
      host.navigate('/kanban')
    }

    ctx.registerMany([
      {
        id: 'page',
        area: ROUTES_AREA,
        data: { path: '/kanban' } satisfies RouteContribution,
        render: () => <KanbanBoardPage />
      },
      {
        id: 'count',
        area: STATUSBAR_AREAS.right,
        order: 80,
        render: () => <KanbanCount />
      }
    ])

    const registerLabels = () =>
      ctx.registerMany([
        {
          id: 'nav',
          area: SIDEBAR_NAV_AREA,
          order: 50,
          data: { codicon: 'project', label: ctx.i18n.t('nav'), path: '/kanban' } satisfies SidebarNavContribution
        },
        {
          id: 'open',
          area: PALETTE_AREA,
          data: {
            id: 'kanban.open',
            label: ctx.i18n.t('openBoard'),
            keywords: ['kanban', 'board', 'tasks', 'agents'],
            run: () => host.navigate('/kanban')
          } satisfies PaletteContribution
        },
        {
          id: 'new-task',
          area: PALETTE_AREA,
          data: {
            id: 'kanban.newTask',
            action: 'kanban.newTask',
            label: ctx.i18n.t('newTaskCommand'),
            keywords: ['kanban', 'task', 'new', 'create', 'triage'],
            run: newTask
          } satisfies PaletteContribution
        },
        {
          id: 'new-task',
          area: KEYBINDS_AREA,
          data: {
            id: 'kanban.newTask',
            category: 'view',
            defaults: ['mod+alt+n'],
            label: ctx.i18n.t('newTaskCommand'),
            run: newTask
          } satisfies KeybindContribution
        },
        {
          id: 'dependency-pin',
          area: KEYBINDS_AREA,
          data: {
            id: DEPENDENCY_PIN_ACTION,
            category: 'view',
            defaults: ['p'],
            label: ctx.i18n.t('dependencyPinShortcutLabel'),
            passthrough: true,
            run: togglePinOfHovered
          } satisfies KeybindContribution
        },
        {
          id: 'dependency-scope',
          area: KEYBINDS_AREA,
          data: {
            id: DEPENDENCY_SCOPE_ACTION,
            category: 'view',
            defaults: ['g'],
            label: ctx.i18n.t('dependencyScopeShortcutLabel'),
            passthrough: true,
            run: toggleScopeOfHovered
          } satisfies KeybindContribution
        },
        {
          id: 'dependency-return',
          area: KEYBINDS_AREA,
          data: {
            id: DEPENDENCY_RETURN_ACTION,
            category: 'view',
            defaults: ['o'],
            label: ctx.i18n.t('dependencyReturnShortcutLabel'),
            passthrough: true,
            run: returnToDependencySource
          } satisfies KeybindContribution
        },
        {
          id: 'dependency-previous',
          area: KEYBINDS_AREA,
          data: {
            id: DEPENDENCY_PREVIOUS_ACTION,
            category: 'view',
            defaults: ['up'],
            label: ctx.i18n.t('dependencyPreviousShortcutLabel'),
            passthrough: true,
            run: () => stepOfHovered(false)
          } satisfies KeybindContribution
        },
        {
          id: 'dependency-next',
          area: KEYBINDS_AREA,
          data: {
            id: DEPENDENCY_NEXT_ACTION,
            category: 'view',
            defaults: ['down'],
            label: ctx.i18n.t('dependencyNextShortcutLabel'),
            passthrough: true,
            run: () => stepOfHovered(true)
          } satisfies KeybindContribution
        }
      ])

    let disposeLabels = registerLabels()
    ctx.i18n.onLocaleChange(() => {
      disposeLabels()
      disposeLabels = registerLabels()
    })
  }
}

export default plugin
