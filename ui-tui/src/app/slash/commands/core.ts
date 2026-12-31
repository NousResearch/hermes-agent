import { forceRedraw, type MouseTrackingMode } from '@hermes/ink'
import type {
  ConfigFullResponse,
  ConfigSetResponse,
  SessionExportResponse,
  SessionHistoryResponse,
  SessionSaveResponse,
  SessionStatusResponse,
  SessionSteerResponse,
  SessionTitleResponse,
  SessionUndoResponse,
  SlashExecResponse
} from '@hermes/shared/gateway-types'
import { clipUnits } from '@hermes/shared/text-clip'

import { DASHBOARD_TUI_MODE, NO_CONFIRM_DESTRUCTIVE } from '../../../config/env.js'
import { dailyFortune, randomFortune } from '../../../content/fortunes.js'
import { hotkeys } from '../../../content/hotkeys.js'
import { type CopyItem, latestCodeBlocks, latestCommands } from '../../../domain/copyTargets.js'
import { t } from '../../../i18n/runtime.js'
import { writeClipboardText } from '../../../lib/clipboard.js'
import { writeOsc52Clipboard } from '../../../lib/osc52.js'
import { writeSessionExport } from '../../../lib/sessionExport.js'
import {
  configureDetectedTerminalKeybindings,
  configureTerminalKeybindings,
  isRemoteShellSession
} from '../../../lib/terminalSetup.js'
import type { Msg, PanelSection } from '../../../types.js'
import type { StatusBarMode } from '../../interfaces.js'
import { patchOverlayState } from '../../overlayStore.js'
import { getUiState, patchUiState, sessionCwd } from '../../uiStore.js'
import { openRewindPicker } from '../canonicalRewindPicker.js'
import { canonicalRewind, canonicalTitle } from '../canonicalSessionCommands.js'
import type { SlashCommand, SlashRunCtx } from '../types.js'

import { batteryCommand, flagFromArg, indicatorCommand, saveDisplayPref } from './display.js'

/** Native clipboard first, OSC 52 over SSH or when native tools fail (#31528). */
const copyOut = (text: string, okMessage: string, ctx: SlashRunCtx) => {
  const { sys } = ctx.transcript

  if (isRemoteShellSession(process.env)) {
    writeOsc52Clipboard(text)

    return sys(t('slashCmd.core.copy.sentOsc52'))
  }

  void writeClipboardText(text)
    .then(nativeOk => {
      if (ctx.stale()) {
        return
      }

      if (nativeOk) {
        sys(okMessage)
      } else {
        writeOsc52Clipboard(text)
        sys(t('slashCmd.core.copy.sentOsc52'))
      }
    })
    .catch(error => {
      if (!ctx.stale()) {
        sys(t('slashCmd.core.copy.failed', String(error)))
      }
    })
}

/** /copy code [n] — one fenced block's raw content; /copy cmd [n] — one shell
 *  command from the latest command-running turn. One item copies at once;
 *  several list numbered. Scopes after Muse Code's /copy picker. */
const copyScopedItem = (scope: 'cmd' | 'code', pick: string, ctx: SlashRunCtx) => {
  const { sys } = ctx.transcript

  const choose = (items: CopyItem[]) => {
    if (!items.length) {
      return sys(t(scope === 'code' ? 'slashCmd.core.copy.noCode' : 'slashCmd.core.copy.noCmd'))
    }

    const n = pick ? Number(pick) : 1

    if (pick && !(/^[1-9]\d*$/.test(pick) && n <= items.length)) {
      return sys(t('slashCmd.core.copy.invalidItem', String(items.length)))
    }

    if (!pick && items.length > 1) {
      const rows = items.map((item, i) => {
        const first = item.text.trim().split('\n', 1)[0] ?? ''

        return `${String(i + 1).padStart(2)}  ${item.label.padEnd(10)} ${first.length > 60 ? `${first.slice(0, 60)}…` : first}`
      })

      const head = t(
        scope === 'code' ? 'slashCmd.core.copy.pickCode' : 'slashCmd.core.copy.pickCmd',
        String(items.length)
      )

      return sys([head, ...rows, t('slashCmd.core.copy.pickHint', scope, String(items.length))].join('\n'))
    }

    const item = items[n - 1]!

    copyOut(item.text, t('slashCmd.core.copy.copiedItem', String(n), item.label), ctx)
  }

  if (scope === 'code') {
    return choose(latestCodeBlocks(ctx.local.getHistoryItems()))
  }

  // Tool calls never reach the TUI's Msg rows; the gateway's history projection carries their args.
  if (!ctx.sid) {
    return choose([])
  }

  ctx.gateway
    .rpc<SessionHistoryResponse>('session.history', { session_id: ctx.sid })
    .then(ctx.guarded<SessionHistoryResponse>(r => choose(latestCommands(r.messages ?? []))))
    .catch(ctx.guardedErr)
}

// The JSON spellings `session.save` (the pre-export RPC) can honour.
const LEGACY_SAVE_FORMATS = new Set(['json', 'snapshot'])

/** `/save [format] [filename] [redact|--redact]`: only a trailing token is the redact flag. */
const parseSaveArgs = (arg: string) => {
  const parts = arg.trim().split(/\s+/).filter(Boolean)
  const redact = /^-{0,2}redact$/i.test(parts.at(-1) ?? '')

  if (redact) {
    parts.pop()
  }

  const [format = 'json', filename] = parts

  return { filename, format, redact }
}

/** `/config`: the projection as indented `key: value` lines (YAML-shaped, like the classic CLI). */
const configLines = (value: Record<string, unknown>, indent: string): string[] =>
  Object.entries(value).flatMap(([key, v]) =>
    v && typeof v === 'object' && !Array.isArray(v)
      ? [`${indent}${key}:`, ...configLines(v as Record<string, unknown>, `${indent}  `)]
      : [`${indent}${key}: ${Array.isArray(v) ? JSON.stringify(v) : String(v)}`]
  )

// `/mouse` toggles between full tracking and off when called bare so the
// old binary muscle-memory still works. Explicit presets (wheel / buttons /
// all) target the tmux-friendly hover-free subsets.
const MOUSE_MODE_ALIASES: Record<string, MouseTrackingMode> = {
  all: 'all',
  any: 'all',
  button: 'buttons',
  buttons: 'buttons',
  click: 'buttons',
  full: 'all',
  off: 'off',
  on: 'all',
  scroll: 'wheel',
  wheel: 'wheel'
}

const mouseModeFromArg = (arg: string, current: MouseTrackingMode): MouseTrackingMode | null => {
  if (!arg || arg.trim().toLowerCase() === 'toggle') {
    return current === 'off' ? 'all' : 'off'
  }

  return MOUSE_MODE_ALIASES[arg.trim().toLowerCase()] ?? null
}

const PREVIEW_CHARS = 50

/** Clip a queued/steered prompt for the confirmation line. */
const previewOf = (text: string): string => `${text.slice(0, PREVIEW_CHARS)}${text.length > PREVIEW_CHARS ? '…' : ''}`

// `/statusbar battery|indicator [args]` runs the battery and indicator handlers (display.ts).
const STATUSBAR_SUBCOMMANDS: Record<string, SlashCommand> = { battery: batteryCommand, indicator: indicatorCommand }

// A prompt can arrive while undo inspects checkpoints. Match rows by identity, not prompt text.
const captureExchange = (ctx: SlashRunCtx) => {
  const rows = ctx.local.getHistoryItems()
  const start = rows.findLastIndex(row => row.role === 'user' && !row.userSource)
  // A truncated transcript may show only the tail of the exchange. Keep notices and slash echoes.
  const target = new Set(
    rows.slice(Math.max(0, start)).filter(row =>
      row.role === 'system' ? row.kind === 'trail' || row.kind === 'image' : row.userSource !== 'shell'
    )
  )

  return (current: Msg[]) => current.filter(row => !target.has(row))
}

export const coreCommands: SlashCommand[] = [
  {
    help: 'list commands + hotkeys',
    name: 'help',
    run: (_arg, ctx) => {
      // List only what this TUI runs: the classic CLI's /handoff is not offered here.
      const sections: PanelSection[] = (ctx.local.catalog?.categories ?? []).map(cat => ({
        rows: cat.pairs.filter(([command]) => ctx.offers(command)),
        title: cat.name
      }))

      if (ctx.local.catalog?.skillCount) {
        sections.push({ text: t('slashCmd.core.help.skillCommandsAvailable', String(ctx.local.catalog.skillCount)) })
      }

      sections.push(
        {
          rows: [
            ['/connectors', t('slashCmd.core.help.connectors')],
            ['/verbose details [hidden|collapsed|expanded|cycle]', t('slashCmd.core.help.detailsGlobal')],
            ['/verbose details <section> [hidden|collapsed|expanded|reset]', t('slashCmd.core.help.detailsSection')],
            ['/fortune [random|daily]', t('slashCmd.core.help.fortune')],
            ['/grid-test [cols]x[rows]', t('slashCmd.core.help.gridTest')],
            ['/dialog-test [zone]', t('slashCmd.core.help.dialogTest')]
          ],
          title: t('slashCmd.core.help.tuiSection')
        },
        { rows: hotkeys(), title: t('help.hotkeys') }
      )

      ctx.transcript.panel(ctx.ui.theme.brand.helpHeader, sections)
      ctx.ran?.()
    }
  },

  {
    aliases: ['exit'],
    help: 'exit hermes',
    name: 'quit',
    run: (_arg, ctx) => {
      // In the hosted dashboard chat there is no in-page restart path after
      // the PTY child exits, so quitting bricks the tab until a refresh. The
      // keyboard idle-exit (Ctrl+C / Ctrl+D) and SIGINT handling already refuse
      // to die in this mode (see useInputHandlers + entry.tsx); gate /exit and
      // /quit on the same DASHBOARD_TUI_MODE flag. Unlike the keyboard path
      // (which auto-starts a fresh chat), the explicit quit command refuses and
      // instructs the user to run /new themselves.
      if (DASHBOARD_TUI_MODE) {
        ctx.transcript.sys(t('slashCmd.core.quit.dashboardDisabled'))

        return
      }

      ctx.session.die()
    }
  },

  {
    help: 'update Hermes Agent to the latest version (exits TUI)',
    name: 'update',
    run: (_arg, ctx) => {
      if (DASHBOARD_TUI_MODE) {
        ctx.transcript.sys(t('slashCmd.core.update.dashboardDisabled'))

        return
      }

      ctx.transcript.sys(t('slashCmd.core.update.exiting'))
      // Exit code 42 signals the Python wrapper to exec `hermes update`.
      // Use dieWithCode for proper cleanup (gateway kill + Ink unmount).
      setTimeout(() => ctx.session.dieWithCode(42), 100)
    }
  },

  {
    aliases: ['scroll'],
    help: 'set mouse tracking preset [on|off|toggle|wheel|buttons|all]',
    name: 'mouse',
    run: (arg, ctx) => {
      const current = ctx.ui.mouseTracking
      const next = mouseModeFromArg(arg, current)

      if (next === null) {
        return ctx.transcript.sys(t('slashCmd.core.mouse.usage'))
      }

      patchUiState({ mouseTracking: next })
      queueMicrotask(() => ctx.transcript.sys(t('slashCmd.core.mouse.tracking', next)))
      saveDisplayPref(ctx, 'mouse', next)
    }
  },

  {
    aliases: ['new'],
    help: 'start a new session',
    name: 'clear',
    run: (arg, ctx, cmd) => {
      const isNew = cmd.startsWith('/new')
      const requestedTitle = isNew ? arg.trim() : ''

      // /new mid-turn leaves the running session alone: it keeps working in the background and
      // stays in the session switcher. Nothing ends, so there is nothing to confirm.
      if (isNew && getUiState().busy) {
        ctx.ran?.()

        return ctx.session.newLiveSession(t('slashCmd.core.clear.previousKeptRunning'), requestedTitle || undefined)
      }

      if (ctx.session.guardBusySessionSwitch(t('slashCmd.core.clear.switchSessions'))) {
        return
      }

      const commit = () => {
        ctx.ran?.()
        patchUiState({ status: t('slashCmd.core.clear.forgingSession') })
        ctx.session.newSession(
          isNew ? t('slashCmd.core.clear.newSessionStarted') : undefined,
          requestedTitle || undefined
        )
      }

      if (NO_CONFIRM_DESTRUCTIVE || !ctx.ui.destructiveSlashConfirm) {
        return commit()
      }

      patchOverlayState({
        confirm: {
          cancelLabel: t('slashCmd.core.clear.cancelLabel'),
          confirmLabel: isNew ? t('slashCmd.core.clear.confirmNew') : t('slashCmd.core.clear.confirmClear'),
          danger: true,
          detail: t('slashCmd.core.clear.detail'),
          onConfirm: commit,
          title: isNew ? t('slashCmd.core.clear.titleNew') : t('slashCmd.core.clear.titleClear')
        }
      })
    }
  },

  {
    help: 'force a full UI repaint',
    name: 'redraw',
    run: (_arg, ctx) => {
      forceRedraw(process.stdout)
      ctx.transcript.sys(t('slashCmd.core.redraw.done'))
    }
  },

  {
    help: 'show live session info',
    name: 'status',
    run: (_arg, ctx) => {
      if (!ctx.sid) {
        return ctx.transcript.sys(t('slashCmd.core.status.noActiveSession'))
      }

      if (ctx.gateway.gw?.isCanonical) {
        // The shared gateway serves /status as a session read; session.status is a legacy sidecar RPC.
        ctx.gateway.gw
          .request<SlashExecResponse>('slash.exec', { command: 'status', session_id: ctx.sid })
          .then(r => {
            if (!ctx.stale()) {
              ctx.transcript.page(r?.output || t('slashCmd.core.status.empty'), t('slashCmd.core.status.pageTitle'))
            }
          })
          .catch(ctx.guardedErr)

        return
      }

      ctx.gateway
        .rpc<SessionStatusResponse>('session.status', { session_id: ctx.sid })
        .then(
          ctx.guarded<SessionStatusResponse>(r =>
            ctx.transcript.page(r.output || t('slashCmd.core.status.empty'), t('slashCmd.core.status.pageTitle'))
          )
        )
        .catch(ctx.guardedErr)
    }
  },

  {
    help: 'set or show current session title',
    name: 'title',
    run: (arg, ctx) => {
      if (!ctx.sid) {
        return ctx.transcript.sys(t('slashCmd.core.title.noActiveSession'))
      }

      const title = arg.trim()

      if (ctx.gateway.gw?.isCanonical && (!arg || title)) {
        return canonicalTitle(title, ctx)
      }

      if (!arg) {
        ctx.gateway
          .rpc<SessionTitleResponse>('session.title', { session_id: ctx.sid })
          .then(
            ctx.guarded<SessionTitleResponse>(r => {
              const current = (r?.title ?? '').trim()
              ctx.transcript.sys(current ? t('slashCmd.core.title.current', current) : t('slashCmd.core.title.none'))
            })
          )
          .catch(ctx.guardedErr)

        return
      }

      if (!title) {
        return ctx.transcript.sys(t('slashCmd.core.title.usage'))
      }

      ctx.gateway
        .rpc<SessionTitleResponse>('session.title', { session_id: ctx.sid, title })
        .then(
          ctx.guarded<SessionTitleResponse>(r => {
            const next = (r?.title ?? title).trim()
            const suffix = r?.pending ? t('slashCmd.core.title.queuedSuffix') : ''
            patchUiState({ sessionTitle: next })
            ctx.transcript.sys(t('slashCmd.core.title.set', next, suffix))
          })
        )
        .catch(ctx.guardedErr)
    }
  },


  {
    aliases: ['ts'],
    help: 'toggle [HH:MM] timestamps on transcript messages [on|off|status]',
    name: 'timestamps',
    run: (arg, ctx) => {
      const mode = arg.trim().toLowerCase()
      const current = ctx.ui.timestamps

      // T10: `display.timestamps` (the classic CLI's key) through the owner's config.set; the
      // transcript repaints on the same frame, as /verbose density does.
      if (mode === 'status') {
        return ctx.transcript.sys(`timestamps ${current ? 'on' : 'off'}`)
      }

      const next = flagFromArg(mode, current)

      if (next === null) {
        return ctx.transcript.sys('usage: /timestamps [on|off|status]')
      }

      patchUiState({ timestamps: next })
      ctx.transcript.sys(`timestamps ${next ? 'on' : 'off'}`)
      // A refused write would revert on the next config refresh: say so instead of staying quiet.
      ctx.gateway.gw
        .request<ConfigSetResponse>('config.set', { key: 'timestamps', value: next ? 'on' : 'off' })
        .catch(ctx.guardedErr)
    }
  },

  {
    help: 'show the presentation settings the gateway serves for this profile',
    name: 'config',
    run: (_arg, ctx, cmd) => {
      // Main's sidecar ran the classic CLI's /config in its slash worker; keep that there.
      if (!ctx.gateway.gw?.isCanonical) {
        return void ctx.gateway.gw
          .request<SlashExecResponse>('slash.exec', { command: cmd.slice(1), session_id: ctx.sid })
          .then(r => !ctx.stale() && ctx.transcript.page(r?.output || '{}', 'Config'))
          .catch(ctx.guardedErr)
      }

      // T10: the owner's config.get `full` is the redacted presentation projection (display,
      // approvals, voice keybinding) — never provider/MCP/terminal config, which can hold secrets.
      // The client renders it; the classic CLI's full dump stays `hermes config`.
      ctx.gateway
        .rpc<ConfigFullResponse>('config.get', { key: 'full', ...(ctx.sid ? { session_id: ctx.sid } : {}) })
        .then(
          ctx.guarded<ConfigFullResponse>(r => {
            const lines = configLines(r.config ?? {}, '')

            ctx.transcript.page(lines.length ? lines.join('\n') : '{}', 'Config')
          })
        )
        .catch(ctx.guardedErr)
    }
  },


  {
    help: 'local fortune',
    name: 'fortune',
    run: (arg, ctx) => {
      const key = arg.trim().toLowerCase()

      if (!arg || key === 'random') {
        return ctx.transcript.sys(randomFortune())
      }

      if (['daily', 'stable', 'today'].includes(key)) {
        return ctx.transcript.sys(dailyFortune(ctx.sid))
      }

      ctx.transcript.sys(t('slashCmd.core.fortune.usage'))
    }
  },

  {
    help: 'copy selection or assistant message',
    name: 'copy',
    run: async (arg, ctx) => {
      const { sys } = ctx.transcript

      if (!arg && ctx.composer.hasSelection) {
        const text = await ctx.composer.selection.copySelection()

        if (text) {
          return sys(
            t(
              text.length === 1 ? 'slashCmd.core.copy.copiedCharsOne' : 'slashCmd.core.copy.copiedCharsOther',
              String(text.length)
            )
          )
        } else {
          return sys(t('slashCmd.core.copy.clipboardFailed'))
        }
      }

      if (arg && Number.isNaN(parseInt(arg, 10))) {
        const [scope = '', pick = ''] = arg.trim().split(/\s+/, 2)

        if (scope === 'code' || scope === 'cmd') {
          return copyScopedItem(scope, pick, ctx)
        }

        return sys(t('slashCmd.core.copy.usage'))
      }

      const all = ctx.local.getHistoryItems().filter(m => m.role === 'assistant')
      // Bare /copy takes the latest real answer, past an interrupt marker or a failure card.
      const target = arg ? all[Math.min(parseInt(arg, 10), all.length) - 1] : all.findLast(m => !m.noAnswer)

      if (!target) {
        return sys(t('slashCmd.core.copy.nothingToCopy'))
      }

      copyOut(target.text, t('slashCmd.core.copy.copied'), ctx)
    }
  },

  {
    help: 'attach clipboard image',
    name: 'paste',
    run: (arg, ctx) => (arg ? ctx.transcript.sys(t('slashCmd.core.paste.usage')) : ctx.composer.attachClipboardImage())
  },

  {
    aliases: ['compose'],
    help: 'compose your next prompt in $EDITOR (same as Ctrl+G)',
    name: 'prompt',
    run: (arg, ctx) => {
      if (arg) {
        // The TUI editor opens with the current composer draft; there is no
        // separate seed arg. Drop any inline text into the composer first so
        // it carries into the editor, matching the CLI's /prompt <text>.
        ctx.composer.setInput(arg)
      }

      void ctx.composer.openEditor().catch((err: unknown) => {
        ctx.transcript.sys(t('slashCmd.core.prompt.editorFailed', String(err)))
      })
    }
  },

  {
    help: 'configure IDE terminal keybindings for multiline + undo/redo',
    name: 'terminal-setup',
    run: (arg, ctx) => {
      const target = arg.trim().toLowerCase()

      if (target && !['auto', 'cursor', 'vscode', 'windsurf'].includes(target)) {
        return ctx.transcript.sys(t('slashCmd.core.terminalSetup.usage'))
      }

      const runner =
        !target || target === 'auto'
          ? configureDetectedTerminalKeybindings()
          : configureTerminalKeybindings(target as 'cursor' | 'vscode' | 'windsurf')

      void runner
        .then(result => {
          if (ctx.stale()) {
            return
          }

          ctx.transcript.sys(result.message)

          if (result.success && result.requiresRestart) {
            ctx.transcript.sys(t('slashCmd.core.terminalSetup.restartIde'))
          }
        })
        .catch(error => {
          if (!ctx.stale()) {
            ctx.transcript.sys(t('slashCmd.core.terminalSetup.failed', String(error)))
          }
        })
    }
  },

  {
    help: 'view gateway logs',
    name: 'logs',
    run: (arg, ctx) => {
      const text = ctx.gateway.gw.getLogTail(Math.min(80, Math.max(1, parseInt(arg, 10) || 20)))

      text
        ? ctx.transcript.page(text, t('slashCmd.core.logs.pageTitle'))
        : ctx.transcript.sys(t('slashCmd.core.logs.none'))
    }
  },

  {
    help: 'view current transcript (user + assistant messages)',
    name: 'history',
    run: (arg, ctx) => {
      // The CLI-side `/history` runs in a detached slash-worker subprocess
      // that never sees the TUI's turns — it only surfaces whatever was
      // persisted before this process started.  Render the TUI's own
      // transcript so `/history` actually reflects what the user just did.
      const items = ctx.local.getHistoryItems().filter(m => m.role === 'user' || m.role === 'assistant')

      ctx.ran?.()

      if (!items.length) {
        return ctx.transcript.sys(t('slashCmd.core.history.noConversation'))
      }

      const preview = Math.max(80, parseInt(arg, 10) || 400)

      const lines = items.map((m, i) => {
        const index = String(i + 1)

        const tag =
          m.role === 'user' ? t('slashCmd.core.history.youTag', index) : t('slashCmd.core.history.hermesTag', index)

        const toolCount = m.tools?.length ?? 0

        const body =
          m.text.trim() ||
          (toolCount
            ? t(
                toolCount === 1 ? 'slashCmd.core.history.toolCallsOne' : 'slashCmd.core.history.toolCallsOther',
                String(toolCount)
              )
            : t('slashCmd.core.history.empty'))

        const clipped = body.length > preview ? `${clipUnits(body, preview).trimEnd()}…` : body

        return `[${tag}]\n${clipped}`
      })

      ctx.transcript.page(lines.join('\n\n'), t('slashCmd.core.history.pageTitle'))
    }
  },

  {
    help: 'save the conversation: /save [json|md|html] [filename] [redact]',
    name: 'save',
    run: (arg, ctx) => {
      const hasConversation = ctx.local
        .getHistoryItems()
        .some(m => m.role === 'user' || m.role === 'assistant' || m.role === 'tool')

      if (!hasConversation) {
        return ctx.transcript.sys(t('slashCmd.core.save.noConversation'))
      }

      if (!ctx.sid) {
        return ctx.transcript.sys(t('slashCmd.core.save.noActiveSession'))
      }

      // T10: the shared owner renders the transcript (session.export) and Ink writes the file on
      // the user's machine, as the classic CLI's `/save [json|md|html] [filename] [redact]` did.
      // The same verb serves a remote Desktop, where the gateway's disk is not the user's.
      const { filename, format, redact } = parseSaveArgs(arg)

      if (ctx.gateway.gw?.isCanonical) {
        // The user's folder, fixed now: a local session's cwd, else the launch HERMES_CWD (a remote
        // session's folder names the gateway host's disk, not this one).
        const remote = Boolean(process.env.HERMES_TUI_GATEWAY_URL?.trim())
        const cwd = (remote ? process.env.HERMES_CWD : sessionCwd()) || process.cwd()

        // The write is the user's accepted request: it runs even when another slash has started
        // since (the stale-flight guard drops only the success notice; a failure always shows).
        return void ctx.gateway
          .rpc<SessionExportResponse>('session.export', { format, redact, session_id: ctx.sid })
          .then(r => {
            if (!r) {
              return
            }

            try {
              const notice = t('slashCmd.core.save.saved', writeSessionExport(r, filename, cwd))

              if (!ctx.stale()) {
                ctx.transcript.sys(notice)
              }
            } catch (e) {
              ctx.transcript.sys(`${t('slashCmd.core.save.failed')}: ${e instanceof Error ? e.message : String(e)}`)
            }
          })
          .catch(ctx.guardedErr)
      }

      // A listener without session.export (HERMES_TUI_GATEWAY_URL on an older or non-authority
      // gateway): its session.save writes default-named, unredacted JSON on the gateway host, so
      // only a plain /save may use it, as the CLI and Desktop do.
      if (redact || filename || !LEGACY_SAVE_FORMATS.has(format.toLowerCase())) {
        return ctx.transcript.sys(t('slashCmd.core.save.legacyRefused'))
      }

      ctx.gateway
        .rpc<SessionSaveResponse>('session.save', { session_id: ctx.sid })
        .then(
          ctx.guarded<SessionSaveResponse>(r => {
            const file = r?.file

            if (file) {
              ctx.transcript.sys(t('slashCmd.core.save.savedOnHost', file))
            } else {
              ctx.transcript.sys(t('slashCmd.core.save.failed'))
            }
          })
        )
        .catch(ctx.guardedErr)
    }
  },


  {
    aliases: ['sb'],
    help: 'status bar position (on|off|top|bottom)',
    name: 'statusbar',
    run: (arg, ctx) => {
      const [sub = '', ...rest] = arg.trim().split(/\s+/)
      const owner = Object.hasOwn(STATUSBAR_SUBCOMMANDS, sub.toLowerCase()) ? STATUSBAR_SUBCOMMANDS[sub.toLowerCase()] : undefined

      if (owner) {
        const subArg = rest.join(' ')

        return owner.run(subArg, ctx, `/${owner.name}${subArg ? ` ${subArg}` : ''}`)
      }

      const mode = arg.trim().toLowerCase()
      const toggle: StatusBarMode = ctx.ui.statusBar === 'off' ? 'top' : 'off'

      const next: null | StatusBarMode =
        !mode || mode === 'toggle'
          ? toggle
          : mode === 'on' || mode === 'top'
            ? 'top'
            : mode === 'off' || mode === 'bottom'
              ? mode
              : null

      if (!next) {
        return ctx.transcript.sys(t('slashCmd.core.statusbar.usage'))
      }

      patchUiState({ statusBar: next })
      queueMicrotask(() => ctx.transcript.sys(t('slashCmd.core.statusbar.state', next)))
      saveDisplayPref(ctx, 'statusbar', next)
    }
  },


  {
    aliases: ['q'],
    help: 'inspect or enqueue a message',
    name: 'queue',
    run: (arg, ctx) => {
      if (!arg) {
        const count = ctx.composer.queueRef.current.length

        return ctx.transcript.sys(
          t(count === 1 ? 'slashCmd.core.queue.countOne' : 'slashCmd.core.queue.countOther', String(count))
        )
      }

      ctx.composer.enqueue(arg)
      ctx.transcript.sys(t('slashCmd.core.queue.queued', previewOf(arg)))
    }
  },

  {
    aliases: ['s'],
    help: 'inject a message after the next tool call (no interrupt)',
    name: 'steer',
    run: (arg, ctx) => {
      const payload = arg?.trim() ?? ''

      if (!payload) {
        return ctx.transcript.sys(t('slashCmd.core.steer.usage'))
      }

      // If the agent isn't running, fall back to the queue so the user's
      // message isn't lost — identical semantics to the gateway handler.
      if (!ctx.ui.busy || !ctx.sid) {
        ctx.composer.enqueue(payload)
        ctx.transcript.sys(t('slashCmd.core.steer.noActiveTurnQueued', previewOf(payload)))

        return
      }

      ctx.gateway
        .rpc<SessionSteerResponse>('session.steer', {
          session_id: ctx.sid,
          text: payload,
          ...(ctx.gateway.gw.isCanonical && ctx.ui.info?.execution_generation !== undefined
            ? { execution_generation: ctx.ui.info.execution_generation }
            : {})
        })
        .then(
          ctx.guarded<SessionSteerResponse>(r => {
            if (r?.status === 'queued') {
              ctx.transcript.sys(t('slashCmd.core.steer.queued', previewOf(payload)))
            } else {
              // The turn ended before the steer landed (#64578): keep the words as the next turn.
              ctx.composer.enqueue(payload)
              ctx.transcript.sys(t('slashCmd.core.steer.rejected'))
            }
          })
        )
        .catch(ctx.guardedErr)
    }
  },

  {
    help: 'undo last exchange',
    name: 'undo',
    run: (_arg, ctx) => {
      if (!ctx.sid) {
        return ctx.transcript.sys(t('slashCmd.core.undo.nothing'))
      }

      if (ctx.gateway.gw?.isCanonical) {
        return canonicalRewind('undo', ctx)
      }

      const removeTarget = captureExchange(ctx)

      ctx.gateway.rpc<SessionUndoResponse>('session.undo', { session_id: ctx.sid }).then(
        ctx.guarded<SessionUndoResponse>(r => {
          if ((r.removed ?? 0) > 0) {
            ctx.transcript.setHistoryItems(removeTarget)
            ctx.transcript.sys(
              t(r.removed === 1 ? 'slashCmd.core.undo.undidOne' : 'slashCmd.core.undo.undidOther', String(r.removed))
            )

            if (r.undo_hint?.text) {
              ctx.transcript.sys(r.undo_hint.text)
            }
          } else {
            ctx.transcript.sys(t('slashCmd.core.undo.nothing'))
          }
        })
      )
    }
  },

  {
    help: 'rewind to an earlier prompt: edit and resend it, or fork from it (also Esc Esc on an empty composer)',
    name: 'rewind',
    run: (_arg, ctx) => openRewindPicker(ctx)
  },

  {
    help: 'retry last user message',
    name: 'retry',
    run: (_arg, ctx) => {
      // The durable transcript names the turn to retry, so a resumed session retries too.
      if (ctx.sid && ctx.gateway.gw?.isCanonical) {
        return canonicalRewind('retry', ctx)
      }

      const last = ctx.local.getLastUserMsg()

      if (!last) {
        return ctx.transcript.sys(t('slashCmd.core.retry.nothing'))
      }

      if (!ctx.sid) {
        return ctx.transcript.send(last)
      }

      const removeTarget = captureExchange(ctx)

      ctx.gateway.rpc<SessionUndoResponse>('session.undo', { intent: 'retry', session_id: ctx.sid }).then(
        ctx.guarded<SessionUndoResponse>(r => {
          if ((r.removed ?? 0) <= 0) {
            return ctx.transcript.sys(t('slashCmd.core.retry.nothing'))
          }

          ctx.transcript.setHistoryItems(removeTarget)
          ctx.transcript.send(last)
        })
      )
    }
  }
]
