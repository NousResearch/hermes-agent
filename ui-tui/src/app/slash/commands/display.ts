import type { ConfigGetValueResponse, ConfigSetResponse, SystemBatteryResponse } from '@hermes/shared/gateway-types'

import { isSectionName, nextDetailsMode, parseDetailsMode, SECTION_NAMES } from '../../../domain/details.js'
import { t } from '../../../i18n/runtime.js'
import { DEFAULT_INDICATOR_STYLE, INDICATOR_STYLES, type IndicatorStyle } from '../../interfaces.js'
import { patchUiState } from '../../uiStore.js'
import type { SlashCommand, SlashRunCtx } from '../types.js'

// Display-preference handlers run only through their umbrella commands: `/verbose
// focus|details|density` (session.ts) and `/statusbar battery|indicator` (core.ts). Their old bare
// names are retired (`retiredSlashNotice`), so no slash table lists these entries. Living below both
// keeps core.ts and session.ts from importing each other. The entries stay literal array blocks:
// scripts/gen_gateway_command_parity.py reads each block's RPC calls.

// Client display preferences: written to the profile's config.yaml by either backend (the shared
// owner's config.set serves them profile-wide, like the sidecar). `/verbose focus` names the session on the
// shared owner so its tool-progress mode follows at once (the sidecar's session read it from config).
export const saveDisplayPref = (ctx: SlashRunCtx, key: string, value: string) => {
  const session = key === 'focus' && ctx.gateway.gw?.isCanonical && ctx.sid ? { session_id: ctx.sid } : {}

  ctx.gateway.rpc<ConfigSetResponse>('config.set', { key, value, ...session }).catch(() => {})
}

export const flagFromArg = (arg: string, current: boolean): boolean | null => {
  if (!arg) {
    return !current
  }

  const mode = arg.trim().toLowerCase()

  if (mode === 'on') {
    return true
  }

  if (mode === 'off') {
    return false
  }

  if (mode === 'toggle') {
    return !current
  }

  return null
}

const RESET_WORDS = new Set(['reset', 'clear', 'default'])
const CYCLE_WORDS = new Set(['cycle', 'toggle'])

export const [densityCommand, detailsCommand, focusCommand, batteryCommand, indicatorCommand]: SlashCommand[] = [
  {
    help: 'toggle compact display',
    name: 'density',
    run: (arg, ctx) => {
      const next = flagFromArg(arg, ctx.ui.compact)

      if (next === null) {
        return ctx.transcript.sys(t('slashCmd.core.density.usage'))
      }

      patchUiState({ compact: next })
      queueMicrotask(() => ctx.transcript.sys(t('slashCmd.core.density.state', next ? 'on' : 'off')))
      saveDisplayPref(ctx, 'density', next ? 'on' : 'off')
    }
  },

  {
    aliases: ['detail'],
    help: 'control agent detail visibility (global or per-section)',
    name: 'details',
    run: (arg, ctx) => {
      const { gateway, transcript, ui } = ctx

      if (!arg) {
        gateway
          .rpc<ConfigGetValueResponse>('config.get', { key: 'details_mode' })
          .then(r => {
            if (ctx.stale()) {
              return
            }

            const mode = parseDetailsMode(r?.value) ?? ui.detailsMode
            patchUiState({ detailsMode: mode, detailsModeCommandOverride: false })

            const overrides = SECTION_NAMES.filter(s => ui.sections[s])
              .map(s => `${s}=${ui.sections[s]}`)
              .join(' ')

            transcript.sys(t('slashCmd.core.details.current', mode, overrides ? `  (${overrides})` : ''))
          })
          .catch(() => !ctx.stale() && transcript.sys(t('slashCmd.core.details.current', ui.detailsMode, '')))

        return
      }

      const [first, second] = arg.trim().toLowerCase().split(/\s+/)

      if (second && isSectionName(first)) {
        const reset = RESET_WORDS.has(second)
        const mode = reset ? null : parseDetailsMode(second)

        if (!reset && !mode) {
          return transcript.sys(t('slashCmd.core.details.sectionUsage'))
        }

        const { [first]: _drop, ...rest } = ui.sections

        patchUiState({ sections: mode ? { ...rest, [first]: mode } : rest })
        transcript.sys(t('slashCmd.core.details.section', first, mode ?? t('slashCmd.core.details.reset')))
        saveDisplayPref(ctx, `details_mode.${first}`, mode ?? '')

        return
      }

      const next = CYCLE_WORDS.has(first ?? '') ? nextDetailsMode(ui.detailsMode) : parseDetailsMode(first)

      if (!next) {
        return transcript.sys(t('slashCmd.core.details.usage'))
      }

      const sections = Object.fromEntries(SECTION_NAMES.map(section => [section, next]))

      patchUiState({ detailsMode: next, detailsModeCommandOverride: true, sections })
      transcript.sys(t('slashCmd.core.details.current', next, ''))
      saveDisplayPref(ctx, 'details_mode', next)
    }
  },

  {
    help: 'toggle focus view — show only your prompt and the final response [on|off|status]',
    name: 'focus',
    run: (arg, ctx) => {
      const mode = arg.trim().toLowerCase()
      const current = ctx.ui.focusView

      // `/verbose focus status` reports without writing, matching the CLI surface.
      if (mode === 'status' || mode === 'show' || mode === '?') {
        return ctx.transcript.sys(current ? t('slashCmd.core.focus.statusOn') : t('slashCmd.core.focus.statusOff'))
      }

      const next = flagFromArg(mode, current)

      if (next === null) {
        return ctx.transcript.sys(t('slashCmd.core.focus.usage'))
      }

      // Display-only: Python owns the tool_progress stash/restore so focus off
      // returns to whatever /verbose mode the user had. Optimistically patch the
      // badge so the status bar flips on the same frame.
      patchUiState({ focusView: next })
      queueMicrotask(() =>
        ctx.transcript.sys(next ? t('slashCmd.core.focus.enabled') : t('slashCmd.core.focus.disabled'))
      )
      saveDisplayPref(ctx, 'focus', next ? 'on' : 'off')
    }
  },

  {
    help: 'toggle a color-coded battery indicator in the status bar [on|off|status]',
    name: 'battery',
    run: (arg, ctx) => {
      const mode = arg.trim().toLowerCase()

      // `/statusbar battery status` reports the current setting plus a live reading,
      // matching the CLI surface. Fetch on demand so it works even while the
      // indicator (and its poller) is off.
      if (mode === 'status' || mode === 'show') {
        const state = ctx.ui.battery ? 'on' : 'off'

        ctx.gateway
          .rpc<SystemBatteryResponse>('system.battery', {})
          .then(r => {
            if (r?.available && typeof r.percent === 'number') {
              ctx.transcript.sys(
                t('slashCmd.core.battery.statusLive', state, r.plugged ? '⚡' : '🔋', String(r.percent))
              )
            } else {
              ctx.transcript.sys(t('slashCmd.core.battery.statusNoBattery', state))
            }
          })
          .catch(() => ctx.transcript.sys(t('slashCmd.core.battery.state', state)))

        return
      }

      const next = flagFromArg(arg, ctx.ui.battery)

      if (next === null) {
        return ctx.transcript.sys(t('slashCmd.core.battery.usage'))
      }

      patchUiState({ battery: next, ...(next ? {} : { batteryStatus: null }) })
      queueMicrotask(() => ctx.transcript.sys(t('slashCmd.core.battery.state', next ? 'on' : 'off')))
      saveDisplayPref(ctx, 'battery', next ? 'on' : 'off')
    }
  },

  {
    help: 'pick the busy indicator: kaomoji (default), emoji, unicode (braille), or ascii',
    name: 'indicator',
    usage: `/statusbar indicator [${INDICATOR_STYLES.join('|')}]`,
    run: (arg, ctx) => {
      const value = arg.trim().toLowerCase()

      if (!value) {
        return ctx.gateway
          .rpc<ConfigGetValueResponse>('config.get', { key: 'indicator' })
          .then(
            ctx.guarded<ConfigGetValueResponse>(r =>
              ctx.transcript.sys(t('slashCmd.session.indicator.current', r.value || DEFAULT_INDICATOR_STYLE))
            )
          )
      }

      if (!(INDICATOR_STYLES as readonly string[]).includes(value)) {
        return ctx.transcript.sys(t('slashCmd.session.indicator.usage', INDICATOR_STYLES.join('|')))
      }

      ctx.gateway.rpc<ConfigSetResponse>('config.set', { key: 'indicator', value }).then(
        ctx.guarded<ConfigSetResponse>(r => {
          if (!r.value) {
            return
          }

          // Hot-swap the running TUI immediately so the next render
          // uses the new style without waiting for the 5s mtime poll
          // to re-apply config.full.
          patchUiState({ indicatorStyle: value as IndicatorStyle })
          ctx.transcript.sys(t('slashCmd.session.indicator.switched', r.value))
        })
      )
    }
  }
]
