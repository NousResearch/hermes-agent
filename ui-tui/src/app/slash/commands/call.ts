import type { SlashExecResponse, VoiceCallResponse } from '@hermes/shared/gateway-types'

import { t } from '../../../i18n/runtime.js'
import { rpcErrorMessage } from '../../../lib/rpc.js'
import type { SlashCommand, SlashRunCtx } from '../types.js'

const CALL_SUBCOMMANDS = ['on', 'off', 'status'] as const

type CallSub = (typeof CALL_SUBCOMMANDS)[number]

const isCallSub = (value: string): value is CallSub => (CALL_SUBCOMMANDS as readonly string[]).includes(value)

const hangUpWord = (r: VoiceCallResponse) => r.stop_phrases?.[0] ?? 'stop'

const runStatus = (ctx: SlashRunCtx, sid: string) =>
  ctx.gateway
    .rpc<VoiceCallResponse>('voice.call', { action: 'status', session_id: sid })
    .then(
      ctx.guarded<VoiceCallResponse>(r => {
        if (r.active) {
          return ctx.transcript.sys(t('slashCmd.session.call.active'))
        }

        ctx.transcript.sys(r.holder ? t('slashCmd.session.call.busy', r.holder) : t('slashCmd.session.call.idle'))
      })
    )
    .catch(ctx.guardedErr)

const runOff = (ctx: SlashRunCtx, sid: string) =>
  ctx.gateway
    .rpc<VoiceCallResponse>('voice.call', { action: 'off', session_id: sid })
    .then(
      ctx.guarded<VoiceCallResponse>(r => {
        ctx.transcript.sys(r.status === 'ended' ? t('slashCmd.session.call.ended') : t('slashCmd.session.call.idle'))
      })
    )
    .catch(ctx.guardedErr)

// The owner of a shared (canonical) session holds its voice mode: turn it on there, like the wake
// word does, before the call takes the mic. A call held elsewhere is refused first so this
// session's voice mode is left alone.
const runOn = async (ctx: SlashRunCtx, sid: string) => {
  try {
    const before = await ctx.gateway.rpc<VoiceCallResponse>('voice.call', { action: 'status', session_id: sid })

    if (ctx.stale()) {
      return
    }

    if (before?.holder && !before.active) {
      return ctx.transcript.sys(t('slashCmd.session.call.busy', before.holder))
    }

    const canonical = !!ctx.gateway.gw?.isCanonical

    if (canonical) {
      await ctx.gateway.gw.request<SlashExecResponse>('slash.exec', { command: 'voice on', session_id: sid })
    }

    const r = await ctx.gateway.rpc<VoiceCallResponse>('voice.call', { action: 'on', session_id: sid })

    if (!r || ctx.stale()) {
      return
    }

    if (r.status === 'busy') {
      return ctx.transcript.sys(t('slashCmd.session.call.busy', r.holder ?? '?'))
    }

    ctx.voice.setVoiceEnabled(true)
    ctx.voice.setVoiceTts(!canonical)
    ctx.transcript.sys(t('slashCmd.session.call.started', hangUpWord(r)))
  } catch (e) {
    ctx.transcript.sys(t('session.input.voiceError', rpcErrorMessage(e)))
  }
}

export const callCommands: SlashCommand[] = [
  {
    help: 'hands-free voice call: keeps listening, sends what you say [on|off|status]',
    name: 'call',
    usage: '/call [on|off|status]',
    run: (arg, ctx) => {
      const sub = arg.trim().toLowerCase()

      if (sub && !isCallSub(sub)) {
        return ctx.transcript.sys(t('slashCmd.session.call.usage'))
      }

      if (!ctx.sid) {
        return
      }

      if (sub === 'off') {
        return void runOff(ctx, ctx.sid)
      }

      if (sub === 'status') {
        return void runStatus(ctx, ctx.sid)
      }

      void runOn(ctx, ctx.sid)
    }
  }
]
