import type { ConfigFullResponse, ConfigGetValueResponse, SlashExecResponse } from '@hermes/shared/gateway-types'

import { t } from '../../i18n/runtime.js'
import { formatVoiceRecordKey, parseVoiceRecordKey } from '../../lib/platform.js'
import { $voiceOutput, isAutoTts } from '../voiceReadAloud.js'

import type { SlashRunCtx } from './types.js'

export type VoiceAction = 'off' | 'on' | 'status' | 'tts'

export interface VoiceReply {
  details?: null | string
  enabled: boolean
  recordKeyLabel: string
  stop_hint?: null | string
  tts: boolean
}

const onOff = (on: boolean) => (on ? t('slashCmd.session.voice.on') : t('slashCmd.session.voice.off'))

const renderStatus = (sys: (text: string) => void, r: VoiceReply) => {
  sys(t('slashCmd.session.voice.statusTitle'))
  sys(t('slashCmd.session.voice.statusMode', onOff(r.enabled)))
  sys(t('slashCmd.session.voice.statusTts', onOff(r.tts)))
  sys(t('slashCmd.session.voice.statusRecordKey', r.recordKeyLabel))

  // CLI's "Requirements:" block — surfaces STT/audio setup issues so the user sees
  // "STT provider: MISSING ..." instead of silently failing on every record-key press.
  if (r.details) {
    sys('')
    sys(t('slashCmd.session.voice.requirements'))

    for (const line of r.details.split('\n')) {
      if (line.trim()) {
        sys(`    ${line}`)
      }
    }
  }
}

const renderMode = (sys: (text: string) => void, r: VoiceReply) => {
  if (!r.enabled) {
    return sys(t('slashCmd.session.voice.disabled'))
  }

  // Mirror cli.py:_enable_voice_mode's 3-line output.
  sys(r.tts ? t('slashCmd.session.voice.enabledWithTts') : t('slashCmd.session.voice.enabled'))
  sys(t('slashCmd.session.voice.recordHint', r.recordKeyLabel))

  // Spoken-stop hint from voice.stop_phrases; absent when the feature is disabled.
  if (r.stop_hint) {
    sys(`  ${r.stop_hint}`)
  }

  sys(t('slashCmd.session.voice.ttsHint'))
  sys(t('slashCmd.session.voice.offHint'))
}

/** CLI's _show_voice_status / _enable_voice_mode / _toggle_voice_tts output shape, so the TUI and
 *  the CLI speak one vocabulary on both transports. */
export const renderVoiceReply = (sys: (text: string) => void, action: VoiceAction, r: VoiceReply) => {
  if (action === 'status') {
    return renderStatus(sys, r)
  }

  if (action === 'tts') {
    return sys(r.tts ? t('slashCmd.session.voice.ttsEnabled') : t('slashCmd.session.voice.ttsDisabled'))
  }

  renderMode(sys, r)
}

/** Shared gateway: the owner holds the session's voice MODE (its /voice handler, per session, T9);
 *  speech output is this client's (the owner never speaks a local reply), so `/voice tts` flips it
 *  here and `/voice on` turns it on with `voice.auto_tts`, as the CLI does. The owner's own reply
 *  text is messaging copy ("I'll reply with voice when you send voice messages"), so the TUI
 *  renders its own lines instead. */
export const runCanonicalVoice = (action: VoiceAction, ctx: SlashRunCtx, sid: string) => {
  const gw = ctx.gateway.gw!
  const current = $voiceOutput.get()

  if (action === 'tts' && !current.enabled) {
    return ctx.transcript.sys(t('session.input.voiceModeOff'))
  }

  const changeMode =
    action === 'on' || action === 'off'
      ? gw.request<SlashExecResponse>('slash.exec', { command: `voice ${action}`, session_id: sid })
      : Promise.resolve(null)

  void changeMode
    .then(() =>
      Promise.all([
        ctx.gateway.rpc<ConfigGetValueResponse>('config.get', { key: 'voice', session_id: sid }),
        ctx.gateway.rpc<ConfigFullResponse>('config.get', { key: 'full', session_id: sid })
      ])
    )
    .then(([mode, full]) => {
      if (!mode || ctx.stale()) {
        return
      }

      const enabled = mode.value === 'voice_only' || mode.value === 'all'
      const voiceCfg = full?.config?.voice
      const speak = { off: false, on: isAutoTts(voiceCfg?.auto_tts), status: current.tts, tts: !current.tts }[action]
      const parsed = typeof voiceCfg?.record_key === 'string' ? parseVoiceRecordKey(voiceCfg.record_key) : undefined

      if (current.tts && !(enabled && speak)) {
        // Read-aloud just turned off: the reply this host is reading stops with it.
        void ctx.gateway.rpc('voice.tts', { stop: true }).catch(ctx.guardedErr)
      }

      if (parsed) {
        ctx.voice.setVoiceRecordKey(parsed)
      }

      ctx.voice.setVoiceEnabled(enabled)
      ctx.voice.setVoiceTts(enabled && speak)

      renderVoiceReply(ctx.transcript.sys, action, {
        enabled,
        recordKeyLabel: formatVoiceRecordKey(parsed ?? parseVoiceRecordKey('ctrl+b')),
        tts: enabled && speak
      })
    })
    .catch(ctx.guardedErr)
}
