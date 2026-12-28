import { type ReactNode, useEffect, useState } from 'react'

import type { ProfileScope } from '@/api/client'
import { getHermesConfigDefaults } from '@/api/config'
import { useI18n } from '@/i18n'
import { ChevronDown } from '@/lib/icons'
import {
  isLiveEngineMode,
  LIVE_ENGINE_MODES,
  LIVE_ENGINE_SIGN_IN,
  type LiveEngineMode,
  type VoiceLiveStatus
} from '@/lib/voice-live'
import { engineShortName } from '@/lib/voice-live-copy'
import type { ConfigFieldSchema, HermesConfigRecord } from '@/types/hermes'

import { getNested } from './helpers'
import { useVoiceKindsCopy } from './voice-kinds-copy'

/** Keep the vendor name used by Keys and any extra price or plan terms together. */
export const ENGINE_ACCESS: Record<
  LiveEngineMode,
  {
    vendor: string
    terms?: (kinds: ReturnType<typeof useVoiceKindsCopy>, nous: boolean) => string
  }
> = {
  'gpt-live': { vendor: 'OpenAI', terms: (kinds, nous) => kinds.gptTerms(nous) },
  'grok-live': { vendor: 'xAI' },
  'gemini-live': { vendor: 'Gemini' },
  'elevenlabs-live': { vendor: 'ElevenLabs', terms: kinds => kinds.elevenTerms }
}

type Field = [string, ConfigFieldSchema]

export interface PortalVoiceFields {
  fields: Field[]
  renderField: (field: Field) => ReactNode
  renderPicker: (summary?: string) => ReactNode
  savedVoice?: unknown
}

function fieldEngine([key]: Field) {
  return LIVE_ENGINE_MODES.find(mode => key.startsWith(`voice.${mode.replace('-', '_')}.`))
}

/** Group only on pages with the picker. Search still indexes the original schema fields. */
export function splitLiveVoiceFields(fields: Field[], redesign: boolean, section: string) {
  if (!redesign || section !== 'voice' || !fields.some(([key]) => key === 'voice.voice_chat_mode')) {
    return { pageFields: fields, engineFields: [] }
  }

  return { pageFields: fields.filter(field => !fieldEngine(field)), engineFields: fields.filter(fieldEngine) }
}

interface Props extends PortalVoiceFields {
  engines: LiveEngineMode[]
  read: (key: string) => unknown
  renderAccount: (mode: LiveEngineMode) => ReactNode
  scope?: ProfileScope
  status: VoiceLiveStatus
  summary: string
}

function useVoiceDefaults(scope?: ProfileScope) {
  const [defaults, setDefaults] = useState<HermesConfigRecord>()
  useEffect(() => {
    let active = true
    void getHermesConfigDefaults(scope)
      .catch(() => ({}))
      .then(record => {
        if (active) {
          setDefaults(record)
        }
      })
    return () => {
      active = false
    }
  }, [scope])
  return defaults
}

export function PortalVoiceEngines({
  engines,
  fields,
  read,
  renderAccount,
  renderField,
  renderPicker,
  scope,
  status,
  summary
}: Props) {
  const { t } = useI18n()
  const kinds = useVoiceKindsCopy()
  const defaults = useVoiceDefaults(scope)
  const selected = read('voice.voice_chat_mode') ?? status.selected
  const first = isLiveEngineMode(selected) ? selected : selected === 'auto' ? status.mode : 'chained'
  const recommend = selected === 'auto' && !engines.some(mode => status.engines[mode]?.available)
  const changed = ([key]: Field) => defaults && read(key) !== undefined && read(key) !== getNested(defaults, key)
  // Native details keep the editors mounted for search. The shared deep-link hook opens
  // the enclosing summary before focusing the field, without changing the saved call type.
  const ordered = engines.toSorted((a, b) => Number(b === first) - Number(a === first))

  return (
    <>
      {renderPicker(summary)}
      <div className="grid gap-2 pt-2" data-testid="live-voice-access">
        <p className="text-muted-foreground text-(length:--portal-type-meta-size)">
          {kinds.autoOrder} {kinds.billingOrder}
        </p>
        {ordered.map(mode => {
          const engine = status.engines[mode]
          const held = engine?.credentials
          const setup = engine?.available || held?.apiKey || held?.subscription || held?.nous
          const { vendor, terms } = ENGINE_ACCESS[mode]
          const signIn = LIVE_ENGINE_SIGN_IN[mode]
          const authKey = signIn?.authKey
          const account =
            signIn && (signIn.account === signIn.plan ? signIn.account : `${signIn.account} (${signIn.plan})`)
          const needs = account ? kinds.needsSignInOrKey(account, vendor) : kinds.needsKey(vendor)
          const pinned = authKey && read(authKey) && read(authKey) !== 'auto'
          const rows = fields.filter(field => fieldEngine(field) === mode)
          const expanded = Boolean(mode === first || setup || pinned || rows.some(changed))
          const suggested = recommend && mode === 'gpt-live'

          return (
            <details
              className="group/engine min-w-0 rounded-(--portal-radius-card) border px-3 text-(length:--portal-type-body-size)"
              data-engine={mode}
              key={mode}
              open={expanded}
            >
              <summary className="flex cursor-pointer list-none items-center justify-between gap-3 py-2">
                <span className="grid min-w-0 gap-1">
                  <span className="font-medium">
                    {engineShortName(t.composer, mode)}
                    {suggested && (
                      <span className="text-primary ms-2 text-(length:--portal-type-meta-size)">
                        {t.messaging.recommended}
                      </span>
                    )}
                  </span>
                  <span className="text-muted-foreground text-(length:--portal-type-meta-size)">
                    {terms?.(kinds, typeof held?.nous === 'boolean') ?? needs}
                  </span>
                </span>
                <span className="flex shrink-0 items-center gap-2">
                  {!setup && <span className="font-medium group-open/engine:hidden">{t.messaging.setUp}</span>}
                  <ChevronDown className="size-4 group-open/engine:rotate-180" />
                </span>
              </summary>
              <div className="grid gap-1 pb-2" id={authKey && `setting-field-${authKey}`}>
                {renderAccount(mode)}
                {rows.map(renderField)}
              </div>
            </details>
          )
        })}
        {fields.filter(field => !engines.some(mode => fieldEngine(field) === mode)).map(renderField)}
      </div>
    </>
  )
}
