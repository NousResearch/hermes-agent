import { type ReactNode, useEffect, useRef, useState } from 'react'

import type { ProfileScope } from '@/api/client'
import { getHermesConfigDefaults } from '@/api/config'
import { useI18n } from '@/i18n'
import {
  isLiveEngineMode,
  LIVE_ENGINE_MODES,
  LIVE_ENGINE_SIGN_IN,
  type LiveAuthMode,
  type LiveCredentialKind,
  type LiveEngineMode,
  type LiveEngineStatus
} from '@/lib/voice-live'
import { engineShortName } from '@/lib/voice-live-copy'
import type { ConfigFieldSchema, HermesConfigRecord } from '@/types/hermes'

import { getNested } from './helpers'
import {
  callButtonSummary,
  ENGINE_ACCESS,
  EngineAccount,
  liveAuthMode,
  nextLiveCredential,
  useLiveVoiceStatus
} from './live-voice-access'
import { useSettingsRequestScope } from './profile-scope'
import { SettingsCard, SettingsDisclosure } from './settings-card'
import { useVoiceKindsCopy } from './voice-kinds-copy'

type Field = [string, ConfigFieldSchema]

const PICKER_KEY = 'voice.voice_chat_mode'

const isPicker = ([key]: Field) => key === PICKER_KEY

function fieldEngine([key]: Field) {
  return LIVE_ENGINE_MODES.find(mode => key.startsWith(`voice.${mode.replace('-', '_')}.`))
}

/** Group only on pages with the picker. Search still indexes the original schema fields. */
export function splitLiveVoiceFields(fields: Field[], redesign: boolean, section: string) {
  if (!redesign || section !== 'voice' || !fields.some(isPicker)) {
    return { pageFields: fields, engineFields: [] }
  }

  return { pageFields: fields.filter(field => !fieldEngine(field)), engineFields: fields.filter(fieldEngine) }
}

/** The profile's defaults; undefined while loading or when they can't be read. */
function useVoiceDefaults(scope?: ProfileScope) {
  const [defaults, setDefaults] = useState<HermesConfigRecord>()
  useEffect(() => {
    let active = true
    getHermesConfigDefaults(scope).then(
      record => {
        if (active) {
          setDefaults(record)
        }
      },
      () => undefined
    )

    return () => {
      active = false
    }
  }, [scope])

  return defaults
}

/** A row's open state. Each reason opens it when it becomes true; only the reader closes it. */
function useRowOpen(picked: boolean, ready: boolean, changed: boolean) {
  const [open, setOpen] = useState(false)

  useEffect(() => {
    if (picked) {
      setOpen(true)
    }
  }, [picked])
  useEffect(() => {
    if (ready) {
      setOpen(true)
    }
  }, [ready])
  useEffect(() => {
    if (changed) {
      setOpen(true)
    }
  }, [changed])

  return [open, setOpen] as const
}

/** `first` leads the list, except while the reader is inside a row: moving a row drops its focus. */
function useLeadingEngine(first: LiveEngineMode | undefined) {
  const rows = useRef<HTMLDivElement>(null)
  const [leading, setLeading] = useState(first)

  useEffect(() => {
    if (!rows.current?.contains(rows.current.ownerDocument.activeElement)) {
      setLeading(first)
    }
  }, [first])

  const onBlur = (next: EventTarget | null) => {
    if (!rows.current?.contains(next as Node | null)) {
      setLeading(first)
    }
  }

  return { leading, onBlur, rows }
}

interface PortalVoiceCardsProps {
  authFor: (key: string) => unknown
  /** The page's own class for its cards. */
  className?: string
  engineFields: Field[]
  /** The card's fields, the Call Type picker among them. */
  fields: Field[]
  onAuthChange: (key: string, value: LiveAuthMode) => void
  profile?: string
  /** `route`: what the engine's next call runs on; undefined until the backend says what the agent holds. */
  renderEngineField: (field: Field, route?: LiveCredentialKind | null) => ReactNode
  renderField: (field: Field) => ReactNode
  renderPicker: (field: Field, summary?: string) => ReactNode
  /** The saved `voice` section: a save re-reads what the call button starts. */
  saved?: unknown
}

/** Call Type's card, one disclosure per live engine under it, then the card's other rows. The same
 *  tree is drawn before, without and with a live status, so a status read never replaces a control. */
export function PortalVoiceCards({
  authFor,
  className,
  engineFields,
  fields,
  onAuthChange,
  profile,
  renderEngineField,
  renderField,
  renderPicker,
  saved
}: PortalVoiceCardsProps) {
  const { t } = useI18n()
  const kinds = useVoiceKindsCopy()
  const scope = useSettingsRequestScope(profile)
  const status = useLiveVoiceStatus(scope, { keepLast: true, saved })
  const defaults = useVoiceDefaults(scope)
  const selected = authFor(PICKER_KEY) ?? status?.selected
  const picked = isLiveEngineMode(selected) ? selected : undefined
  const next = selected === 'auto' && isLiveEngineMode(status?.mode) ? status.mode : undefined
  const { leading, onBlur, rows } = useLeadingEngine(picked ?? next)

  const engines = LIVE_ENGINE_MODES.filter(
    mode => status?.engines[mode]?.credentials || engineFields.some(field => fieldEngine(field) === mode)
  ).toSorted((a, b) => Number(b === leading) - Number(a === leading))

  const recommend = status && selected === 'auto' && !engines.some(mode => status.engines[mode]?.available)
  const changed = ([key]: Field) =>
    defaults !== undefined && authFor(key) !== undefined && authFor(key) !== getNested(defaults, key)
  const summary = status ? callButtonSummary(status, kinds, mode => engineShortName(t.composer, mode)) : undefined
  const routeOf = (mode: LiveEngineMode) => {
    const held = status?.engines[mode]?.credentials
    const signIn = LIVE_ENGINE_SIGN_IN[mode]

    return held && signIn ? nextLiveCredential(liveAuthMode(authFor(signIn.authKey)), held) : undefined
  }
  const rest = fields.filter(field => !isPicker(field))

  return (
    <div className="voice-call-cards grid grid-cols-[minmax(0,1fr)] gap-3">
      <SettingsCard className={className}>
        {fields.filter(isPicker).map(field => (
          <div className="scroll-mt-6" id={`setting-field-${PICKER_KEY}`} key={PICKER_KEY}>
            {renderPicker(field, summary)}
            <p className="text-muted-foreground pb-3 text-(length:--portal-type-meta-size)">
              {kinds.autoOrder} {kinds.billingOrder}
            </p>
          </div>
        ))}
      </SettingsCard>
      <div
        className="grid grid-cols-[minmax(0,1fr)] gap-3"
        data-testid="live-voice-access"
        onBlur={event => onBlur(event.relatedTarget)}
        ref={rows}
      >
        {engines.map(mode => {
          const own = engineFields.filter(field => fieldEngine(field) === mode)

          return (
            <EngineRow
              authFor={authFor}
              changed={own.some(changed)}
              engine={status?.engines[mode]}
              key={mode}
              mode={mode}
              picked={mode === (picked ?? next)}
              suggested={Boolean(recommend) && mode === 'gpt-live'}
            >
              {status && (
                <EngineAccount
                  authFor={authFor}
                  compact
                  mode={mode}
                  onAuthChange={onAuthChange}
                  scope={scope}
                  status={status}
                />
              )}
              {own.map(field => renderEngineField(field, routeOf(mode)))}
            </EngineRow>
          )
        })}
      </div>
      {rest.length > 0 && <SettingsCard className={className}>{rest.map(renderField)}</SettingsCard>}
    </div>
  )
}

interface EngineRowProps {
  authFor: (key: string) => unknown
  changed: boolean
  children: ReactNode
  engine: LiveEngineStatus | undefined
  mode: LiveEngineMode
  picked: boolean
  suggested: boolean
}

function engineTerms(kinds: ReturnType<typeof useVoiceKindsCopy>, mode: LiveEngineMode, nous: boolean) {
  const { vendor, terms } = ENGINE_ACCESS[mode]
  const signIn = LIVE_ENGINE_SIGN_IN[mode]

  if (terms) {
    return terms(kinds, nous)
  }

  return signIn
    ? kinds.needsSignInOrKey(
        signIn.account === signIn.plan ? signIn.account : `${signIn.account} (${signIn.plan})`,
        vendor
      )
    : kinds.needsKey(vendor)
}

/** One engine: its name, what it needs, its price and its state on the row; everything else inside. */
function EngineRow({ authFor, changed, children, engine, mode, picked, suggested }: EngineRowProps) {
  const { t } = useI18n()
  const kinds = useVoiceKindsCopy()
  const held = engine?.credentials
  const setUp = Boolean(engine?.available || held?.apiKey || held?.subscription || held?.nous)
  const authKey = LIVE_ENGINE_SIGN_IN[mode]?.authKey
  const auth = authKey && authFor(authKey)
  const pinned = Boolean(auth) && auth !== 'auto'
  const [open, setOpen] = useRowOpen(picked, setUp, changed || pinned)
  const state = engine?.available ? kinds.ready : held && !setUp ? t.messaging.setUp : null

  return (
    <div data-engine={mode}>
      <SettingsDisclosure
        count={<span className="shrink-0 text-foreground group-open:hidden">{state}</span>}
        description={engineTerms(kinds, mode, typeof held?.nous === 'boolean')}
        onOpenChange={setOpen}
        open={open}
        title={
          <>
            {engineShortName(t.composer, mode)}
            {suggested && (
              <span className="text-primary ms-2 text-(length:--portal-type-meta-size)">{t.messaging.recommended}</span>
            )}
          </>
        }
      >
        <div className="grid gap-1" id={authKey && `setting-field-${authKey}`}>
          {children}
        </div>
      </SettingsDisclosure>
    </div>
  )
}
