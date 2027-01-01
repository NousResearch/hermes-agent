import { useCallback, useEffect, useRef, useState } from 'react'

import type { ProfileScope } from '@/api/client'
import { StatusLabel } from '@/app/redesign/status-label'
import { Button } from '@/components/ui/button'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { type Translations, useI18n } from '@/i18n'
import { normalize } from '@/lib/text'
import {
  engineKeyRoute,
  fetchVoiceLiveStatus,
  LIVE_AUTH_MODES,
  LIVE_ENGINE_MODES,
  LIVE_ENGINE_SIGN_IN,
  type LiveAuthMode,
  type LiveCredentialKind,
  type LiveEngineMode,
  type VoiceLiveStatus
} from '@/lib/voice-live'
import { engineShortName } from '@/lib/voice-live-copy'
import { activeGatewayProfileKey } from '@/store/gateway'
import { $desktopOnboarding } from '@/store/onboarding'
import { requestRoute } from '@/store/recovery-requests'
import { autoFallbackMode, signInForLiveEngine } from '@/store/voice-live'

import { type SettingsOwner, settingsScopeProfile, useSettingsRequestScope } from './profile-scope'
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

/** What the profile holds for one engine (never the credentials); `nous` only for an engine with a
 *  Nous route. */
interface HeldCredentials {
  apiKey: boolean
  nous?: boolean
  subscription: boolean
}

/** A stored `voice.<engine>.auth`, read as `speech/voice/live_auth.py` `auth_preference` reads it: case,
 *  spaces around it and `-` for `_` do not matter, and anything unknown is Auto. */
export const liveAuthMode = (raw: unknown): LiveAuthMode => {
  const mode = normalize(raw).replaceAll('-', '_')

  return LIVE_AUTH_MODES.find(known => known === mode) ?? 'auto'
}

/** Which credential the next call on an engine uses, from what the profile holds and the
 *  preference being edited (the saved status lags the draft by the autosave). Mirrors
 *  `speech/voice/live_auth.py` `_ORDER`: the user's own credentials first (the subscription
 *  sign-in, then the API key), a paid Nous account last. */
export function nextLiveCredential(auth: LiveAuthMode, held: HeldCredentials): LiveCredentialKind | null {
  return liveCredentialChain(auth, held)[0] ?? null
}

/** Every held credential `auth` would try, in the backend's order (speech/voice/live_auth.py `_ORDER`). */
function liveCredentialChain(auth: LiveAuthMode, held: HeldCredentials): LiveCredentialKind[] {
  const order: Record<LiveAuthMode, readonly LiveCredentialKind[]> = {
    api_key: ['api_key'],
    auto: ['subscription', 'api_key', 'nous'],
    nous: ['nous'],
    subscription: ['subscription']
  }

  const holds: Record<LiveCredentialKind, boolean> = {
    api_key: held.apiKey,
    nous: held.nous === true,
    subscription: held.subscription
  }

  return order[auth].filter(kind => holds[kind])
}

interface LiveVoiceAccessProps {
  /** The page's draft value of each engine's `voice.<engine>.auth`. */
  authFor: (key: string) => unknown
  onAuthChange: (key: string, value: LiveAuthMode) => void
  /** Keep the classic page's Advanced fields in sync with this agent's engine. */
  onAutoModeChange?: (mode: VoiceLiveStatus['mode']) => void
  profile?: string
}

/** What the call button starts right now, from the backend's resolved mode (Auto already picked). */
export function callButtonSummary(
  status: VoiceLiveStatus,
  kinds: ReturnType<typeof useVoiceKindsCopy>,
  engineName: (mode: LiveEngineMode) => string
): string {
  if (status.mode === 'chained') {
    return kinds.callChat
  }

  return status.available ? kinds.callLive(engineName(status.mode)) : kinds.callNotReady(engineName(status.mode))
}

/** The profile's live voice status: undefined until the first read lands, null when it failed or the
 *  backend predates it. `keepLast` holds the last good answer through a failed refresh, and a new
 *  `saved` value re-reads it. */
export function useLiveVoiceStatus(
  scope: ProfileScope | undefined,
  { keepLast = false, saved }: { keepLast?: boolean; saved?: unknown } = {}
) {
  const [status, setStatus] = useState<null | VoiceLiveStatus>()
  // Only the newest read may land: one begun before a sign-in must not undo its "connected".
  const generation = useRef(0)

  const reload = useCallback(() => {
    const mine = ++generation.current
    void fetchVoiceLiveStatus(scope, { fresh: saved !== undefined }).then(next => {
      if (mine === generation.current) {
        setStatus(last => next ?? (keepLast && last ? last : null))
      }
    })
  }, [keepLast, saved, scope])

  useEffect(() => {
    reload()
    // A sign-in finishes in the onboarding flow (or another window): re-read when it closes.
    const stop = $desktopOnboarding.listen(state => !state.requested && reload())
    window.addEventListener('focus', reload)

    return () => {
      stop()
      window.removeEventListener('focus', reload)
    }
  }, [reload])

  return status
}

/**
 * Under the voice engine picker: what the call button starts now, then for each live engine, which subscription sign-in and API key
 * this agent has, a sign-in / add-key action for the missing one, and which of the two the engine
 * runs on (`voice.<engine>.auth`: subscription first by default, then the key).
 */
export function LiveVoiceAccess({ authFor, onAuthChange, onAutoModeChange, profile }: LiveVoiceAccessProps) {
  const { t } = useI18n()
  const c = t.composer
  const kinds = useVoiceKindsCopy()
  const scope = useSettingsRequestScope(profile)
  const status = useLiveVoiceStatus(scope)

  useEffect(() => {
    // The draft can switch back to Auto before the saved mode catches up.
    onAutoModeChange?.(status?.selected === 'auto' ? status.mode : autoFallbackMode(status ?? null, []))
  }, [onAutoModeChange, status])

  if (!status) {
    return null
  }

  // A backend from before the choice reports no `credentials`: it has nothing to show here.
  const engines = LIVE_ENGINE_MODES.filter(mode => status.engines[mode]?.credentials)

  if (engines.length === 0) {
    return null
  }

  return (
    <div className="grid gap-2 pt-2" data-testid="live-voice-access">
      <p className="text-sm font-medium" data-testid="voice-call-summary">
        {callButtonSummary(status, kinds, mode => engineShortName(c, mode))}
      </p>
      {engines.some(mode => status.engines[mode]?.available) ? null : (
        <p className="text-muted-foreground text-xs">{kinds.howToLive}</p>
      )}
      <p className="text-muted-foreground text-xs">{c.voiceAccessDescription}</p>
      {engines.map(mode => (
        <EngineAccount
          authFor={authFor}
          key={mode}
          mode={mode}
          onAuthChange={onAuthChange}
          scope={scope}
          status={status}
        />
      ))}
    </div>
  )
}

interface EngineAccountProps extends Pick<LiveVoiceAccessProps, 'authFor' | 'onAuthChange'> {
  /** Drawn inside the engine's own disclosure, which already has the frame and the name. */
  compact?: boolean
  mode: LiveEngineMode
  scope?: SettingsOwner | string
  status: VoiceLiveStatus
}

/** One engine's accounts, from the status the backend reported for it. */
export function EngineAccount({ compact = false, mode, scope, status, ...rest }: EngineAccountProps) {
  const engine = status.engines[mode]
  // The Keys page edits the profile the app talks to; for another agent's page, it would save the
  // key to the wrong agent, so that row offers no shortcut there.
  const scopedProfile = settingsScopeProfile(scope)

  return engine?.credentials ? (
    <EngineAccessRow
      {...rest}
      compact={compact}
      held={engine.credentials}
      keysEditable={!scopedProfile || scopedProfile === activeGatewayProfileKey()}
      mode={mode}
      nousRefresh={engine.nousLogin === 'refresh'}
      ready={engine.available === true}
      scope={scope}
    />
  ) : null
}

interface EngineAccessRowProps {
  compact: boolean
  authFor: (key: string) => unknown
  /** The Nous login has expired and the next call refreshes it. */
  nousRefresh: boolean
  held: HeldCredentials
  keysEditable: boolean
  mode: LiveEngineMode
  onAuthChange: (key: string, value: LiveAuthMode) => void
  ready: boolean
  scope?: ProfileScope
}

/** What a live engine that is not ready still needs: a Nous sign-in (an engine with a Nous route),
 *  its subscription sign-in or its API key. */
function EngineNeeds({ account, nous, vendor }: { account?: string; nous: boolean; vendor: string }) {
  const kinds = useVoiceKindsCopy()

  const text = nous
    ? kinds.needsNousOrSignInOrKey(account ?? vendor, vendor)
    : account
      ? kinds.needsSignInOrKey(account, vendor)
      : kinds.needsKey(vendor)

  return (
    <span className="text-muted-foreground text-xs" data-testid="voice-engine-needs">
      {text}
    </span>
  )
}

/** The row's "Next call: …" line: the credential the next call uses (under Auto, every held one
 *  in the order the backend tries them), else why none can. */
function nextCallLine(
  c: Translations['composer'],
  auth: LiveAuthMode,
  held: HeldCredentials,
  plan: string,
  vendor: string
): string {
  const chain = liveCredentialChain(auth, held)

  const lines: Record<LiveCredentialKind, () => string> = {
    api_key: () => c.voiceAccessNextApiKey(vendor),
    nous: () => c.voiceAccessNextNous,
    subscription: () => c.voiceAccessNextSubscription(plan)
  }

  const steps: Record<LiveCredentialKind, string> = {
    api_key: c.voiceAccessStepApiKey(vendor),
    nous: c.voiceAccessStepNous,
    subscription: c.voiceAccessStepPlan(plan)
  }

  if (chain.length > 1) {
    return c.voiceAccessNextChain(
      chain.map(kind => steps[kind]).reduce((before, after) => c.voiceAccessThen(before, after))
    )
  }

  if (chain[0]) {
    return lines[chain[0]]()
  }

  return held.apiKey || held.subscription || held.nous ? c.voiceAccessNextPinned : c.voiceAccessNextNone
}

/** The row's runs-on menu labels; Auto names Nous last on an engine the Nous gateway serves. */
function authModeLabels(c: Translations['composer'], vendor: string, nousRoute: boolean): Record<LiveAuthMode, string> {
  return {
    api_key: c.voiceAccessApiKeyOnly(vendor),
    auto: nousRoute ? c.voiceAccessAutoNous : c.voiceAccessAuto,
    nous: c.voiceAccessNousOnly,
    subscription: c.voiceAccessSubscriptionOnly
  }
}

/** The ready badge: ready on the Nous account (what a Nous sign-in alone makes ready) says so. */
function readinessLabel(kinds: ReturnType<typeof useVoiceKindsCopy>, ready: boolean, onNous: boolean): string {
  if (!ready) {
    return kinds.notReady
  }

  return onNous ? kinds.readyNous : kinds.ready
}

/** Inside an engine's own card the card already draws the frame and the name. */
function rowFrame(compact: boolean, mode: LiveEngineMode, name: string) {
  return compact
    ? { frame: { className: 'grid gap-1 text-sm' }, title: null }
    : {
        frame: { className: 'grid gap-1 rounded-md border px-3 py-2 text-sm', 'data-engine': mode },
        title: <span className="shrink-0 font-medium whitespace-nowrap">{name}</span>
      }
}

function EngineAccessRow({
  authFor,
  compact,
  held,
  keysEditable,
  mode,
  nousRefresh,
  onAuthChange,
  ready,
  scope
}: EngineAccessRowProps) {
  const { t } = useI18n()
  const c = t.composer
  const kinds = useVoiceKindsCopy()
  const signIn = LIVE_ENGINE_SIGN_IN[mode]
  const vendor = ENGINE_ACCESS[mode].vendor
  const raw = signIn ? authFor(signIn.authKey) : 'api_key'
  const auth = liveAuthMode(raw)
  // `nous` is offered only where the Nous tool gateway serves the engine AND the backend knows it
  // (it reports `credentials.nous`): an older backend would read a saved `nous` as `auto`.
  const nousRoute = Boolean(signIn?.nous) && typeof held.nous === 'boolean'
  const authModes = LIVE_AUTH_MODES.filter(value => value !== 'nous' || nousRoute)
  const authLabels = authModeLabels(c, vendor, nousRoute)
  const badge = readinessLabel(kinds, ready, nousRoute && nextLiveCredential(auth, held) === 'nous')
  const { frame, title } = rowFrame(compact, mode, engineShortName(c, mode))

  return (
    <div {...frame}>
      <div className="flex items-center justify-between gap-2">
        <span className="flex min-w-0 items-center gap-2">
          {title}
          <StatusLabel tone={ready ? 'ok' : 'neutral'}>{badge}</StatusLabel>
        </span>
        {signIn ? (
          <Select onValueChange={value => onAuthChange(signIn.authKey, value as LiveAuthMode)} value={auth}>
            <SelectTrigger
              aria-label={c.voiceAccessUse(engineShortName(c, mode))}
              className="w-auto min-w-0 max-w-[65%]"
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {authModes.map(value => (
                <SelectItem key={value} value={value}>
                  {authLabels[value]}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        ) : null}
      </div>
      {ready || compact ? null : <EngineNeeds account={signIn?.account} nous={nousRoute} vendor={vendor} />}
      <div className="flex items-center justify-between gap-2">
        <span className="text-muted-foreground">
          {signIn
            ? held.subscription
              ? c.voiceAccessSignedIn(signIn.account)
              : c.voiceAccessNotSignedIn(signIn.account)
            : c.voiceAccessNoSubscription(engineShortName(c, mode), vendor)}
        </span>
        {signIn && !held.subscription ? (
          <Button onClick={() => signInForLiveEngine(signIn.provider, scope)} size="sm" variant="outline">
            {c.voiceEngineSignIn(signIn.account)}
          </Button>
        ) : null}
      </div>
      <div className="flex items-center justify-between gap-2">
        <span className="text-muted-foreground">
          {held.apiKey ? c.voiceAccessKeyAdded(vendor) : c.voiceAccessKeyMissing(vendor)}
        </span>
        {held.apiKey || !keysEditable ? null : (
          <Button onClick={() => requestRoute(engineKeyRoute(mode))} size="sm" variant="outline">
            {c.voiceAccessAddKey}
          </Button>
        )}
      </div>
      {nousRoute ? (
        <span className="text-muted-foreground" data-testid="voice-engine-nous">
          {nousRefresh ? c.voiceAccessNousRefresh : c.voiceAccessNous(held.nous === true)}
        </span>
      ) : null}
      <span className="text-xs">{nextCallLine(c, auth, held, signIn?.plan ?? vendor, vendor)}</span>
    </div>
  )
}
