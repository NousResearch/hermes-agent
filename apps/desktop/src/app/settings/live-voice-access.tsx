import { useCallback, useEffect, useRef, useState } from 'react'

import type { ProfileScope } from '@/api/client'
import { StatusLabel } from '@/app/redesign/status-label'
import { Button } from '@/components/ui/button'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { type Translations, useI18n } from '@/i18n'
import {
  type BuiltinLiveMode,
  engineKeyRoute,
  fetchVoiceLiveStatus,
  isPluginLiveMode,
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
import { signInForLiveEngine } from '@/store/voice-live'

import { settingsScopeProfile, useSettingsRequestScope } from './profile-scope'
import { useVoiceKindsCopy } from './voice-kinds-copy'

/** What the profile holds for one engine (never the credentials); `nous` only for an engine with a
 *  Nous route. */
interface HeldCredentials {
  apiKey: boolean
  nous?: boolean
  subscription: boolean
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

/** Whose API key each engine reads, as the Keys page names it. */
const KEY_NAME: Record<BuiltinLiveMode, string> = {
  'elevenlabs-live': 'ElevenLabs',
  'gemini-live': 'Gemini',
  'gpt-live': 'OpenAI',
  'grok-live': 'xAI'
}

interface LiveVoiceAccessProps {
  /** The page's draft value of each engine's `voice.<engine>.auth`. */
  authFor: (key: string) => unknown
  onAuthChange: (key: string, value: LiveAuthMode) => void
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

  if (!status.available && isPluginLiveMode(status.mode)) {
    return status.reason ?? kinds.notReady
  }

  return status.available ? kinds.callLive(engineName(status.mode)) : kinds.callNotReady(engineName(status.mode))
}

/**
 * Under the voice engine picker: what the call button starts now, then for each live engine, which subscription sign-in and API key
 * this agent has, a sign-in / add-key action for the missing one, and which of the two the engine
 * runs on (`voice.<engine>.auth`: subscription first by default, then the key).
 */
export function LiveVoiceAccess({ authFor, onAuthChange, profile }: LiveVoiceAccessProps) {
  const { t } = useI18n()
  const c = t.composer
  const kinds = useVoiceKindsCopy()
  const scope = useSettingsRequestScope(profile)
  const [status, setStatus] = useState<null | VoiceLiveStatus>(null)
  // Only the newest read may land: one begun before a sign-in must not undo its "connected".
  const generation = useRef(0)

  const reload = useCallback(() => {
    const mine = ++generation.current
    void fetchVoiceLiveStatus(scope).then(next => mine === generation.current && setStatus(next))
  }, [scope])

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

  if (!status) {
    return null
  }

  // A backend from before the choice reports no `credentials`: it has nothing to show here.
  const engines = LIVE_ENGINE_MODES.filter(mode => status.engines[mode]?.credentials)

  const plugins = Object.keys(status.engines).filter(isPluginLiveMode)

  if (engines.length === 0 && plugins.length === 0) {
    return null
  }

  // The Keys page edits the profile the app talks to; for another agent's page, it would save the
  // key to the wrong agent, so that row offers no shortcut there.
  const scopedProfile = settingsScopeProfile(scope)
  const keysEditable = !scopedProfile || scopedProfile === activeGatewayProfileKey()

  return (
    <div className="grid gap-2 pt-2" data-testid="live-voice-access">
      <p className="text-sm font-medium" data-testid="voice-call-summary">
        {callButtonSummary(status, kinds, mode => engineShortName(c, mode))}
      </p>
      {plugins.map(mode => (
        <div className="grid gap-1 rounded-md border px-3 py-2 text-sm" data-engine={mode} key={mode}>
          <span className="flex items-center gap-2 font-medium">
            {engineShortName(c, mode)}
            <StatusLabel tone={status.engines[mode]?.available ? 'ok' : 'neutral'}>
              {status.engines[mode]?.available ? kinds.ready : kinds.notReady}
            </StatusLabel>
          </span>
          <span className="text-muted-foreground text-xs">{status.engines[mode]?.reason ?? mode}</span>
        </div>
      ))}
      {plugins.length || engines.some(mode => status.engines[mode]?.available) ? null : (
        <p className="text-muted-foreground text-xs">{kinds.howToLive}</p>
      )}
      {plugins.length === 0 ? <p className="text-muted-foreground text-xs">{c.voiceAccessDescription}</p> : null}
      {engines.map(mode => (
        <EngineAccessRow
          authFor={authFor}
          held={
            status.engines[mode]?.credentials ?? {
              apiKey: false,
              subscription: false
            }
          }
          key={mode}
          keysEditable={keysEditable}
          mode={mode}
          nousRefresh={status.engines[mode]?.nousLogin === 'refresh'}
          onAuthChange={onAuthChange}
          ready={status.engines[mode]?.available === true}
          scope={scope}
        />
      ))}
    </div>
  )
}

interface EngineAccessRowProps {
  authFor: (key: string) => unknown
  /** The Nous login has expired and the next call refreshes it. */
  nousRefresh: boolean
  held: HeldCredentials
  keysEditable: boolean
  mode: BuiltinLiveMode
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

function EngineAccessRow({
  authFor,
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
  const vendor = KEY_NAME[mode]
  const raw = signIn ? authFor(signIn.authKey) : 'api_key'
  const auth: LiveAuthMode = (LIVE_AUTH_MODES as readonly unknown[]).includes(raw) ? (raw as LiveAuthMode) : 'auto'
  // `nous` is offered only where the Nous tool gateway serves the engine AND the backend knows it
  // (it reports `credentials.nous`): an older backend would read a saved `nous` as `auto`.
  const nousRoute = Boolean(signIn?.nous) && typeof held.nous === 'boolean'
  const authModes = LIVE_AUTH_MODES.filter(value => value !== 'nous' || nousRoute)
  const authLabels = authModeLabels(c, vendor, nousRoute)
  const badge = readinessLabel(kinds, ready, nousRoute && nextLiveCredential(auth, held) === 'nous')

  return (
    <div className="grid gap-1 rounded-md border px-3 py-2 text-sm" data-engine={mode}>
      <div className="flex items-center justify-between gap-2">
        <span className="flex min-w-0 items-center gap-2">
          <span className="shrink-0 font-medium whitespace-nowrap">{engineShortName(c, mode)}</span>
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
      {ready ? null : <EngineNeeds account={signIn?.account} nous={nousRoute} vendor={vendor} />}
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
