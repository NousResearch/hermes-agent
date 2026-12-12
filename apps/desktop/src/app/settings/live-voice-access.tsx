import { useCallback, useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { useI18n } from '@/i18n'
import {
  fetchVoiceLiveStatus,
  LIVE_AUTH_MODES,
  LIVE_ENGINE_MODES,
  LIVE_ENGINE_SIGN_IN,
  type LiveAuthMode,
  type LiveEngineMode,
  type VoiceLiveStatus
} from '@/lib/voice-live'
import { $desktopOnboarding } from '@/store/onboarding'
import { requestRoute } from '@/store/recovery-requests'

import { engineKeyRoute, engineShortName, signInForLiveEngine } from '../chat/composer/voice-engine-rows'

import { useSettingsRequestScope } from './profile-scope'

/** Which credential the next call on an engine uses, from what the profile holds and the
 *  preference being edited (the saved status lags the draft by the autosave). */
export function nextLiveCredential(
  auth: LiveAuthMode,
  held: { apiKey: boolean; subscription: boolean }
): 'api_key' | 'subscription' | null {
  const order: Record<LiveAuthMode, readonly ('api_key' | 'subscription')[]> = {
    api_key: ['api_key'],
    auto: ['subscription', 'api_key'],
    subscription: ['subscription']
  }

  return order[auth].find(kind => (kind === 'subscription' ? held.subscription : held.apiKey)) ?? null
}

/** Whose API key each engine reads, as the Keys page names it. */
const KEY_NAME: Record<LiveEngineMode, string> = { 'gemini-live': 'Gemini', 'gpt-live': 'OpenAI', 'grok-live': 'xAI' }

interface LiveVoiceAccessProps {
  /** The page's draft value of each engine's `voice.<engine>.auth`. */
  authFor: (key: string) => unknown
  onAuthChange: (key: string, value: LiveAuthMode) => void
  profile?: string
}

/**
 * Under the voice engine picker: for each live engine, which subscription sign-in and API key
 * this agent has, a sign-in / add-key action for the missing one, and which of the two the engine
 * runs on (`voice.<engine>.auth`: subscription first by default, then the key).
 */
export function LiveVoiceAccess({ authFor, onAuthChange, profile }: LiveVoiceAccessProps) {
  const { t } = useI18n()
  const c = t.composer
  const scope = useSettingsRequestScope(profile)
  const [status, setStatus] = useState<null | VoiceLiveStatus>(null)

  const reload = useCallback(() => {
    void fetchVoiceLiveStatus(scope).then(setStatus)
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

  const engines = LIVE_ENGINE_MODES.filter(mode => status.engines[mode])

  return (
    <div className="grid gap-2 pt-2" data-testid="live-voice-access">
      <p className="text-muted-foreground text-xs">{c.voiceAccessDescription}</p>
      {engines.map(mode => (
        <EngineAccessRow
          authFor={authFor}
          held={status.engines[mode]?.credentials ?? { apiKey: false, subscription: false }}
          key={mode}
          mode={mode}
          onAuthChange={onAuthChange}
        />
      ))}
    </div>
  )
}

interface EngineAccessRowProps {
  authFor: (key: string) => unknown
  held: { apiKey: boolean; subscription: boolean }
  mode: LiveEngineMode
  onAuthChange: (key: string, value: LiveAuthMode) => void
}

function EngineAccessRow({ authFor, held, mode, onAuthChange }: EngineAccessRowProps) {
  const { t } = useI18n()
  const c = t.composer
  const signIn = LIVE_ENGINE_SIGN_IN[mode]
  const vendor = KEY_NAME[mode]
  const raw = signIn ? authFor(signIn.authKey) : 'api_key'
  const auth: LiveAuthMode = (LIVE_AUTH_MODES as readonly unknown[]).includes(raw) ? (raw as LiveAuthMode) : 'auto'
  const next = nextLiveCredential(auth, held)
  const authLabels: Record<LiveAuthMode, string> = {
    api_key: c.voiceAccessApiKeyOnly(vendor),
    auto: c.voiceAccessAuto,
    subscription: c.voiceAccessSubscriptionOnly
  }

  return (
    <div className="grid gap-1 rounded-md border px-3 py-2 text-sm" data-engine={mode}>
      <div className="flex items-center justify-between gap-2">
        <span className="font-medium">{engineShortName(c, mode)}</span>
        {signIn ? (
          <Select onValueChange={value => onAuthChange(signIn.authKey, value as LiveAuthMode)} value={auth}>
            <SelectTrigger aria-label={c.voiceAccessUse(engineShortName(c, mode))} className="min-w-52">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {LIVE_AUTH_MODES.map(value => (
                <SelectItem key={value} value={value}>
                  {authLabels[value]}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        ) : null}
      </div>
      <div className="flex items-center justify-between gap-2">
        <span className="text-muted-foreground">
          {signIn
            ? held.subscription
              ? c.voiceAccessSignedIn(signIn.account)
              : c.voiceAccessNotSignedIn(signIn.account)
            : c.voiceAccessNoSubscription}
        </span>
        {signIn && !held.subscription ? (
          <Button onClick={() => signInForLiveEngine(signIn.provider)} size="sm" variant="outline">
            {c.voiceEngineSignIn(signIn.account)}
          </Button>
        ) : null}
      </div>
      <div className="flex items-center justify-between gap-2">
        <span className="text-muted-foreground">
          {held.apiKey ? c.voiceAccessKeyAdded(vendor) : c.voiceAccessKeyMissing(vendor)}
        </span>
        {held.apiKey ? null : (
          <Button onClick={() => requestRoute(engineKeyRoute(mode))} size="sm" variant="outline">
            {c.voiceAccessAddKey}
          </Button>
        )}
      </div>
      <span className="text-xs">
        {next === 'subscription'
          ? c.voiceAccessNextSubscription(signIn?.plan ?? vendor, held.apiKey && auth === 'auto')
          : next === 'api_key'
            ? c.voiceAccessNextApiKey(vendor)
            : held.apiKey || held.subscription
              ? c.voiceAccessNextPinned
              : c.voiceAccessNextNone}
      </span>
    </div>
  )
}
