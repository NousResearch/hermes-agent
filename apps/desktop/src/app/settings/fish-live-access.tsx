import { useEffect, useRef, useState } from 'react'

import { capabilityScoped, type ProfileScope } from '@/api/client'
import { setEnvVar } from '@/api/config'
import { checkFishAccess, type FishAccess } from '@/api/fish-live'
import { StatusLabel } from '@/app/redesign/status-label'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { type Translations, useI18n } from '@/i18n'
import { isSubmitEnter } from '@/lib/ime'
import { queryClient } from '@/lib/query-client'
import { fetchVoiceLiveStatus, type LiveEngineStatus } from '@/lib/voice-live'
import { liveCredentialsChanged } from '@/store/voice-live'

import { CredentialDocsLink } from './credential-key-ui'
import { useDeepLinkHighlight } from './use-deep-link-highlight'
import { useVoiceKindsCopy } from './voice-kinds-copy'

const ACCESS_ID = 'setting-field-voice.fish_live.access'
const FISH_KEYS = 'https://fish.audio/app/api-keys/'

interface FishAccessProps {
  held: NonNullable<LiveEngineStatus['credentials']>
  onSaved: () => void
  scope?: ProfileScope
}

type Outcome = FishAccess | { status: 'writeFailed' }

function problemText(c: Translations['composer'], result: null | Outcome): string {
  switch (result?.status) {
    case 'classic':
      return c.voiceFishClassic
    case 'permissions':
      return c.voiceFishMissing(
        result.missing.length > 1 ? 'both' : result.missing[0] === 'tokens:mint' ? 'tokens' : 'calls'
      )
    case 'invalid':
      return c.voiceFishInvalid
    case 'unavailable':
      return c.voiceFishUnavailable
    case 'writeFailed':
      return c.voiceFishWriteFailed
    default:
      return ''
  }
}

function useFishAccess({ held, onSaved, scope }: FishAccessProps) {
  const [draft, setDraft] = useState<null | string>(null)
  const [result, setResult] = useState<null | Outcome>(null)
  const [busy, setBusy] = useState(false)
  const pending = useRef<AbortController | null>(null)

  useEffect(() => {
    const invalidate = () => setResult(null)
    window.addEventListener('focus', invalidate)

    return () => {
      // A late permission check must never save after switching profiles.
      pending.current?.abort()
      window.removeEventListener('focus', invalidate)
    }
  }, [])

  function edit(value: null | string) {
    setResult(null)
    setDraft(value)
  }

  async function check() {
    const owner = capabilityScoped(scope)
    const key = draft?.trim()
    if (pending.current || key === '') {
      return
    }

    pending.current = new AbortController()
    const { signal } = pending.current
    setBusy(true)
    setResult(null)
    try {
      const access = await checkFishAccess(owner, key)
      if (signal.aborted) {
        return
      }
      if (access.status === 'missing') {
        onSaved()
        return
      }
      if (access.status !== 'ready' || key === undefined) {
        setResult(access)
        return
      }

      // Another window may have added or removed the key during the access check.
      const fresh = (await fetchVoiceLiveStatus(owner))?.engines['fish-live']?.credentials
      if (signal.aborted) {
        return
      }
      if (fresh?.apiKey !== held.apiKey || !(await setEnvVar('FISH_REALTIME_API_KEY', key, owner))?.ok) {
        setResult({ status: 'writeFailed' })
        onSaved()
        return
      }

      liveCredentialsChanged()
      void queryClient.invalidateQueries({ queryKey: ['desktop-settings-search-env-vars'] })
      if (!signal.aborted) {
        setDraft(null)
        setResult(access)
        onSaved()
      }
    } catch {
      // A transport error can include the pasted key. Never display it.
      setResult({ status: 'writeFailed' })
    } finally {
      pending.current = null
      setBusy(false)
    }
  }

  return { busy, check, draft, edit, result }
}

function FishKeyForm({ busy, check, draft, edit }: ReturnType<typeof useFishAccess>) {
  const { t } = useI18n()

  return (
    <div className="grid gap-2">
      <label className="grid gap-1">
        <span>{t.composer.voiceAccessFishKey}</span>
        <Input
          autoComplete="off"
          autoFocus
          disabled={busy}
          onChange={event => edit(event.target.value)}
          onKeyDown={event => {
            if (isSubmitEnter(event)) {
              event.preventDefault()
              void check()
            } else if (event.key === 'Escape') {
              event.preventDefault()
              event.stopPropagation()
              edit(null)
            }
          }}
          placeholder={t.settings.credentials.pasteKey}
          spellCheck={false}
          type="password"
          value={draft ?? ''}
        />
      </label>
      <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
        {t.composer.voiceFishHelp}
        <CredentialDocsLink href={FISH_KEYS} />
      </div>
      <div className="flex flex-wrap gap-2">
        <Button disabled={busy || !draft?.trim()} onClick={() => void check()} size="sm" type="button">
          {t.composer.voiceFishCheckSave}
        </Button>
        <Button disabled={busy} onClick={() => edit(null)} size="sm" type="button" variant="ghost">
          {t.common.cancel}
        </Button>
      </div>
    </div>
  )
}

export function FishLiveAccess(props: FishAccessProps) {
  const { t } = useI18n()
  const c = t.composer
  const kinds = useVoiceKindsCopy()
  const { held } = props
  const state = useFishAccess(props)
  const { busy, check, draft, edit, result } = state
  const problem = problemText(c, result)
  const needsKey = !held.apiKey && result?.status !== 'ready'
  const fixKey = result?.status === 'classic' || result?.status === 'permissions' || result?.status === 'invalid'

  // Start the highlight when the status response has actually mounted this row.
  useDeepLinkHighlight({ elementId: () => ACCESS_ID, param: 'voiceAccess', ready: engine => engine === 'fish-live' })

  return (
    <div className="grid gap-2 rounded-md border px-3 py-2 text-sm" data-engine="fish-live" id={ACCESS_ID}>
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-medium">{c.voiceEngineFishLiveShort}</span>
        <span aria-live="polite">
          {busy ? (
            <StatusLabel>{c.voiceFishChecking}</StatusLabel>
          ) : result?.status === 'ready' ? (
            <StatusLabel tone="ok">{c.voiceFishReady}</StatusLabel>
          ) : needsKey ? (
            <StatusLabel>{kinds.notReady}</StatusLabel>
          ) : !result && draft === null ? (
            <StatusLabel>{c.voiceAccessFishSaved}</StatusLabel>
          ) : null}
        </span>
        {draft === null && (
          <div className="ms-auto flex flex-wrap items-center gap-2">
            {held.apiKey && (
              <Button disabled={busy} onClick={() => edit('')} size="sm" type="button" variant="ghost">
                {c.voiceFishChange}
              </Button>
            )}
            <Button
              disabled={busy}
              onClick={() => (held.apiKey ? void check() : edit(''))}
              size="sm"
              type="button"
              variant="outline"
            >
              {held.apiKey ? c.voiceFishCheck : c.voiceEngineFishLiveNeedsKey}
            </Button>
          </div>
        )}
      </div>
      <p className="text-xs text-muted-foreground">
        {c.voiceAccessFishCall} {c.voiceFishPricing}
      </p>
      {draft !== null && <FishKeyForm {...state} />}
      {problem && (
        <div className="flex flex-wrap items-center gap-2 text-xs" role="alert">
          <span className="text-destructive">{problem}</span>
          {draft === null && fixKey && <CredentialDocsLink href={FISH_KEYS} />}
        </div>
      )}
      {needsKey && <span className="text-xs">{c.voiceAccessNextNone}</span>}
    </div>
  )
}
