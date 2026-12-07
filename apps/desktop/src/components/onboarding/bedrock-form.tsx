import { useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { type BedrockSignInMethod, type BedrockStatus, getBedrockStatus } from '@/hermes'
import { useI18n } from '@/i18n'
import { ChevronLeft, KeyRound, Loader2 } from '@/lib/icons'
import { isSubmitEnter } from '@/lib/ime'
import {
  closeBedrockForm,
  disconnectOnboardingBedrock,
  type OnboardingContext,
  saveOnboardingBedrock
} from '@/store/onboarding'

const DOCS_URL = 'https://hermes-agent.nousresearch.com/docs/guides/aws-bedrock'
const BLANK_SECRETS = { access_key_id: '', api_key: '', secret_access_key: '', session_token: '' }

type SecretField = keyof typeof BLANK_SECRETS

const SECRET_FIELDS: Record<BedrockSignInMethod, SecretField[]> = {
  access_keys: ['access_key_id', 'secret_access_key', 'session_token'],
  api_key: ['api_key'],
  profile: []
}

/** The AWS Bedrock sign-in step of the provider picker. */
export function BedrockForm({ canGoBack, ctx }: { canGoBack: boolean; ctx: OnboardingContext }) {
  const { t } = useI18n()
  const copy = t.onboarding.bedrock
  const [status, setStatus] = useState<BedrockStatus | null>(null)
  const [loadFailed, setLoadFailed] = useState(false)
  const [method, setMethod] = useState<BedrockSignInMethod>('profile')
  const [awsProfile, setAwsProfile] = useState('')
  const [region, setRegion] = useState('')
  const [secrets, setSecrets] = useState(BLANK_SECRETS)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    let cancelled = false

    getBedrockStatus(ctx.scope)
      .then(next => {
        if (!cancelled) {
          setStatus(next)
          setMethod(next.method ?? (next.profiles.length > 0 ? 'profile' : 'access_keys'))
          setAwsProfile(next.profiles.includes(next.profile) ? next.profile : (next.profiles[0] ?? ''))
          setRegion(next.region)
        }
      })
      .catch(() => !cancelled && setLoadFailed(true))

    return () => {
      cancelled = true
    }
  }, [ctx.scope])

  const complete =
    Boolean(region.trim()) &&
    (method === 'profile'
      ? Boolean(awsProfile)
      : SECRET_FIELDS[method].every(field => field === 'session_token' || secrets[field].trim()))

  const run = async (action: () => Promise<{ message?: string; ok: boolean }>) => {
    setBusy(true)
    setError('')
    const result = await action()

    if (!result.ok) {
      setError(result.message ?? t.onboarding.couldNotSave)
    }

    setBusy(false)

    return result.ok
  }

  const connect = async () => {
    if (!complete || busy) {
      return
    }

    const entered = Object.fromEntries(SECRET_FIELDS[method].map(field => [field, secrets[field]]))

    await run(() =>
      saveOnboardingBedrock(
        { method, region: region.trim(), ...(method === 'profile' ? { aws_profile: awsProfile } : entered) },
        ctx
      )
    )
  }

  const disconnect = async () => {
    if (await run(() => disconnectOnboardingBedrock(ctx))) {
      setStatus(current => current && { ...current, method: null })
    }
  }

  return (
    <div className="grid gap-4">
      {canGoBack ? (
        <Button className="-mt-1 self-start font-medium" onClick={closeBedrockForm} size="xs" type="button" variant="text">
          <ChevronLeft className="size-3" />
          {t.onboarding.backToSignIn}
        </Button>
      ) : null}
      <div className="flex items-center justify-between gap-3">
        <h3 className="text-sm font-semibold">AWS Bedrock</h3>
        <a className="text-xs text-muted-foreground underline" href={DOCS_URL} rel="noreferrer" target="_blank">
          {copy.docs}
        </a>
      </div>

      {loadFailed ? (
        <p className="text-xs text-destructive">{copy.loadFailed}</p>
      ) : !status ? (
        <Loader2 aria-label={t.onboarding.connecting} className="size-4 animate-spin justify-self-center" />
      ) : (
        <>
          <SegmentedControl
            onChange={next => {
              setMethod(next)
              setSecrets(BLANK_SECRETS)
              setError('')
            }}
            options={[
              { id: 'profile', label: copy.methodProfile },
              { id: 'access_keys', label: copy.methodAccessKeys },
              { id: 'api_key', label: copy.methodApiKey }
            ]}
            value={method}
          />

          {method !== 'profile' ? (
            SECRET_FIELDS[method].map(field => (
              <Input
                aria-label={copy.fields[field]}
                autoComplete="off"
                className="font-mono"
                key={field}
                onChange={event => setSecrets(current => ({ ...current, [field]: event.target.value }))}
                onKeyDown={event => isSubmitEnter(event) && void connect()}
                placeholder={copy.fields[field]}
                type={field === 'access_key_id' ? 'text' : 'password'}
                value={secrets[field]}
              />
            ))
          ) : status.profiles.length > 0 ? (
            <Select onValueChange={setAwsProfile} value={awsProfile}>
              <SelectTrigger aria-label={copy.methodProfile}>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {status.profiles.map(name => (
                  <SelectItem key={name} value={name}>
                    {name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          ) : (
            <p className="text-xs leading-5 text-muted-foreground">{copy.noProfiles}</p>
          )}

          <label className="grid gap-1.5 text-xs text-muted-foreground">
            {copy.region}
            <Input
              autoComplete="off"
              className="font-mono"
              onChange={event => setRegion(event.target.value)}
              onKeyDown={event => isSubmitEnter(event) && void connect()}
              placeholder="us-east-1"
              value={region}
            />
          </label>

          {error ? (
            <p className="text-xs text-destructive" role="alert">
              {error}
            </p>
          ) : null}

          <div className="flex items-center justify-between gap-3">
            <div>
              {status.method ? (
                <Button disabled={busy} onClick={() => void disconnect()} size="sm" variant="ghost">
                  {copy.disconnect}
                </Button>
              ) : null}
            </div>
            <Button disabled={!complete || busy} onClick={() => void connect()}>
              {busy ? <Loader2 className="animate-spin" /> : <KeyRound />}
              {busy ? t.onboarding.connecting : t.common.connect}
            </Button>
          </div>
        </>
      )}
    </div>
  )
}
