import type { ReactElement, ReactNode } from 'react'

import { ListRow, Pill } from '@/app/settings/primitives'
import { WebappOauthPasteField } from '@/app/settings/webapp-oauth-paste-field'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { useI18n } from '@/i18n'
import { hostHas } from '@/lib/host-capabilities'
import { AlertCircle, Check, Loader2, LogIn } from '@/lib/icons'

import type { AuthMode, RemoteSetup } from './use-remote-setup'

interface FieldProps {
  stacked: boolean
  title: string
  description?: string
  children: ReactNode
}

function Field({ stacked, title, description, children }: FieldProps): ReactElement {
  return stacked ? (
    <div className="grid gap-1.5">
      <span className="text-xs font-medium text-muted-foreground">{title}</span>
      {children}
      {description ? <span className="text-xs text-muted-foreground">{description}</span> : null}
    </div>
  ) : (
    <ListRow action={children} description={description} title={title} />
  )
}

function authDescriptionFor(
  firstRun: boolean,
  authMode: AuthMode,
  oauthConnected: boolean,
  isPassword: boolean,
  providerLabel: string,
  t: ReturnType<typeof useI18n>['t']
): string {
  const g = t.settings.gateway

  if (authMode === 'proxy') {
    if (oauthConnected) {
      return firstRun ? t.install.authProxySignedIn : g.authProxySignedIn
    }

    return firstRun ? t.install.authProxyNeedsSignIn : g.authProxyNeedsSignIn
  }

  if (firstRun) {
    return oauthConnected ? t.install.authSignedIn : t.install.authNeedsOauth(providerLabel)
  }

  if (oauthConnected) {
    return isPassword ? g.authSignedInPassword : g.authSignedInOauth
  }

  return isPassword ? g.authNeedsPassword : g.authNeedsOauth(providerLabel)
}

function RemoteUrlField({
  disabled,
  firstRun,
  onUrlChange,
  registry,
  setUrl,
  url,
  urlDisabled
}: {
  disabled: boolean
  firstRun: boolean
  onUrlChange?: () => void
  registry: boolean
  setUrl: (url: string) => void
  url: string
  urlDisabled: boolean
}): ReactElement {
  const { t } = useI18n()
  const copy = firstRun ? t.install : t.settings.gateway
  const urlTitle = registry ? t.settings.connections.urlTitle : copy.remoteUrlTitle

  return (
    <Field description={registry ? undefined : copy.remoteUrlDesc} stacked={firstRun} title={urlTitle}>
      <Input
        aria-label={urlTitle}
        autoComplete="url"
        disabled={disabled || urlDisabled}
        onChange={event => {
          setUrl(event.target.value)
          onUrlChange?.()
        }}
        placeholder={registry ? 'http://homelab.lan:9119' : t.install.remoteUrlPlaceholder}
        value={url}
      />
    </Field>
  )
}

function AuthModeSelector({
  authModes,
  disabled,
  firstRun,
  onSelect,
  proxy,
  selected
}: {
  authModes: readonly AuthMode[]
  disabled: boolean
  firstRun: boolean
  onSelect: (mode: AuthMode) => void
  proxy: boolean
  selected: AuthMode
}): ReactElement {
  const { t } = useI18n()
  const copy = firstRun ? t.install : t.settings.gateway

  return (
    <Field description={proxy ? copy.authProxyDesc : undefined} stacked={firstRun} title={copy.authTitle}>
      <div className="flex gap-2">
        {authModes.map(mode => (
          <Button
            disabled={disabled}
            key={mode}
            onClick={() => onSelect(mode)}
            size="sm"
            variant={selected === mode ? 'default' : 'outline'}
          >
            {mode === 'token' ? copy.tokenTitle : mode === 'oauth' ? copy.signIn : copy.authProxy}
          </Button>
        ))}
      </div>
    </Field>
  )
}

function RemoteAuthStatusField({
  authDescription,
  disabled,
  firstRun,
  isPassword,
  oauthConnected,
  onSignIn,
  onSignOut,
  providerLabel,
  proxy,
  showSignOut,
  signingIn,
  title,
  url
}: {
  authDescription: string
  disabled: boolean
  firstRun: boolean
  isPassword: boolean
  oauthConnected: boolean
  onSignIn: () => void
  onSignOut: () => void
  providerLabel: string
  proxy: boolean
  showSignOut: boolean
  signingIn: boolean
  title: string
  url: string
}): ReactElement {
  const { t } = useI18n()
  const g = t.settings.gateway
  const copy = firstRun ? t.install : g

  return (
    <Field description={authDescription} stacked={firstRun} title={title}>
      {oauthConnected ? (
        <div className="flex items-center gap-2">
          <Pill tone="primary">
            <Check className="size-3" />
            {firstRun ? t.install.connected : g.signedIn}
          </Pill>
          {showSignOut ? (
            <Button disabled={disabled || signingIn} onClick={onSignOut} variant="outline">
              {g.signOut}
            </Button>
          ) : null}
        </div>
      ) : (
        <Button disabled={disabled || signingIn || !url} onClick={onSignIn} size="sm">
          {signingIn ? <Loader2 className="animate-spin" /> : <LogIn />}
          {proxy || isPassword ? copy.signIn : copy.signInWith(providerLabel)}
        </Button>
      )}
    </Field>
  )
}

function RemoteTokenField({
  disabled,
  firstRun,
  onChange,
  token,
  tokenPreview,
  tokenSet
}: {
  disabled: boolean
  firstRun: boolean
  onChange: (token: string) => void
  token: string
  tokenPreview: string | null
  tokenSet: boolean
}): ReactElement {
  const { t } = useI18n()
  const copy = firstRun ? t.install : t.settings.gateway
  const placeholder = tokenSet
    ? t.settings.gateway.existingToken(tokenPreview ?? t.settings.gateway.savedToken)
    : copy.pasteSessionToken

  return (
    <Field description={copy.tokenDesc} stacked={firstRun} title={copy.tokenTitle}>
      <Input
        aria-label={copy.tokenTitle}
        autoComplete="off"
        disabled={disabled}
        onChange={event => onChange(event.target.value)}
        placeholder={placeholder}
        type="password"
        value={token}
      />
    </Field>
  )
}

interface RemoteSetupFieldsProps {
  setup: RemoteSetup
  disabled?: boolean
  /** Pins only the URL input: an env-owned remote (HERMES_DESKTOP_REMOTE_URL) still signs in here. */
  urlDisabled?: boolean
  urlOnly?: boolean
  onUrlChange?: () => void
}

export function RemoteSetupFields({
  setup,
  disabled = false,
  urlDisabled = false,
  urlOnly = false,
  onUrlChange
}: RemoteSetupFieldsProps): ReactElement {
  const { t } = useI18n()
  const g = t.settings.gateway
  const firstRun = setup.host === 'first-run'
  const registry = setup.host === 'registry'
  const { credentials, providerLabel, isPassword } = setup
  const proxy = credentials.authMode === 'proxy'
  const authModes = (['token', 'oauth', 'proxy'] as const).filter(
    mode => mode !== 'proxy' || hostHas('gatewayManagement')
  )
  // The registry always chooses auth explicitly; auto-detecting hosts keep the
  // choice visible when the probe cannot tell, while an explicit pick is pinned
  // (including a saved proxy connection, whose mode no probe can infer).
  const showAuthChoice =
    !urlOnly &&
    (registry || setup.probeStatus === 'error' || setup.pinnedAuth || credentials.authMode === 'proxy')
  const authDescription = authDescriptionFor(
    firstRun,
    credentials.authMode,
    credentials.oauthConnected,
    isPassword,
    providerLabel,
    t
  )

  return (
    <div className="grid gap-3">
      <RemoteUrlField
        disabled={disabled}
        firstRun={firstRun}
        onUrlChange={onUrlChange}
        registry={registry}
        setUrl={setup.setUrl}
        url={credentials.url}
        urlDisabled={urlDisabled}
      />
      {!registry && setup.probeStatus === 'probing' ? (
        <div className="flex items-center gap-2 text-sm text-muted-foreground">
          <Loader2 className="size-4 animate-spin" />
          {firstRun ? t.install.probing : g.probing}
        </div>
      ) : null}
      {!registry && setup.probeStatus === 'error' ? (
        <div className="flex items-center gap-2 text-sm text-destructive">
          <AlertCircle className="size-4" />
          {firstRun ? t.install.probeError : g.probeError}
        </div>
      ) : null}
      {showAuthChoice ? (
        <AuthModeSelector
          authModes={authModes}
          disabled={disabled}
          firstRun={firstRun}
          onSelect={setup.setAuthMode}
          proxy={proxy}
          selected={credentials.authMode}
        />
      ) : null}
      {!urlOnly && setup.authResolved && (credentials.authMode === 'oauth' || proxy) ? (
        <RemoteAuthStatusField
          authDescription={authDescription}
          disabled={disabled}
          firstRun={firstRun}
          isPassword={isPassword}
          oauthConnected={credentials.oauthConnected}
          onSignIn={() => void setup.signIn()}
          onSignOut={() => void setup.signOut()}
          providerLabel={providerLabel}
          proxy={proxy}
          showSignOut={setup.host === 'settings'}
          signingIn={setup.signingIn}
          title={firstRun ? t.install.authTitle : g.authTitle}
          url={setup.payload.remoteUrl ?? ''}
        />
      ) : null}
      <WebappOauthPasteField />
      {!urlOnly && setup.authResolved && credentials.authMode === 'token' ? (
        <RemoteTokenField
          disabled={disabled}
          firstRun={firstRun}
          onChange={setup.setToken}
          token={credentials.token}
          tokenPreview={credentials.tokenPreview}
          tokenSet={credentials.tokenSet}
        />
      ) : null}
      {setup.error ? <div className="text-sm text-destructive">{setup.error}</div> : null}
      {setup.success ? <div className="text-sm text-primary">{setup.success}</div> : null}
    </div>
  )
}
