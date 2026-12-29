import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'
import { useRef, useState } from 'react'

import { HandoffResult } from '@/components/free-tier/sign-in-dialog'
import { ModelPickerDialog } from '@/components/model-picker'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { ErrorIcon } from '@/components/ui/error-state'
import { Input } from '@/components/ui/input'
import { Loader } from '@/components/ui/loader'
import { getGlobalModelOptions, profileScopeKey } from '@/hermes'
import { useI18n } from '@/i18n'
import { handleExternalAnchorAuxClick, handleExternalAnchorClick } from '@/lib/external-open'
import { CheckCircle2, ExternalLink, Loader2 } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { otherMachineName } from '@/store/connection-names'
import { $activeConnectionId } from '@/store/connections'
import {
  cancelOnboardingFlow,
  type CliLoginFlow,
  closeManualOnboarding,
  copyDeviceCode,
  copyExternalCommand,
  type OnboardingContext,
  type OnboardingFlow,
  type OnboardingSignedIn,
  recheckExternalSignin,
  reopenCliSignInPage,
  retryFailedSignIn,
  setCliSignInCode,
  setOnboardingCode,
  setOnboardingModel,
  startCliSignIn,
  startManualOnboarding,
  submitCliSignInCode,
  submitOnboardingCode
} from '@/store/onboarding'
import type { OAuthProvider } from '@/types/hermes'

import { GatewayAutostartCheckbox, useGatewayAutostartOffer } from './gateway-autostart-offer'
import { providerTitle } from './providers'
export function FlowPanel({
  ctx,
  flow,
  leaving,
  manual = false,
  onBegin
}: {
  ctx: OnboardingContext
  flow: OnboardingFlow
  leaving: boolean
  manual?: boolean
  onBegin: () => void
}) {
  const { t } = useI18n()
  const title = 'provider' in flow && flow.provider ? providerTitle(flow.provider) : ''

  if (flow.status === 'starting') {
    return <Status>{t.onboarding.startingSignIn(title)}</Status>
  }

  if (flow.status === 'submitting') {
    return <Status>{t.onboarding.verifyingCode(title)}</Status>
  }

  if (flow.status === 'success') {
    return <Status>{t.onboarding.connectedPicking(title)}</Status>
  }

  if (flow.status === 'confirming_model') {
    return <ConfirmingModelPanel ctx={ctx} flow={flow} leaving={leaving} manual={manual} onBegin={onBegin} />
  }

  if (flow.status === 'error') {
    // Recovery in the order a stuck user needs it: retry the same provider
    // (when we know which one failed), fall back to a pasted API key, or go
    // back to the provider list. Raw error text stays behind Details.
    const failedProvider = flow.provider

    return (
      <div className="grid gap-3">
        <div className="flex items-center gap-1.5 text-sm text-destructive">
          <ErrorIcon className="shrink-0" size="0.875rem" />
          <span>{flow.message || t.onboarding.signInFailed}</span>
        </div>
        {flow.detail ? (
          <details className="text-xs text-muted-foreground">
            <summary className="cursor-pointer select-none">{t.onboarding.errorDetails}</summary>
            <pre className="mt-1 whitespace-pre-wrap wrap-break-word font-mono text-[0.6875rem]">{flow.detail}</pre>
          </details>
        ) : null}
        <div className="flex flex-wrap justify-end gap-2">
          <Button onClick={cancelOnboardingFlow} variant="text">
            {t.onboarding.pickDifferentProvider}
          </Button>
          <Button onClick={() => startManualOnboarding(null, ctx.scope ?? ctx.profile)} variant="outline">
            {t.onboarding.useApiKeyInstead}
          </Button>
          {failedProvider ? (
            <Button onClick={() => void retryFailedSignIn(failedProvider, ctx)}>{t.onboarding.tryAgain}</Button>
          ) : null}
        </div>
      </div>
    )
  }

  if (flow.status === 'awaiting_user') {
    return (
      <Step title={t.onboarding.signInWith(title)}>
        <ol className="list-decimal space-y-1 pl-5 text-sm text-muted-foreground">
          <li>{t.onboarding.openedBrowser(title)}</li>
          <li>{t.onboarding.authorizeThere}</li>
          <li>{t.onboarding.copyAuthCode}</li>
        </ol>
        <Input
          autoFocus
          onChange={e => setOnboardingCode(e.target.value)}
          onKeyDown={e => e.key === 'Enter' && !e.nativeEvent.isComposing && void submitOnboardingCode(ctx)}
          placeholder={t.onboarding.pasteAuthCode}
          value={flow.code}
        />
        <ProviderAccountNotice provider={flow.provider} />
        <FlowFooter left={<DocsLink href={flow.start.auth_url}>{t.onboarding.reopenAuthPage}</DocsLink>}>
          <CancelBtn />
          <Button disabled={!flow.code.trim()} onClick={() => void submitOnboardingCode(ctx)}>
            {t.common.continue}
          </Button>
        </FlowFooter>
      </Step>
    )
  }

  const cliStep = cliSignInStep(flow, ctx, title, t)

  if (cliStep) {
    return cliStep
  }

  if (flow.status === 'external_pending') {
    return (
      <Step title={t.onboarding.signInWith(title)}>
        <p className="text-sm text-muted-foreground">
          {/* Only the discontinued Qwen login's command saves a replacement provider instead of signing in. */}
          {flow.provider.completion === 'saved_model'
            ? t.onboarding.qwenOAuthDiscontinued
            : t.onboarding.externalPending(title)}
        </p>
        <RunOnMachine ctx={ctx} />
        <CodeBlock
          copied={flow.copied}
          failed={flow.copyFailed}
          onCopy={() => void copyExternalCommand()}
          text={flow.provider.cli_command}
        />
        <FlowFooter
          left={
            flow.provider.docs_url ? (
              <DocsLink href={flow.provider.docs_url}>{t.onboarding.docs(title)}</DocsLink>
            ) : null
          }
        >
          <CancelBtn />
          <Button onClick={() => void recheckExternalSignin(ctx)}>{t.onboarding.signedIn}</Button>
        </FlowFooter>
      </Step>
    )
  }

  if (flow.status !== 'polling') {
    return null
  }

  return (
    <Step title={t.onboarding.signInWith(title)}>
      <p className="text-sm text-muted-foreground">{t.onboarding.deviceCodeOpened(title)}</p>
      <DeviceCode
        code={flow.start.user_code}
        copied={flow.copied}
        failed={flow.copyFailed}
        onCopy={() => void copyDeviceCode()}
      />
      <FlowFooter left={<DocsLink href={flow.start.verification_url}>{t.onboarding.reopenVerification}</DocsLink>}>
        <span className="flex items-center gap-2 text-xs text-muted-foreground">
          <Loader2 className="size-3 animate-spin" />
          {t.onboarding.waitingAuthorize}
        </span>
        <CancelBtn size="sm" />
      </FlowFooter>
    </Step>
  )
}

/** The steps of a CLI provider sign-in Hermes runs itself (`cli_login` on the card); null for any other flow. */
function cliSignInStep(
  flow: OnboardingFlow,
  ctx: OnboardingContext,
  title: string,
  t: ReturnType<typeof useI18n>['t']
): React.ReactNode {
  if (flow.status === 'cli_login') {
    return <CliSignInPanel ctx={ctx} flow={flow} title={title} />
  }

  if (flow.status === 'cli_account_done') {
    const c = t.onboarding.cliSignIn

    return (
      <Step title={flow.account === 'new' ? c.accountAddedTitle : c.signedInAgainTitle}>
        <p className="text-sm text-muted-foreground" data-slot="cli-sign-in-done">
          {flow.account === 'new' ? c.accountAdded(title) : c.signedInAgain(title)}
        </p>
        <FlowFooter>
          <Button onClick={closeManualOnboarding}>{t.common.done}</Button>
        </FlowFooter>
      </Step>
    )
  }

  if (flow.status === 'external_pending' && flow.provider.cli_login) {
    const c = t.onboarding.cliSignIn

    return (
      <Step title={t.onboarding.signInWith(title)}>
        <p className="text-sm text-muted-foreground">{c.intro}</p>
        <details className="text-xs text-muted-foreground">
          <summary className="cursor-pointer select-none">{c.runYourself}</summary>
          <div className="mt-2 grid gap-2">
            <RunOnMachine ctx={ctx} />
            <CodeBlock
              copied={flow.copied}
              failed={flow.copyFailed}
              onCopy={() => void copyExternalCommand()}
              text={flow.provider.cli_command}
            />
            <Button className="justify-self-end" onClick={() => void recheckExternalSignin(ctx)} variant="outline">
              {t.onboarding.signedIn}
            </Button>
          </div>
        </details>
        <FlowFooter
          left={
            flow.provider.docs_url ? (
              <DocsLink href={flow.provider.docs_url}>{t.onboarding.docs(title)}</DocsLink>
            ) : null
          }
        >
          <CancelBtn />
          <Button data-slot="cli-sign-in-start" onClick={() => void startCliSignIn(flow.provider, ctx)}>
            {c.startButton}
          </Button>
        </FlowFooter>
      </Step>
    )
  }

  return null
}

function CliSignInPanel({ ctx, flow, title }: { ctx: OnboardingContext; flow: CliLoginFlow; title: string }) {
  const { t } = useI18n()
  const c = t.onboarding.cliSignIn
  const submit = () => void submitCliSignInCode(ctx)

  return (
    <Step title={t.onboarding.signInWith(title)}>
      <p className="text-sm text-muted-foreground" data-slot="cli-sign-in-status">
        {flow.opened ? c.opened : c.starting}
      </p>
      {flow.opened ? (
        <label className="grid gap-1.5 text-xs text-muted-foreground">
          {c.codeLabel}
          <Input
            disabled={flow.submitting}
            onChange={e => setCliSignInCode(e.target.value)}
            onKeyDown={e => e.key === 'Enter' && !e.nativeEvent.isComposing && submit()}
            placeholder={c.codePlaceholder}
            value={flow.code}
          />
        </label>
      ) : null}
      {flow.message ? (
        <p className="flex items-center gap-1.5 text-xs text-destructive" data-slot="cli-sign-in-message">
          <ErrorIcon className="shrink-0" size="0.75rem" />
          {flow.message}
        </p>
      ) : null}
      <FlowFooter
        left={
          flow.opened ? (
            <Button onClick={() => void reopenCliSignInPage()} size="inline" variant="text">
              <ExternalLink className="size-3" />
              {c.reopen}
            </Button>
          ) : null
        }
      >
        <span className="flex items-center gap-2 text-xs text-muted-foreground">
          <Loader2 className="size-3 animate-spin" />
          {c.waiting}
        </span>
        <CancelBtn size="sm" />
        {flow.opened ? (
          <Button disabled={!flow.code.trim() || flow.submitting} onClick={submit} size="sm">
            {t.common.continue}
          </Button>
        ) : null}
      </FlowFooter>
    </Step>
  )
}

function Step({ children, title }: { children: React.ReactNode; title: string }) {
  return (
    <div className="grid min-w-0 gap-4">
      <h3 className="text-sm font-semibold">{title}</h3>
      {children}
    </div>
  )
}

// Device-code display: OTP-style — each character in its own readonly cell.
// The whole row is the copy button (no side button, no checkmark); on copy the
// cells flash emerald for feedback, and a refused copy says so under them (toasts sit below this
// layer). Dashes render as quiet separators.
export function DeviceCode({
  code,
  copied,
  failed,
  onCopy
}: {
  code: string
  copied: boolean
  failed?: boolean
  onCopy: () => void
}) {
  const { t } = useI18n()

  return (
    <div className="grid gap-2">
      <button
        aria-label={t.onboarding.copy}
        className="group flex w-full items-center justify-center gap-1.5"
        onClick={onCopy}
        type="button"
      >
        {[...code].map((ch, i) =>
          ch === '-' || ch === ' ' ? (
            <span className="w-1.5 text-center text-lg text-muted-foreground" key={i}>
              –
            </span>
          ) : (
            <span
              className={cn(
                'flex size-10 items-center justify-center rounded-md border font-mono text-xl font-semibold uppercase transition-colors',
                copied
                  ? 'border-primary/50 text-primary'
                  : 'border-(--stroke-nous) text-foreground group-hover:border-(--ui-stroke-secondary)'
              )}
              key={i}
            >
              {ch}
            </span>
          )
        )}
      </button>
      {failed && (
        <p className="text-center text-xs text-destructive" role="alert">
          {t.common.copyFailed}
        </p>
      )}
    </div>
  )
}

/** The login lives with the agent's machine: a command run on this computer signs in the wrong one. */
function RunOnMachine({ ctx }: { ctx: OnboardingContext }) {
  const { t } = useI18n()
  const activeConnectionId = useStore($activeConnectionId)
  const machine = otherMachineName(ctx.scope?.connectionId || activeConnectionId)

  return machine ? (
    <p className="text-sm font-medium" data-slot="run-on-machine">
      {t.onboarding.runOnMachine(machine)}
    </p>
  ) : null
}

function CodeBlock({
  copied,
  failed,
  onCopy,
  text
}: {
  copied: boolean
  failed?: boolean
  onCopy: () => void
  text: string
}) {
  const { t } = useI18n()

  return (
    <div className="flex items-center justify-between gap-3 rounded-md border border-(--stroke-nous) px-3 py-2">
      <code className="min-w-0 flex-1 break-all font-mono text-sm">
        <span className="mr-2 select-none text-muted-foreground">$</span>
        <span data-selectable-text="true">{text}</span>
      </code>
      <Button onClick={onCopy} size="sm" variant="outline">
        {copied ? t.common.copied : failed ? t.common.copyFailed : t.onboarding.copy}
      </Button>
    </div>
  )
}

function FlowFooter({ children, left }: { children: React.ReactNode; left?: React.ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-3">
      <div className="min-w-0">{left}</div>
      <div className="flex items-center gap-3">{children}</div>
    </div>
  )
}

function CancelBtn({ size = 'default' }: { size?: 'default' | 'sm' }) {
  const { t } = useI18n()

  return (
    <Button onClick={cancelOnboardingFlow} size={size} variant="ghost">
      {t.common.cancel}
    </Button>
  )
}

function ConfirmingModelPanel({
  flow,
  leaving,
  manual,
  onBegin,
  ctx
}: {
  flow: Extract<OnboardingFlow, { status: 'confirming_model' }>
  leaving: boolean
  manual: boolean
  onBegin: () => void
  ctx: OnboardingContext
}) {
  const { t } = useI18n()
  // Local state controls whether the model picker dialog is open.
  // We reuse the existing ModelPickerDialog component (the same picker
  // available from the chat shell) rather than building an inline
  // dropdown — gives us search, multi-provider listing if relevant, and
  // a familiar UI for users who'll see this picker again later.
  const [pickerOpen, setPickerOpen] = useState(false)
  const changeButton = useRef<HTMLButtonElement>(null)
  const autostart = useGatewayAutostartOffer(ctx.scope?.connectionId)

  // Pull pricing + tier for the displayed default so the confirm card
  // shows the same $/Mtok + Free/Pro info the picker and CLI do.
  const options = useQuery({
    queryKey: ['onboarding-model-options', profileScopeKey(ctx.scope ?? ctx.profile), flow.providerSlug],
    queryFn: () => getGlobalModelOptions({ includeUnconfigured: true, explicitOnly: false }, ctx.scope ?? ctx.profile)
  })

  const providerRow = options.data?.providers?.find(
    p => String(p.slug).toLowerCase() === flow.providerSlug.toLowerCase()
  )

  // Usage-window plans cover requests under the plan allowance; keep pay-as-you-go Mtok rates off the onboarding confirm card.
  const price =
    providerRow?.plan_usage?.kind === 'usage_window' ? undefined : providerRow?.pricing?.[flow.currentModel]
  const freeTier = providerRow?.free_tier
  const keepingDefault = Boolean(flow.keepExistingDefault)

  return (
    <div
      className={cn(
        'grid gap-5 p-1 text-left transition duration-200 ease-out',
        leaving ? 'opacity-0' : 'opacity-100'
      )}
    >
      <div className="flex items-start gap-3 pr-6">
        <span className="mt-0.5 flex size-8 shrink-0 items-center justify-center rounded-full bg-ds-success/12 text-ds-success">
          <CheckCircle2 className="size-4" />
        </span>
        <div className="grid min-w-0 gap-1">
          <h2 className="text-base font-semibold tracking-tight text-foreground">
            {t.onboarding.connectedProvider(flow.label)}
          </h2>
          <p className="text-sm text-muted-foreground">
            {keepingDefault ? t.onboarding.defaultUnchangedDesc : t.onboarding.defaultReadyDesc}
          </p>
        </div>
      </div>

      {flow.signedIn ? <SignedInLines leaving={leaving} signedIn={flow.signedIn} /> : null}

      <div className="flex items-center justify-between gap-3 rounded-xl border border-(--ui-stroke-tertiary) bg-(--ui-bg-tertiary)/40 px-4 py-3">
        <div className="grid min-w-0 gap-0.5">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-xs font-medium text-muted-foreground">{t.onboarding.defaultModel}</span>
            {freeTier === true && (
              <Badge size="xs" variant="success">
                {t.onboarding.freeTier}
              </Badge>
            )}
            {freeTier === false && (
              <Badge size="xs" variant="default">
                {t.onboarding.pro}
              </Badge>
            )}
          </div>
          <p className="truncate font-mono text-sm font-medium text-foreground">{flow.currentModel}</p>
          {price && (price.input || price.output) && (
            <p className="text-xs text-muted-foreground">
              {price.free ? t.onboarding.free : t.onboarding.price(price.input || '?', price.output || '?')}
            </p>
          )}
        </div>
        <Button
          className="shrink-0"
          disabled={flow.saving}
          onClick={() => setPickerOpen(true)}
          ref={changeButton}
          size="sm"
          type="button"
          variant="outline"
        >
          {t.onboarding.change}
        </Button>
      </div>

      {autostart.offered && (
        <GatewayAutostartCheckbox
          checked={autostart.keepRunning}
          disabled={flow.saving}
          onChange={autostart.setKeepRunning}
        />
      )}

      <div className="flex items-center justify-end gap-2 pt-1">
        <Button
          autoFocus
          disabled={flow.saving}
          onClick={() => {
            // Best-effort and not awaited: the login service never holds anyone out of chat.
            void autostart.apply()
            onBegin()
          }}
          type="button"
        >
          {flow.saving ? <Loader2 className="size-3.5 animate-spin" /> : null}
          {keepingDefault || manual ? t.common.done : t.onboarding.startChatting}
        </Button>
      </div>

      {/*
        ModelPickerDialog's content sits on the modal rung, which is below the
        onboarding overlay — it would render underneath and swallow pointer
        events. Lift it to the rung above onboarding. Its own dim-backdrop
        layer stays on the modal-backdrop rung: onboarding already dims the
        rest of the screen, so a second backdrop would double up.
      */}
      <ModelPickerDialog
        contentClassName="z-(--z-onboarding-popover)"
        currentModel={flow.currentModel}
        currentProvider={flow.providerSlug}
        onCloseAutoFocus={event => {
          if (changeButton.current?.isConnected) {
            event.preventDefault()
            changeButton.current.focus({ preventScroll: true })
          }
        }}
        onOpenChange={setPickerOpen}
        onSelect={({ model, provider }) => {
          // The picker lists models from every configured provider, not just
          // the one the user just signed in with. Persist the assignment
          // against the provider that actually serves the picked model (and
          // sync the card label to it) — otherwise a foreign model gets
          // paired with the sign-in provider and chat errors out.
          const picked = options.data?.providers?.find(
            p => String(p.slug).toLowerCase() === String(provider).toLowerCase()
          )

          void setOnboardingModel(model, provider, picked?.name)
          setPickerOpen(false)
        }}
        open={pickerOpen}
        ownerConnectionId={ctx.scope ? (ctx.scope.connectionId ?? null) : undefined}
        profile={ctx.profile}
        request={ctx.requestGateway}
      />
    </div>
  )
}

/** Which account the sign-in landed on and what moved: the free-tier result's own lines. */
function SignedInLines({ leaving, signedIn: { email, handoff } }: { leaving: boolean; signedIn: OnboardingSignedIn }) {
  const { t } = useI18n()

  return (
    <div
      className={cn(
        'grid gap-1.5 transition duration-200 ease-out',
        leaving ? 'opacity-0' : 'opacity-100'
      )}
    >
      {email ? (
        <p className="text-sm text-muted-foreground">
          {t.freeTier.signedInAsLabel} <span className="font-medium text-foreground">{email}</span>
        </p>
      ) : null}
      {handoff ? <HandoffResult handoff={handoff} /> : null}
    </div>
  )
}

/** Optional plan notice and links a provider plugin declares for its account card. */
function ProviderAccountNotice({ provider }: { provider: OAuthProvider }) {
  const links = provider.links?.filter(link => link.url && link.label) ?? []

  if (!provider.plan_notice && links.length === 0) {
    return null
  }

  return (
    <div className="grid gap-1 text-xs text-muted-foreground">
      {provider.plan_notice ? <p>{provider.plan_notice}</p> : null}
      {links.length > 0 ? (
        <div className="flex flex-wrap gap-x-2">
          {links.map(link => (
            <DocsLink href={link.url} key={link.url}>
              {link.label}
            </DocsLink>
          ))}
        </div>
      ) : null}
    </div>
  )
}

export function DocsLink({ children, href }: { children: React.ReactNode; href: string }) {
  return (
    <Button asChild size="xs" variant="text">
      <a
        href={href}
        onAuxClick={event => handleExternalAnchorAuxClick(event, href)}
        onClick={event => handleExternalAnchorClick(event, href)}
        rel="noreferrer"
        target="_blank"
      >
        <ExternalLink className="size-3" />
        {children}
      </a>
    </Button>
  )
}

export function Status({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex items-center gap-2.5 py-1 text-sm text-muted-foreground" role="status">
      <Loader className="size-7" type="lemniscate-bloom" />
      {children}
    </div>
  )
}
