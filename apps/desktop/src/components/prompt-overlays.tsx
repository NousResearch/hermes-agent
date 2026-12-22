'use client'

import { useStore } from '@nanostores/react'
import { type FormEvent, useCallback, useEffect, useMemo, useState } from 'react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { Field } from '@/components/ui/field'
import { Input } from '@/components/ui/input'
import { LogView } from '@/components/ui/log-view'
import { useI18n } from '@/i18n'
import { isMissingPendingPromptRequest } from '@/lib/gateway-rpc'
import { triggerHaptic } from '@/lib/haptics'
import { KeyRound, Loader2, Lock, ShieldLock } from '@/lib/icons'
import { $gateway } from '@/store/gateway'
import { reconnectAction } from '@/store/gateway-reconnect'
import { notifyError } from '@/store/notifications'
import {
  clearSecretRequest,
  clearSudoRequest,
  clearVaultCodeRequest,
  clearVaultSaveLoginRequest,
  clearVaultUnlockRequest,
  sessionSecretRequest,
  sessionSudoRequest,
  sessionVaultCodeRequest,
  sessionVaultSaveLoginRequest,
  sessionVaultUnlockRequest
} from '@/store/prompts'
import { forgetServerRequest, hasOpenServerRequest, respondToServerRequest } from '@/store/server-requests'

// Renders the modal mid-turn prompts the gateway raises and waits on: sudo
// password and skill secret capture. Dangerous-command / execute_code approval
// prefers the pending tool row, but also has a chat-level fallback when no row
// is mounted (remote gateway sessions can raise the request before the matching
// tool call is visible). Each Python-side caller blocks the agent thread until
// the matching `*.respond` RPC lands; without a renderer the agent stalls until
// its timeout and the tool is BLOCKED. Any close path (Esc, backdrop
// click) funnels through Radix's single `onOpenChange(false)` and maps to a
// refusal, so silence is never mistaken for consent, matching the TUI. We
// deliberately do NOT add onEscapeKeyDown / onInteractOutside handlers — they'd
// fire a second `*.respond` alongside onOpenChange (double-send) or block the
// backdrop-dismiss path.

/** Answer a card's server request with `value`. False when it already closed (expired / answered
 *  elsewhere). A real answer that could not be sent (its socket dropped) throws `offline`, so the
 *  card's catch keeps it up to answer again instead of closing as if the reply had gone. A cancel
 *  (empty value) needs no answer: it abandons the request so the card closes and the backend times
 *  it out as a refusal; throwing there would trap the user behind a modal until the socket returns. */
function sendCardAnswer(requestId: string, value: string, offline: string): boolean {
  if (respondToServerRequest(requestId, { value })) {
    return true
  }

  if (!hasOpenServerRequest(requestId)) {
    return false
  }

  if (value) {
    throw new Error(offline)
  }

  forgetServerRequest(requestId)

  return false
}

function SudoDialog({ sessionId }: { sessionId: string | null }) {
  const { t } = useI18n()
  const copy = t.prompts
  const $request = useMemo(() => sessionSudoRequest(sessionId), [sessionId])
  const request = useStore($request)
  const gateway = useStore($gateway)
  const [password, setPassword] = useState('')
  const [submitting, setSubmitting] = useState(false)

  useEffect(() => {
    setPassword('')
    setSubmitting(false)
  }, [request?.requestId])

  const send = useCallback(
    async (value: string) => {
      if (!request) {
        return
      }

      if (!gateway) {
        notifyError(new Error(copy.gatewayDisconnected), copy.sudoSendFailed, { action: reconnectAction() })

        return
      }

      setSubmitting(true)

      try {
        const delivered = sendCardAnswer(request.requestId, value, copy.gatewayDisconnected)

        // The request already expired or was answered elsewhere: a typed password went nowhere,
        // so say so instead of closing as if it had been sent. A cancel needs no answer.
        if (!delivered && value) {
          notifyError(new Error(copy.sudoRequestClosed), copy.sudoSendFailed)
        }

        triggerHaptic('submit')
        clearSudoRequest(request.sessionId, request.requestId)
      } catch (error) {
        if (isMissingPendingPromptRequest(error, 'password')) {
          clearSudoRequest(request.sessionId, request.requestId)

          return
        }

        notifyError(error, copy.sudoSendFailed)
        setSubmitting(false)
      }
    },
    [copy.gatewayDisconnected, copy.sudoRequestClosed, copy.sudoSendFailed, gateway, request]
  )

  // Cancel → empty password. The backend treats an empty sudo response as a
  // failed sudo (no command runs), so closing the dialog is a safe refusal.
  const onOpenChange = useCallback(
    (open: boolean) => {
      if (!open && !submitting && request) {
        void send('')
      }
    },
    [request, send, submitting]
  )

  const onSubmit = useCallback(
    (event: FormEvent<HTMLFormElement>) => {
      event.preventDefault()
      void send(password)
    },
    [password, send]
  )

  if (!request) {
    return null
  }

  return (
    <Dialog onOpenChange={onOpenChange} open>
      <DialogContent blurBackdrop={false} showCloseButton={false}>
        <DialogHeader>
          <DialogTitle icon={Lock}>{copy.sudoTitle}</DialogTitle>
          <DialogDescription>{request.description ?? copy.sudoDesc}</DialogDescription>
        </DialogHeader>

        {request.command?.trim() ? (
          <Field label={t.assistant.approval.command}>
            <LogView
              aria-label={t.assistant.approval.command}
              className="max-h-48 text-xs text-foreground"
              role="region"
              tabIndex={0}
            >
              {request.command}
            </LogView>
          </Field>
        ) : (
          <p className="text-xs text-(--ui-text-secondary)" role="status">
            {copy.sudoCommandUnavailable}
          </p>
        )}

        <form className="grid gap-3" onSubmit={onSubmit}>
          <Input
            autoFocus
            disabled={submitting}
            onChange={event => setPassword(event.target.value)}
            placeholder={copy.sudoPlaceholder}
            type="password"
            value={password}
          />
          <DialogFooter>
            <Button disabled={submitting} onClick={() => void send('')} type="button" variant="ghost">
              {t.common.cancel}
            </Button>
            <Button disabled={submitting} type="submit">
              {submitting ? <Loader2 className="size-3.5 animate-spin" /> : t.common.send}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}

function SecretDialog({ sessionId }: { sessionId: string | null }) {
  const { t } = useI18n()
  const copy = t.prompts
  const $request = useMemo(() => sessionSecretRequest(sessionId), [sessionId])
  const request = useStore($request)
  const gateway = useStore($gateway)
  const [value, setValue] = useState('')
  const [submitting, setSubmitting] = useState(false)

  useEffect(() => {
    setValue('')
    setSubmitting(false)
  }, [request?.requestId])

  const send = useCallback(
    async (secret: string) => {
      if (!request) {
        return
      }

      if (!gateway) {
        notifyError(new Error(copy.gatewayDisconnected), copy.secretSendFailed, { action: reconnectAction() })

        return
      }

      setSubmitting(true)

      try {
        sendCardAnswer(request.requestId, secret, copy.gatewayDisconnected)
        triggerHaptic('submit')
        clearSecretRequest(request.sessionId, request.requestId)
      } catch (error) {
        if (isMissingPendingPromptRequest(error, 'value')) {
          clearSecretRequest(request.sessionId, request.requestId)

          return
        }

        notifyError(error, copy.secretSendFailed)
        setSubmitting(false)
      }
    },
    [copy.gatewayDisconnected, copy.secretSendFailed, gateway, request]
  )

  const onOpenChange = useCallback(
    (open: boolean) => {
      if (!open && !submitting && request) {
        void send('')
      }
    },
    [request, send, submitting]
  )

  const onSubmit = useCallback(
    (event: FormEvent<HTMLFormElement>) => {
      event.preventDefault()
      void send(value)
    },
    [send, value]
  )

  if (!request) {
    return null
  }

  // portal_intake: the answer goes to Portal's write-only Secrets Plane, never to this profile's .env.
  const portal = request.delivery === 'portal_intake'

  return (
    <Dialog onOpenChange={onOpenChange} open>
      <DialogContent showCloseButton={false}>
        <DialogHeader>
          <DialogTitle icon={portal ? ShieldLock : KeyRound}>{request.envVar || copy.secretTitle}</DialogTitle>
          <DialogDescription className="whitespace-pre-line">{request.prompt || copy.secretDesc}</DialogDescription>
        </DialogHeader>

        {portal && (
          <div className="grid gap-2" data-secret-destination="portal">
            <Badge className="max-w-full whitespace-normal leading-snug" variant="success">
              <ShieldLock />
              {request.targetLabel || copy.secretPortalTarget}
            </Badge>
            <p className="text-xs text-(--ui-text-secondary)" role="note">
              {copy.secretPortalAssurance}
            </p>
          </div>
        )}

        <form className="grid gap-3" onSubmit={onSubmit}>
          <Input
            autoFocus
            disabled={submitting}
            onChange={event => setValue(event.target.value)}
            placeholder={request.envVar || copy.secretPlaceholder}
            type="password"
            value={value}
          />
          <DialogFooter>
            <Button disabled={submitting} onClick={() => void send('')} type="button" variant="ghost">
              {t.common.cancel}
            </Button>
            <Button disabled={submitting || !value} type="submit">
              {submitting ? (
                <Loader2 className="size-3.5 animate-spin" />
              ) : portal ? (
                copy.secretPortalSubmit
              ) : (
                t.common.send
              )}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}

/** Masked master-password card for an external password manager (1Password / Bitwarden).
 *  Mirrors SecretDialog's contract: closing without submitting answers "" (keep locked); a late
 *  answer after expiry is tolerated by the backend. The value only lives in this component. */
function VaultUnlockDialog({ sessionId }: { sessionId: string | null }) {
  const { t } = useI18n()
  const copy = t.prompts
  const $request = useMemo(() => sessionVaultUnlockRequest(sessionId), [sessionId])
  const request = useStore($request)
  const gateway = useStore($gateway)
  const [value, setValue] = useState('')
  const [submitting, setSubmitting] = useState(false)

  useEffect(() => {
    setValue('')
    setSubmitting(false)
  }, [request?.requestId])

  const send = useCallback(
    async (password: string) => {
      if (!request) {
        return
      }

      if (!gateway) {
        notifyError(new Error(copy.gatewayDisconnected), copy.vaultUnlockSendFailed, { action: reconnectAction() })

        return
      }

      setSubmitting(true)

      try {
        // The response frame goes back over the socket the request arrived on — the
        // backend that raised the prompt, never whatever gateway is foreground.
        sendCardAnswer(request.requestId, password, copy.gatewayDisconnected)
        triggerHaptic('submit')
        clearVaultUnlockRequest(request.sessionId, request.requestId)
      } catch (error) {
        if (isMissingPendingPromptRequest(error, 'password')) {
          clearVaultUnlockRequest(request.sessionId, request.requestId)

          return
        }

        notifyError(error, copy.vaultUnlockSendFailed)
        setSubmitting(false)
      } finally {
        setValue('')
      }
    },
    [copy.gatewayDisconnected, copy.vaultUnlockSendFailed, gateway, request]
  )

  if (!request) {
    return null
  }

  return (
    <Dialog onOpenChange={open => !open && !submitting && void send('')} open>
      <DialogContent showCloseButton={false}>
        <DialogHeader>
          <DialogTitle icon={ShieldLock}>{copy.vaultUnlockTitle(request.displayName)}</DialogTitle>
          <DialogDescription>{copy.vaultUnlockDesc(request.displayName)}</DialogDescription>
        </DialogHeader>

        <form
          className="grid gap-3"
          onSubmit={event => {
            event.preventDefault()
            void send(value)
          }}
        >
          <Input
            autoComplete="current-password"
            autoFocus
            disabled={submitting}
            onChange={event => setValue(event.target.value)}
            placeholder={copy.vaultUnlockPlaceholder}
            type="password"
            value={value}
          />
          <DialogFooter>
            <Button disabled={submitting} onClick={() => void send('')} type="button" variant="ghost">
              {copy.vaultUnlockKeepLocked}
            </Button>
            <Button disabled={submitting || !value} type="submit">
              {submitting ? <Loader2 className="size-3.5 animate-spin" /> : copy.vaultUnlockConfirm}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}

/** "Save this login" card: the agent is on a sign-in page for `site` with nothing in the vault.
 *  Identifier is plain, password masked; the pair goes to `vault.save_login.respond` as JSON and
 *  the backend stores it encrypted and fills the page. Closing answers "" (don't save). */
function VaultSaveLoginDialog({ sessionId }: { sessionId: string | null }) {
  const { t } = useI18n()
  const copy = t.prompts
  const $request = useMemo(() => sessionVaultSaveLoginRequest(sessionId), [sessionId])
  const request = useStore($request)
  const gateway = useStore($gateway)
  const [identifier, setIdentifier] = useState('')
  const [password, setPassword] = useState('')
  const [submitting, setSubmitting] = useState(false)

  useEffect(() => {
    setIdentifier('')
    setPassword('')
    setSubmitting(false)
  }, [request?.requestId])

  const send = useCallback(
    async (login: string) => {
      if (!request) {
        return
      }

      if (!gateway) {
        notifyError(new Error(copy.gatewayDisconnected), copy.vaultSaveSendFailed, { action: reconnectAction() })

        return
      }

      setSubmitting(true)

      try {
        sendCardAnswer(request.requestId, login, copy.gatewayDisconnected)
        triggerHaptic('submit')
        clearVaultSaveLoginRequest(request.sessionId, request.requestId)
      } catch (error) {
        if (isMissingPendingPromptRequest(error, 'login')) {
          clearVaultSaveLoginRequest(request.sessionId, request.requestId)

          return
        }

        notifyError(error, copy.vaultSaveSendFailed)
        setSubmitting(false)
      } finally {
        setIdentifier('')
        setPassword('')
      }
    },
    [copy.gatewayDisconnected, copy.vaultSaveSendFailed, gateway, request]
  )

  if (!request) {
    return null
  }

  const canSave = Boolean(identifier.trim()) && Boolean(password)

  return (
    <Dialog onOpenChange={open => !open && !submitting && void send('')} open>
      <DialogContent showCloseButton={false}>
        <DialogHeader>
          <DialogTitle icon={ShieldLock}>{copy.vaultSaveTitle(request.site)}</DialogTitle>
          <DialogDescription>{copy.vaultSaveDesc(request.origin)}</DialogDescription>
        </DialogHeader>

        <form
          className="grid gap-3"
          onSubmit={event => {
            event.preventDefault()

            if (canSave) {
              void send(JSON.stringify({ identifier: identifier.trim(), password }))
            }
          }}
        >
          <Field htmlFor="vault-save-identifier" label={copy.vaultSaveIdentifierLabel}>
            <Input
              autoComplete="username"
              autoFocus
              disabled={submitting}
              id="vault-save-identifier"
              onChange={event => setIdentifier(event.target.value)}
              placeholder={copy.vaultSaveIdentifierPlaceholder}
              value={identifier}
            />
          </Field>
          <Field htmlFor="vault-save-password" label={copy.vaultSavePasswordPlaceholder}>
            <Input
              autoComplete="current-password"
              disabled={submitting}
              id="vault-save-password"
              onChange={event => setPassword(event.target.value)}
              type="password"
              value={password}
            />
          </Field>
          <p className="text-xs text-muted-foreground">{copy.vaultSaveFootnote}</p>
          <DialogFooter>
            <Button disabled={submitting} onClick={() => void send('')} type="button" variant="ghost">
              {copy.vaultSaveDecline}
            </Button>
            <Button disabled={submitting || !canSave} type="submit">
              {submitting ? <Loader2 className="size-3.5 animate-spin" /> : copy.vaultSaveConfirm}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}

/** One-time-code card: the site asked for a second factor and no authenticator key is saved. The code
 *  is shown as typed (a 6-digit code is not worth masking and typos must be visible) and goes to the
 *  page over the vault socket; the model never sees it. Closing answers "" (skip). */
function VaultCodeDialog({ sessionId }: { sessionId: string | null }) {
  const { t } = useI18n()
  const copy = t.prompts
  const $request = useMemo(() => sessionVaultCodeRequest(sessionId), [sessionId])
  const request = useStore($request)
  const gateway = useStore($gateway)
  const [code, setCode] = useState('')
  const [submitting, setSubmitting] = useState(false)

  useEffect(() => {
    setCode('')
    setSubmitting(false)
  }, [request?.requestId])

  const send = useCallback(
    async (value: string) => {
      if (!request) {
        return
      }

      if (!gateway) {
        notifyError(new Error(copy.gatewayDisconnected), copy.vaultCodeSendFailed, { action: reconnectAction() })

        return
      }

      setSubmitting(true)

      try {
        sendCardAnswer(request.requestId, value, copy.gatewayDisconnected)
        triggerHaptic('submit')
        clearVaultCodeRequest(request.sessionId, request.requestId)
      } catch (error) {
        if (isMissingPendingPromptRequest(error, 'code')) {
          clearVaultCodeRequest(request.sessionId, request.requestId)

          return
        }

        notifyError(error, copy.vaultCodeSendFailed)
        setSubmitting(false)
      } finally {
        setCode('')
      }
    },
    [copy.gatewayDisconnected, copy.vaultCodeSendFailed, gateway, request]
  )

  if (!request) {
    return null
  }

  const trimmed = code.replace(/[\s-]/g, '')

  return (
    <Dialog onOpenChange={open => !open && !submitting && void send('')} open>
      <DialogContent showCloseButton={false}>
        <DialogHeader>
          <DialogTitle icon={ShieldLock}>{copy.vaultCodeTitle(request.site)}</DialogTitle>
          <DialogDescription>{copy.vaultCodeDesc(request.site)}</DialogDescription>
        </DialogHeader>

        <form
          className="grid gap-3"
          onSubmit={event => {
            event.preventDefault()

            if (trimmed) {
              void send(trimmed)
            }
          }}
        >
          <Field htmlFor="vault-code" label={copy.vaultCodeLabel}>
            <Input
              autoComplete="one-time-code"
              autoFocus
              disabled={submitting}
              id="vault-code"
              inputMode="numeric"
              onChange={event => setCode(event.target.value)}
              placeholder="123 456"
              value={code}
            />
          </Field>
          <p className="text-xs text-muted-foreground">{copy.vaultCodeFootnote}</p>
          <DialogFooter>
            <Button disabled={submitting} onClick={() => void send('')} type="button" variant="ghost">
              {copy.vaultCodeSkip}
            </Button>
            <Button disabled={submitting || !trimmed} type="submit">
              {submitting ? <Loader2 className="size-3.5 animate-spin" /> : copy.vaultCodeConfirm}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}

/** Mid-turn prompt surfaces for ONE session. Mounted by both the primary chat
 *  and each tile with its own session id, so a background/tiled session's
 *  blocking prompt renders instead of silently stalling. A chat with no session
 *  yet renders nothing: the sessionless prompts are `AppPromptOverlays`'. */
export function PromptOverlays({ sessionId }: { sessionId: string | null }) {
  return sessionId ? <PromptDialogs sessionId={sessionId} /> : null
}

/** The window's sessionless prompts (a Bot Screen install's sudo card is raised by the
 *  connection, not by a turn). Each window shell mounts it once, outside any chat, so the
 *  Bots view can answer it. */
export function AppPromptOverlays() {
  return <PromptDialogs sessionId={null} />
}

function PromptDialogs({ sessionId }: { sessionId: string | null }) {
  return (
    <>
      <SudoDialog sessionId={sessionId} />
      <SecretDialog sessionId={sessionId} />
      <VaultUnlockDialog sessionId={sessionId} />
      <VaultSaveLoginDialog sessionId={sessionId} />
      <VaultCodeDialog sessionId={sessionId} />
    </>
  )
}
