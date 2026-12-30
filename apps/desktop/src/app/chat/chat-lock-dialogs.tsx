import { useStore } from '@nanostores/react'
import { type FormEvent, useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import type { ChatLockErrorCode } from '@/global'
import { type Translations, useI18n } from '@/i18n'
import { enChatLock } from '@/i18n/en_chat_lock'
import { hostHas } from '@/lib/host-capabilities'
import {
  $chatLock,
  $chatLockDialog,
  $lockedHiddenSessionIds,
  changeChatLockPasscode,
  closeChatLockDialog,
  ensureChatLockSync,
  isSessionLockedHidden,
  lockChatSession,
  openResetChatLockDialog,
  regenerateChatLockRecoveryPassphrase,
  removeChatSessionLock,
  resetChatLockPasscode,
  setChatLockPasscode
} from '@/store/chat-lock'
import { notify, notifyError } from '@/store/notifications'
import { $focusedStoredSessionId } from '@/store/session-focus'

export const MIN_PASSCODE_CHARS = 6
export const MIN_RECOVERY_CHARS = 12

function codePointLength(value: string): number {
  return [...value.normalize('NFKC')].length
}

function isBlank(value: string): boolean {
  return value.normalize('NFKC').trim().length === 0
}

export function useCooldownSeconds(cooldownUntil: number | null): number {
  const [now, setNow] = useState(Date.now)
  const remaining = cooldownUntil && cooldownUntil > now ? Math.ceil((cooldownUntil - now) / 1000) : 0

  useEffect(() => {
    if (!cooldownUntil || cooldownUntil <= Date.now()) {
      return
    }

    setNow(Date.now())
    const id = window.setInterval(() => {
      const current = Date.now()
      setNow(current)

      if (current >= cooldownUntil) {
        window.clearInterval(id)
      }
    }, 500)

    return () => window.clearInterval(id)
  }, [cooldownUntil])

  return remaining
}

export function chatLockErrorText(
  error: ChatLockErrorCode | undefined,
  cooldownSeconds: number,
  t: Translations
): string {
  const c = t.chatLock ?? enChatLock

  if (error === 'cooldown' || cooldownSeconds > 0) {
    return c.cooldownMessage(Math.max(1, cooldownSeconds))
  }

  switch (error) {
    case 'no_recovery_passphrase':
      return c.noRecoveryPassphraseSet
    case 'recovery_equals_passcode':
      return c.recoveryMatchesPasscode
    case 'recovery_too_short':
      return c.recoveryTooShort
    case 'state_unreadable':
      return c.stateUnreadableDesc
    case 'too_long':
      return c.passcodeTooLong
    case 'too_short':
      return c.passcodeTooShort
    case 'wrong_passcode':
      return c.wrongPasscode
    case 'wrong_recovery_passphrase':
      return c.wrongRecoveryPassphrase
    default:
      return c.actionFailed
  }
}

function cooldownRemainingSeconds(cooldownUntil: number | null): number {
  return cooldownUntil ? Math.max(0, Math.ceil((cooldownUntil - Date.now()) / 1000)) : 0
}

function ResetTriggerOrNote({ hasRecoveryPassphrase }: { hasRecoveryPassphrase: boolean }) {
  const { t } = useI18n()
  const c = t.chatLock ?? enChatLock

  if (!hasRecoveryPassphrase) {
    return <span className="text-xs text-(--ui-text-tertiary)">{c.noRecoveryPassphraseSet}</span>
  }

  return (
    <Button onClick={openResetChatLockDialog} size="sm" type="button" variant="text">
      {c.resetWithRecovery}
    </Button>
  )
}

function validateSetupInputs(
  passcode: string,
  confirmPasscode: string,
  recovery: string,
  confirmRecovery: string,
  c: typeof enChatLock
): string | null {
  if (isBlank(passcode) || codePointLength(passcode) < MIN_PASSCODE_CHARS) {
    return c.passcodeTooShort
  }

  if (passcode !== confirmPasscode) {
    return c.passcodeMismatch
  }

  if (isBlank(recovery) || codePointLength(recovery) < MIN_RECOVERY_CHARS) {
    return c.recoveryTooShort
  }

  if (recovery !== confirmRecovery) {
    return c.recoveryMismatch
  }

  if (recovery.normalize('NFKC') === passcode.normalize('NFKC')) {
    return c.recoveryMatchesPasscode
  }

  return null
}

function SetupPasscodeDialog({ sessionId }: { sessionId?: string }) {
  const { t } = useI18n()
  const c = t.chatLock ?? enChatLock
  const [passcode, setPasscode] = useState('')
  const [confirmPasscode, setConfirmPasscode] = useState('')
  const [recovery, setRecovery] = useState('')
  const [confirmRecovery, setConfirmRecovery] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)

  const submit = async (event: FormEvent) => {
    event.preventDefault()

    if (submitting) {
      return
    }

    const validationError = validateSetupInputs(passcode, confirmPasscode, recovery, confirmRecovery, c)

    if (validationError) {
      setError(validationError)

      return
    }

    setSubmitting(true)
    setError(null)

    try {
      const setRes = await setChatLockPasscode(passcode, recovery)

      if (!setRes.ok) {
        setError(chatLockErrorText(setRes.error, 0, t))

        return
      }

      if (sessionId) {
        const lockRes = await lockChatSession(sessionId)

        if (!lockRes.ok) {
          setError(chatLockErrorText(lockRes.error, 0, t))

          return
        }

        notify({ durationMs: 2_000, kind: 'success', message: c.chatLocked })
      } else {
        notify({ durationMs: 2_000, kind: 'success', message: c.passcodeSaved })
      }

      closeChatLockDialog()
    } catch (err) {
      notifyError(err, c.actionFailed)
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <Dialog onOpenChange={open => !open && closeChatLockDialog()} open>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>{c.setupTitle}</DialogTitle>
          <DialogDescription>{c.setupDesc}</DialogDescription>
        </DialogHeader>
        <form className="flex flex-col gap-3" onSubmit={event => void submit(event)}>
          <div className="flex flex-col gap-1.5">
            <label className="text-xs font-medium text-(--ui-text-secondary)" htmlFor="chat-lock-setup-passcode">
              {c.passcodeLabel}
            </label>
            <Input
              autoComplete="new-password"
              autoFocus
              disabled={submitting}
              id="chat-lock-setup-passcode"
              onChange={event => {
                setPasscode(event.target.value)
                setError(null)
              }}
              placeholder={c.passcodePlaceholder}
              type="password"
              value={passcode}
            />
          </div>
          <div className="flex flex-col gap-1.5">
            <label className="text-xs font-medium text-(--ui-text-secondary)" htmlFor="chat-lock-setup-confirm">
              {c.confirmPasscodeLabel}
            </label>
            <Input
              autoComplete="new-password"
              disabled={submitting}
              id="chat-lock-setup-confirm"
              onChange={event => {
                setConfirmPasscode(event.target.value)
                setError(null)
              }}
              placeholder={c.confirmPasscodeLabel}
              type="password"
              value={confirmPasscode}
            />
          </div>
          <div className="flex flex-col gap-1.5">
            <label className="text-xs font-medium text-(--ui-text-secondary)" htmlFor="chat-lock-setup-recovery">
              {c.recoveryPassphraseLabel}
            </label>
            <Input
              autoComplete="new-password"
              disabled={submitting}
              id="chat-lock-setup-recovery"
              onChange={event => {
                setRecovery(event.target.value)
                setError(null)
              }}
              placeholder={c.recoveryPassphrasePlaceholder}
              type="password"
              value={recovery}
            />
            <p className="text-xs text-(--ui-text-tertiary)">{c.setupRecoveryHint}</p>
          </div>
          <div className="flex flex-col gap-1.5">
            <label
              className="text-xs font-medium text-(--ui-text-secondary)"
              htmlFor="chat-lock-setup-recovery-confirm"
            >
              {c.confirmRecoveryPassphraseLabel}
            </label>
            <Input
              autoComplete="new-password"
              disabled={submitting}
              id="chat-lock-setup-recovery-confirm"
              onChange={event => {
                setConfirmRecovery(event.target.value)
                setError(null)
              }}
              placeholder={c.confirmRecoveryPassphraseLabel}
              type="password"
              value={confirmRecovery}
            />
          </div>
          {error && (
            <p className="text-xs text-destructive" role="alert">
              {error}
            </p>
          )}
          <p className="text-xs text-(--ui-text-tertiary)">{c.settingsNote}</p>
          <DialogFooter>
            <Button disabled={submitting} onClick={closeChatLockDialog} type="button" variant="ghost">
              {t.common.cancel}
            </Button>
            <Button disabled={submitting} type="submit">
              {sessionId ? c.setupAndLockSubmit : c.setupSubmit}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}

function ChangePasscodeDialog() {
  const { t } = useI18n()
  const c = t.chatLock ?? enChatLock
  const lockState = useStore($chatLock)
  const cooldownSeconds = useCooldownSeconds(lockState.cooldownUntil)
  const [currentPasscode, setCurrentPasscode] = useState('')
  const [nextPasscode, setNextPasscode] = useState('')
  const [confirmPasscode, setConfirmPasscode] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)

  const submit = async (event: FormEvent) => {
    event.preventDefault()

    if (submitting || cooldownSeconds > 0) {
      return
    }

    if (isBlank(nextPasscode) || codePointLength(nextPasscode) < MIN_PASSCODE_CHARS) {
      setError(c.passcodeTooShort)

      return
    }

    if (nextPasscode !== confirmPasscode) {
      setError(c.passcodeMismatch)

      return
    }

    setSubmitting(true)
    setError(null)

    try {
      const res = await changeChatLockPasscode(currentPasscode, nextPasscode)

      if (!res.ok) {
        setError(chatLockErrorText(res.error, cooldownRemainingSeconds(res.snapshot.cooldownUntil), t))

        return
      }

      notify({ durationMs: 2_000, kind: 'success', message: c.passcodeChanged })
      closeChatLockDialog()
    } catch (err) {
      notifyError(err, c.actionFailed)
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <Dialog onOpenChange={open => !open && closeChatLockDialog()} open>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>{c.changeTitle}</DialogTitle>
          <DialogDescription>{c.changeDesc}</DialogDescription>
        </DialogHeader>
        <form className="flex flex-col gap-3" onSubmit={event => void submit(event)}>
          <div className="flex flex-col gap-1.5">
            <label className="text-xs font-medium text-(--ui-text-secondary)" htmlFor="chat-lock-current-passcode">
              {c.currentPasscodeLabel}
            </label>
            <Input
              autoComplete="current-password"
              autoFocus
              disabled={submitting || cooldownSeconds > 0}
              id="chat-lock-current-passcode"
              onChange={event => {
                setCurrentPasscode(event.target.value)
                setError(null)
              }}
              placeholder={c.passcodePlaceholder}
              type="password"
              value={currentPasscode}
            />
          </div>
          <div className="flex flex-col gap-1.5">
            <label className="text-xs font-medium text-(--ui-text-secondary)" htmlFor="chat-lock-new-passcode">
              {c.newPasscodeLabel}
            </label>
            <Input
              autoComplete="new-password"
              disabled={submitting || cooldownSeconds > 0}
              id="chat-lock-new-passcode"
              onChange={event => {
                setNextPasscode(event.target.value)
                setError(null)
              }}
              placeholder={c.newPasscodeLabel}
              type="password"
              value={nextPasscode}
            />
          </div>
          <div className="flex flex-col gap-1.5">
            <label className="text-xs font-medium text-(--ui-text-secondary)" htmlFor="chat-lock-confirm-new-passcode">
              {c.confirmPasscodeLabel}
            </label>
            <Input
              autoComplete="new-password"
              disabled={submitting || cooldownSeconds > 0}
              id="chat-lock-confirm-new-passcode"
              onChange={event => {
                setConfirmPasscode(event.target.value)
                setError(null)
              }}
              placeholder={c.confirmPasscodeLabel}
              type="password"
              value={confirmPasscode}
            />
          </div>
          {(cooldownSeconds > 0 || error) && (
            <p className="text-xs text-destructive" role="alert">
              {cooldownSeconds > 0 ? c.cooldownMessage(cooldownSeconds) : error}
            </p>
          )}
          <div className="flex items-center justify-between pt-1">
            <ResetTriggerOrNote hasRecoveryPassphrase={lockState.hasRecoveryPassphrase} />
            <div className="flex items-center gap-2">
              <Button disabled={submitting} onClick={closeChatLockDialog} type="button" variant="ghost">
                {t.common.cancel}
              </Button>
              <Button disabled={submitting || cooldownSeconds > 0} type="submit">
                {c.changeSubmit}
              </Button>
            </div>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  )
}

function RecoveryPassphraseDialog({ mode }: { mode: 'regenerate' | 'set' }) {
  const { t } = useI18n()
  const c = t.chatLock ?? enChatLock
  const lockState = useStore($chatLock)
  const cooldownSeconds = useCooldownSeconds(lockState.cooldownUntil)
  const [currentPasscode, setCurrentPasscode] = useState('')
  const [recovery, setRecovery] = useState('')
  const [confirmRecovery, setConfirmRecovery] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)

  const submit = async (event: FormEvent) => {
    event.preventDefault()

    if (submitting || cooldownSeconds > 0) {
      return
    }

    if (isBlank(recovery) || codePointLength(recovery) < MIN_RECOVERY_CHARS) {
      setError(c.recoveryTooShort)

      return
    }

    if (recovery !== confirmRecovery) {
      setError(c.recoveryMismatch)

      return
    }

    if (recovery.normalize('NFKC') === currentPasscode.normalize('NFKC')) {
      setError(c.recoveryMatchesPasscode)

      return
    }

    setSubmitting(true)
    setError(null)

    try {
      const res = await regenerateChatLockRecoveryPassphrase(currentPasscode, recovery)

      if (!res.ok) {
        setError(chatLockErrorText(res.error, cooldownRemainingSeconds(res.snapshot.cooldownUntil), t))

        return
      }

      notify({ durationMs: 2_000, kind: 'success', message: c.recoverySaved })
      closeChatLockDialog()
    } catch (err) {
      notifyError(err, c.actionFailed)
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <Dialog onOpenChange={open => !open && closeChatLockDialog()} open>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>{mode === 'set' ? c.setRecoveryTitle : c.regenerateRecoveryTitle}</DialogTitle>
          <DialogDescription>{mode === 'set' ? c.setRecoveryDesc : c.regenerateRecoveryDesc}</DialogDescription>
        </DialogHeader>
        <form className="flex flex-col gap-3" onSubmit={event => void submit(event)}>
          <div className="flex flex-col gap-1.5">
            <label className="text-xs font-medium text-(--ui-text-secondary)" htmlFor="chat-lock-recovery-passcode">
              {c.currentPasscodeLabel}
            </label>
            <Input
              autoComplete="current-password"
              autoFocus
              disabled={submitting || cooldownSeconds > 0}
              id="chat-lock-recovery-passcode"
              onChange={event => {
                setCurrentPasscode(event.target.value)
                setError(null)
              }}
              placeholder={c.passcodePlaceholder}
              type="password"
              value={currentPasscode}
            />
          </div>
          <div className="flex flex-col gap-1.5">
            <label className="text-xs font-medium text-(--ui-text-secondary)" htmlFor="chat-lock-recovery-input">
              {c.recoveryPassphraseLabel}
            </label>
            <Input
              autoComplete="new-password"
              disabled={submitting || cooldownSeconds > 0}
              id="chat-lock-recovery-input"
              onChange={event => {
                setRecovery(event.target.value)
                setError(null)
              }}
              placeholder={c.recoveryPassphrasePlaceholder}
              type="password"
              value={recovery}
            />
          </div>
          <div className="flex flex-col gap-1.5">
            <label className="text-xs font-medium text-(--ui-text-secondary)" htmlFor="chat-lock-recovery-confirm">
              {c.confirmRecoveryPassphraseLabel}
            </label>
            <Input
              autoComplete="new-password"
              disabled={submitting || cooldownSeconds > 0}
              id="chat-lock-recovery-confirm"
              onChange={event => {
                setConfirmRecovery(event.target.value)
                setError(null)
              }}
              placeholder={c.confirmRecoveryPassphraseLabel}
              type="password"
              value={confirmRecovery}
            />
          </div>
          {(cooldownSeconds > 0 || error) && (
            <p className="text-xs text-destructive" role="alert">
              {cooldownSeconds > 0 ? c.cooldownMessage(cooldownSeconds) : error}
            </p>
          )}
          <DialogFooter>
            <Button disabled={submitting} onClick={closeChatLockDialog} type="button" variant="ghost">
              {t.common.cancel}
            </Button>
            <Button disabled={submitting || cooldownSeconds > 0 || !currentPasscode} type="submit">
              {mode === 'set' ? c.setRecoveryPassphraseButton : c.regenerateRecoveryPassphraseButton}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}

function ResetWithRecoveryDialog() {
  const { t } = useI18n()
  const c = t.chatLock ?? enChatLock
  const lockState = useStore($chatLock)
  const cooldownSeconds = useCooldownSeconds(lockState.cooldownUntil)
  const [recovery, setRecovery] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)

  const submit = async (event: FormEvent) => {
    event.preventDefault()

    if (submitting || cooldownSeconds > 0 || !recovery) {
      return
    }

    setSubmitting(true)
    setError(null)

    try {
      const res = await resetChatLockPasscode(recovery)

      if (!res.ok) {
        setError(chatLockErrorText(res.error, cooldownRemainingSeconds(res.snapshot.cooldownUntil), t))
        setRecovery('')

        return
      }

      notify({ durationMs: 2_500, kind: 'success', message: c.resetDone })
      closeChatLockDialog()
    } catch (err) {
      notifyError(err, c.actionFailed)
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <Dialog onOpenChange={open => !open && closeChatLockDialog()} open>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>{c.resetTitle}</DialogTitle>
          <DialogDescription>{c.resetDesc}</DialogDescription>
        </DialogHeader>
        <form className="flex flex-col gap-3" onSubmit={event => void submit(event)}>
          <div className="flex flex-col gap-1.5">
            <label className="text-xs font-medium text-(--ui-text-secondary)" htmlFor="chat-lock-reset-recovery">
              {c.recoveryPassphraseLabel}
            </label>
            <Input
              autoComplete="current-password"
              autoFocus
              disabled={submitting || cooldownSeconds > 0 || !lockState.hasRecoveryPassphrase}
              id="chat-lock-reset-recovery"
              onChange={event => {
                setRecovery(event.target.value)
                setError(null)
              }}
              placeholder={c.recoveryPassphrasePlaceholder}
              type="password"
              value={recovery}
            />
          </div>
          {(cooldownSeconds > 0 || error) && (
            <p className="text-xs text-destructive" role="alert">
              {cooldownSeconds > 0 ? c.cooldownMessage(cooldownSeconds) : error}
            </p>
          )}
          <DialogFooter>
            <Button disabled={submitting} onClick={closeChatLockDialog} type="button" variant="ghost">
              {t.common.cancel}
            </Button>
            <Button
              disabled={submitting || cooldownSeconds > 0 || !recovery || !lockState.hasRecoveryPassphrase}
              type="submit"
              variant="destructive"
            >
              {c.resetConfirm}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}

function RemoveLockDialog({ sessionId }: { sessionId: string }) {
  const { t } = useI18n()
  const c = t.chatLock ?? enChatLock
  const lockState = useStore($chatLock)
  const cooldownSeconds = useCooldownSeconds(lockState.cooldownUntil)
  const [passcode, setPasscode] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)

  const submit = async (event: FormEvent) => {
    event.preventDefault()

    if (submitting || cooldownSeconds > 0 || !passcode) {
      return
    }

    setSubmitting(true)
    setError(null)

    try {
      const res = await removeChatSessionLock(sessionId, passcode)

      if (!res.ok) {
        setError(chatLockErrorText(res.error, cooldownRemainingSeconds(res.snapshot.cooldownUntil), t))
        setPasscode('')

        return
      }

      notify({ durationMs: 2_000, kind: 'success', message: c.lockRemoved })
      closeChatLockDialog()
    } catch (err) {
      notifyError(err, c.actionFailed)
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <Dialog onOpenChange={open => !open && closeChatLockDialog()} open>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>{c.removeLockTitle}</DialogTitle>
          <DialogDescription>{c.removeLockDesc}</DialogDescription>
        </DialogHeader>
        <form className="flex flex-col gap-3" onSubmit={event => void submit(event)}>
          <div className="flex flex-col gap-1.5">
            <label className="text-xs font-medium text-(--ui-text-secondary)" htmlFor="chat-lock-remove-passcode">
              {c.passcodeLabel}
            </label>
            <Input
              autoComplete="current-password"
              autoFocus
              disabled={submitting || cooldownSeconds > 0}
              id="chat-lock-remove-passcode"
              onChange={event => {
                setPasscode(event.target.value)
                setError(null)
              }}
              placeholder={c.passcodePlaceholder}
              type="password"
              value={passcode}
            />
          </div>
          {(cooldownSeconds > 0 || error) && (
            <p className="text-xs text-destructive" role="alert">
              {cooldownSeconds > 0 ? c.cooldownMessage(cooldownSeconds) : error}
            </p>
          )}
          <div className="flex items-center justify-between pt-1">
            <ResetTriggerOrNote hasRecoveryPassphrase={lockState.hasRecoveryPassphrase} />
            <div className="flex items-center gap-2">
              <Button disabled={submitting} onClick={closeChatLockDialog} type="button" variant="ghost">
                {t.common.cancel}
              </Button>
              <Button disabled={submitting || cooldownSeconds > 0 || !passcode} type="submit">
                {c.removeLockSubmit}
              </Button>
            </div>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  )
}

/** Mounted once at the shell root (beside ConfirmHost): keeps main-process lock
 *  state synced across windows, masks the OS window title when a locked chat is
 *  focused, and hosts the setup/change/recovery/reset/remove dialogs. */
export function ChatLockDialogsHost() {
  const dialog = useStore($chatLockDialog)
  const focusedSessionId = useStore($focusedStoredSessionId)
  const lockedHidden = useStore($lockedHiddenSessionIds)

  useEffect(() => {
    ensureChatLockSync()
  }, [])

  useEffect(() => {
    if (!hostHas('chatLock') || typeof document === 'undefined') {
      return
    }

    if (focusedSessionId && isSessionLockedHidden(focusedSessionId)) {
      if (document.title !== 'Hermes') {
        document.title = 'Hermes'
      }
    }
  }, [focusedSessionId, lockedHidden])

  if (!hostHas('chatLock') || !dialog) {
    return null
  }

  switch (dialog.kind) {
    case 'setup':
      return <SetupPasscodeDialog sessionId={dialog.sessionId} />
    case 'change':
      return <ChangePasscodeDialog />
    case 'recovery':
      return <RecoveryPassphraseDialog mode={dialog.mode} />
    case 'reset':
      return <ResetWithRecoveryDialog />
    case 'remove':
      return <RemoveLockDialog sessionId={dialog.sessionId} />
  }
}
