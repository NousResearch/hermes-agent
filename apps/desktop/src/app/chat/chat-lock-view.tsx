import { useStore } from '@nanostores/react'
import { type FormEvent, type ReactNode, useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { useI18n } from '@/i18n'
import { enChatLock } from '@/i18n/en_chat_lock'
import { Lock } from '@/lib/icons'
import {
  $chatLock,
  $chatLockFocusUnlockTick,
  isSessionLockConfigured,
  openRecoveryPassphraseDialog,
  openResetChatLockDialog,
  revealChatLockFile,
  unlockChatSession,
  useIsSessionLockedHidden
} from '@/store/chat-lock'
import { sessionMatchesStoredId } from '@/store/session'
import type { SessionInfo } from '@/types/hermes'

import { chatLockErrorText, useCooldownSeconds } from './chat-lock-dialogs'

export function useChatViewLockState(
  selectedSessionId: null | string,
  transcriptStoredSessionId: null | string,
  routedSessionId: null | string,
  sessions: readonly SessionInfo[]
): { lineageRootId: string | null; locked: boolean; sessionId: string | null } {
  const sessionId = selectedSessionId || transcriptStoredSessionId || routedSessionId || null
  const row = sessionId ? sessions.find(candidate => sessionMatchesStoredId(candidate, sessionId)) : undefined
  const lineageRootId = row?._lineage_root_id ?? null
  const locked = useIsSessionLockedHidden(sessionId, lineageRootId)

  return { lineageRootId, locked, sessionId }
}

function LegacyRecoveryPromptBar() {
  const { t } = useI18n()
  const c = t.chatLock ?? enChatLock

  return (
    <div
      className="flex items-center justify-between gap-3 border-b border-(--ui-stroke-tertiary) bg-(--ui-bg-quinary) px-4 py-1.5 text-xs text-(--ui-text-secondary)"
      data-slot="chat-lock-recovery-banner"
    >
      <span>{c.noRecoveryPassphraseSet}</span>
      <Button onClick={() => openRecoveryPassphraseDialog('set')} size="sm" type="button" variant="secondary">
        {c.setRecoveryPassphraseButton}
      </Button>
    </div>
  )
}

export function ChatLockGate({
  lock,
  renderUnlocked
}: {
  lock: { lineageRootId: string | null; locked: boolean; sessionId: string | null }
  renderUnlocked: () => ReactNode
}) {
  const lockState = useStore($chatLock)

  if (lock.locked && lock.sessionId) {
    return <LockedChatSurface lineageRootId={lock.lineageRootId} sessionId={lock.sessionId} />
  }

  const showLegacyRecoveryOffer =
    Boolean(lock.sessionId) &&
    lockState.hasPasscode &&
    !lockState.hasRecoveryPassphrase &&
    isSessionLockConfigured(lock.sessionId, lock.lineageRootId)

  return (
    <>
      {showLegacyRecoveryOffer && <LegacyRecoveryPromptBar />}
      {renderUnlocked()}
    </>
  )
}

interface LockedChatSurfaceProps {
  lineageRootId?: string | null
  sessionId: string
}

const PLACEHOLDER_LINES = [
  { align: 'end', widths: ['w-44', 'w-28'] },
  { align: 'start', widths: ['w-64', 'w-56', 'w-36'] },
  { align: 'end', widths: ['w-48'] },
  { align: 'start', widths: ['w-60', 'w-44'] }
] as const

/**
 * Shown in place of `<ChatRuntimeBoundary>`, `<Thread>`, and `<ChatBar>` while a
 * session is locked. Never mounts or renders the real transcript DOM — only
 * inert decorative placeholder bars and a passcode unlock surface.
 */
export function LockedChatSurface({ lineageRootId, sessionId }: LockedChatSurfaceProps) {
  const { t } = useI18n()
  const c = t.chatLock ?? enChatLock
  const lockState = useStore($chatLock)
  const focusTick = useStore($chatLockFocusUnlockTick)
  const cooldownSeconds = useCooldownSeconds(lockState.cooldownUntil)
  const [passcode, setPasscode] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)
  const unreadable = lockState.stateError === 'unreadable'

  useEffect(() => {
    setPasscode('')
    setError(null)
    inputRef.current?.focus()
  }, [sessionId])

  useEffect(() => {
    if (focusTick > 0) {
      inputRef.current?.focus()
    }
  }, [focusTick])

  const submit = async (event: FormEvent) => {
    event.preventDefault()

    if (unreadable || submitting || cooldownSeconds > 0 || !passcode) {
      return
    }

    setSubmitting(true)
    setError(null)

    try {
      const result = await unlockChatSession(sessionId, passcode, lineageRootId)

      if (!result.ok) {
        const nextCooldown = result.snapshot.cooldownUntil
          ? Math.max(0, Math.ceil((result.snapshot.cooldownUntil - Date.now()) / 1000))
          : 0
        setError(chatLockErrorText(result.error, nextCooldown, t))
        setPasscode('')
        inputRef.current?.focus()
      }
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div
      className="relative flex min-h-0 flex-1 items-center justify-center overflow-hidden bg-(--ui-chat-surface-background) px-6 py-8"
      data-slot="locked-chat-surface"
      data-testid="locked-chat-surface"
    >
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 mx-auto flex max-w-2xl flex-col justify-center gap-6 px-8 opacity-35 select-none"
      >
        {PLACEHOLDER_LINES.map((group, groupIndex) => (
          <div
            className={group.align === 'end' ? 'flex flex-col items-end gap-2' : 'flex flex-col items-start gap-2'}
            key={groupIndex}
          >
            {group.widths.map((widthClass, lineIndex) => (
              <div className={`h-3 rounded-full bg-(--ui-bg-quaternary) ${widthClass}`} key={lineIndex} />
            ))}
          </div>
        ))}
      </div>

      <form
        className="relative z-10 flex w-full max-w-sm flex-col gap-4 rounded-xl border border-(--stroke-nous) bg-(--ui-chat-surface-background) p-6 shadow-nous"
        onSubmit={event => void submit(event)}
      >
        <div className="flex flex-col items-center gap-2 text-center">
          <div className="flex size-10 items-center justify-center rounded-full bg-(--ui-bg-quaternary) text-(--ui-text-secondary)">
            <Lock aria-hidden className="size-5" />
          </div>
          <h2 className="text-base font-medium text-(--ui-text-primary)">
            {unreadable ? c.stateUnreadableTitle : c.lockedViewTitle}
          </h2>
          <p className="text-xs text-(--ui-text-tertiary)">
            {unreadable ? c.stateUnreadableDesc : c.lockedViewDesc}
          </p>
          {unreadable && lockState.lockFilePath ? (
            <p
              className="max-w-full text-[0.6875rem] break-all text-(--ui-text-quaternary)"
              data-slot="chat-lock-file-path"
            >
              {c.lockFilePath(lockState.lockFilePath)}
            </p>
          ) : null}
        </div>

        {!unreadable && (
          <>
            <div className="flex flex-col gap-1.5">
              <label className="sr-only" htmlFor="chat-lock-unlock-input">
                {c.passcodeLabel}
              </label>
              <Input
                autoComplete="current-password"
                autoFocus
                disabled={submitting || cooldownSeconds > 0}
                id="chat-lock-unlock-input"
                onChange={event => {
                  setPasscode(event.target.value)
                  setError(null)
                }}
                placeholder={c.passcodePlaceholder}
                ref={inputRef}
                type="password"
                value={passcode}
              />
              {(cooldownSeconds > 0 || error) && (
                <p className="text-xs text-destructive" role="alert">
                  {cooldownSeconds > 0 ? c.cooldownMessage(cooldownSeconds) : error}
                </p>
              )}
            </div>

            <Button disabled={submitting || cooldownSeconds > 0 || !passcode} type="submit">
              {c.unlockSubmit}
            </Button>

            <div className="flex justify-center">
              {lockState.hasRecoveryPassphrase ? (
                <Button onClick={openResetChatLockDialog} size="sm" type="button" variant="text">
                  {c.resetWithRecovery}
                </Button>
              ) : (
                <span className="text-xs text-(--ui-text-tertiary)">{c.noRecoveryPassphraseSet}</span>
              )}
            </div>
          </>
        )}

        {unreadable && lockState.lockFilePath ? (
          <Button onClick={() => void revealChatLockFile()} size="sm" type="button" variant="secondary">
            {c.openLockFileFolder}
          </Button>
        ) : null}
      </form>
    </div>
  )
}
