import { type ReactNode, useCallback, useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  preventCloseButtonAutoFocus
} from '@/components/ui/dialog'
import { writeClipboardText } from '@/lib/clipboard'
import { CloudRestError } from '@/lib/cloud-machines-client'
import { openExternalLink } from '@/lib/external-link'
import { CheckCircle2, Loader2 } from '@/lib/icons'
import { notify } from '@/store/notifications'

import type {
  CloudAccount,
  CloudMachinesBridge,
  CloudMachinesSnapshot,
  CloudSignInStart
} from '../../../electron/cloud-machines-types'

import { type CloudMachinesCopy, useCloudMachinesCopy } from './cloud-machines-copy'
import { accountTeamName } from './cloud-machines-state'

export type CloudSignInState =
  | { phase: 'closed' }
  | { phase: 'starting' }
  | { phase: 'pending'; start: CloudSignInStart }
  | { account: CloudAccount; phase: 'done' }
  | { phase: 'denied' }
  | { phase: 'expired' }
  | { code?: string; message: null | string; phase: 'error' }

/** The gateway's refusal of a sign-in beyond the open ones a person may have (signin.MAX_PENDING). */
const SIGN_IN_LIMIT = 'too_many_sign_ins'

type PollVerdict = 'denied' | 'done' | 'error' | 'expired' | 'pending'

/**
 * One Nous device-code sign-in at a time: the gateway starts it, shows a code and a link the
 * person approves in any browser, and this polls until it lands. On done the account's machines
 * are listed (the gateway saves them) and published. Closing the dialog cancels a pending flow.
 */
export function useCloudSignIn(bridge: CloudMachinesBridge, publish: (snapshot: CloudMachinesSnapshot) => void) {
  const [state, setState] = useState<CloudSignInState>({ phase: 'closed' })
  const generation = useRef(0)
  const flow = useRef<null | string>(null)

  const stop = useCallback(() => {
    generation.current += 1

    if (flow.current) {
      void bridge.cancelSignIn(flow.current).catch(() => undefined)
      flow.current = null
    }
  }, [bridge])

  useEffect(() => stop, [stop])

  const settle = useCallback(
    async (seq: number, verdict: PollVerdict, account: CloudAccount | undefined, message: null | string) => {
      flow.current = null

      if (verdict === 'done' && account) {
        publish(await bridge.refresh(account.id).catch(() => bridge.snapshot()))
      }

      if (seq !== generation.current) {
        return
      }

      const next: Record<Exclude<PollVerdict, 'pending'>, CloudSignInState> = {
        denied: { phase: 'denied' },
        done: account ? { account, phase: 'done' } : { message, phase: 'error' },
        error: { message, phase: 'error' },
        expired: { phase: 'expired' }
      }

      setState(next[verdict as Exclude<PollVerdict, 'pending'>])
    },
    [bridge, publish]
  )

  const poll = useCallback(
    (seq: number, start: CloudSignInStart, deadline: number) => {
      window.setTimeout(async () => {
        if (seq !== generation.current) {
          return
        }

        if (Date.now() > deadline) {
          await settle(seq, 'expired', undefined, null)

          return
        }

        const status = await bridge.pollSignIn(start.flowId).catch(() => ({ status: 'pending' as const }))

        if (seq !== generation.current) {
          return
        }

        if (status.status === 'pending') {
          poll(seq, start, deadline)
        } else {
          await settle(
            seq,
            status.status,
            'account' in status ? status.account : undefined,
            ('message' in status && status.message) || null
          )
        }
      }, start.interval * 1_000)
    },
    [bridge, settle]
  )

  const begin = useCallback(async () => {
    stop()
    const seq = generation.current
    setState({ phase: 'starting' })

    try {
      const start = await bridge.startSignIn()

      if (seq !== generation.current) {
        void bridge.cancelSignIn(start.flowId).catch(() => undefined)

        return
      }

      flow.current = start.flowId
      setState({ phase: 'pending', start })
      poll(seq, start, Date.now() + start.expiresIn * 1_000)
    } catch (error) {
      if (seq === generation.current) {
        setState({
          code: error instanceof CloudRestError ? error.code : undefined,
          message: error instanceof Error ? error.message : null,
          phase: 'error'
        })
      }
    }
  }, [bridge, poll, stop])

  const close = useCallback(() => {
    stop()
    setState({ phase: 'closed' })
  }, [stop])

  return { begin, close, state }
}

interface CloudSignInDialogProps {
  onClose: () => void
  onRetry: () => void
  state: CloudSignInState
}

interface ScreenProps {
  body?: string
  children?: ReactNode
  heading: string
  icon?: typeof CheckCircle2
}

function Screen({ body, children, heading, icon }: ScreenProps) {
  return (
    <>
      <DialogHeader>
        <DialogTitle icon={icon}>{heading}</DialogTitle>
        {body ? <DialogDescription>{body}</DialogDescription> : null}
      </DialogHeader>
      {children}
    </>
  )
}

function Spinner({ children }: { children: ReactNode }) {
  return (
    <span
      className="flex items-center gap-2 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)"
      role="status"
    >
      <Loader2 className="size-3 animate-spin" />
      {children}
    </span>
  )
}

function Actions({ children }: { children: ReactNode }) {
  return <div className="flex items-center justify-end gap-2">{children}</div>
}

function PendingScreen({
  copy,
  onClose,
  start
}: {
  copy: CloudMachinesCopy
  onClose: () => void
  start: CloudSignInStart
}) {
  const link = start.verificationUriComplete || start.verificationUri

  const copyCode = async () => {
    if (
      await writeClipboardText(start.userCode).then(
        () => true,
        () => false
      )
    ) {
      notify({ kind: 'success', message: start.userCode, title: copy.device.codeCopied })
    }
  }

  return (
    <Screen body={copy.device.desc} heading={copy.device.title}>
      <p className="font-mono text-xl tracking-[0.3em] text-foreground" data-slot="cloud-sign-in-code">
        {start.userCode}
      </p>
      <p className="truncate text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
        {start.verificationUri}
      </p>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Spinner>{copy.device.waiting}</Spinner>
        <div className="flex flex-wrap items-center gap-2">
          <Button onClick={onClose} size="sm" type="button" variant="ghost">
            {copy.device.cancel}
          </Button>
          <Button onClick={() => void copyCode()} size="sm" type="button" variant="text">
            {copy.device.copyCode}
          </Button>
          <Button onClick={() => openExternalLink(link)} size="sm" type="button">
            {copy.device.openPage}
          </Button>
        </div>
      </div>
    </Screen>
  )
}

type EndPhase = 'denied' | 'error' | 'expired'

const END_COPY: Record<EndPhase, (copy: CloudMachinesCopy) => { body: string; heading: string }> = {
  denied: copy => ({ body: copy.device.deniedDesc, heading: copy.device.deniedTitle }),
  error: copy => ({ body: copy.device.errorDesc, heading: copy.device.errorTitle }),
  expired: copy => ({ body: copy.device.expiredDesc, heading: copy.device.expiredTitle })
}

/** A failed start's own words: the localized limit for `too_many_sign_ins`, else the gateway's message. */
function endBody(state: CloudSignInState, copy: CloudMachinesCopy): null | string {
  if (state.phase !== 'error') {
    return null
  }

  return state.code === SIGN_IN_LIMIT ? copy.device.tooManyDesc : state.message
}

/** The Nous device-code sign-in: code, link, waiting, then done / declined / expired / failed. */
export function CloudSignInDialog({ onClose, onRetry, state }: CloudSignInDialogProps) {
  const copy = useCloudMachinesCopy()

  if (state.phase === 'closed') {
    return null
  }

  const ended = state.phase === 'denied' || state.phase === 'error' || state.phase === 'expired'
  const end = ended ? END_COPY[state.phase as EndPhase](copy) : null

  return (
    <Dialog onOpenChange={open => !open && onClose()} open>
      <DialogContent onOpenAutoFocus={preventCloseButtonAutoFocus}>
        {state.phase === 'starting' && (
          <Screen heading={copy.device.title}>
            <Spinner>{copy.device.starting}</Spinner>
          </Screen>
        )}
        {state.phase === 'pending' && <PendingScreen copy={copy} onClose={onClose} start={state.start} />}
        {state.phase === 'done' && (
          <Screen
            body={copy.device.doneDesc(accountTeamName(state.account))}
            heading={copy.device.doneTitle}
            icon={CheckCircle2}
          >
            <Actions>
              <Button onClick={onClose} type="button">
                {copy.device.done}
              </Button>
            </Actions>
          </Screen>
        )}
        {end && (
          <Screen body={endBody(state, copy) ?? end.body} heading={end.heading}>
            <Actions>
              <Button onClick={onClose} size="sm" type="button" variant="text">
                {copy.device.cancel}
              </Button>
              <Button onClick={onRetry} type="button">
                {copy.device.tryAgain}
              </Button>
            </Actions>
          </Screen>
        )}
      </DialogContent>
    </Dialog>
  )
}
