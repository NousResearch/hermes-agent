import { type RefObject, useCallback, useEffect, useId, useRef, useState } from 'react'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { revealTreePane } from '@/components/pane-shell/tree/store'
import { Button } from '@/components/ui/button'
import { DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { useI18n } from '@/i18n'
import { AlertTriangle } from '@/lib/icons'
import { noteHeldByPage } from '@/lib/preview-leave'
import { userTouchedLast } from '@/lib/preview-touch'
import { PREVIEW_TILE_PREFIX } from '@/store/preview-explicit'
import { askPageBeforeClose } from '@/store/preview-page-close'

import { guestId, type OffscreenGuest } from './preview-guest-offscreen'
import { focusOnOpen, PageQuestion } from './preview-page-question'
import { USER_INPUT_CHANNEL } from './preview-visits'

/** One thing that takes the page away, to be done again if the user says Leave. */
interface LeaveAction {
  /** Where `open` goes. */
  address?: string
  kind: 'back' | 'close' | 'forward' | 'open' | 'reload'
  run: () => void
}

type LeavingGuest = HTMLElement & OffscreenGuest & { loadURL?: (url: string) => Promise<void> }

/** A page that does not answer whether it may close is closed. */
const CLOSE_ANSWER_MS = 1_500

interface PreviewLeaveOptions {
  onClose?: () => void
  /** The page stays: show its own address again. */
  onStay: () => void
  open: (url: string) => void
  reload: () => void
  /** False when there is nowhere to go. */
  step: (kind: 'back' | 'forward') => boolean
  tabId?: string
  webviewRef: RefObject<LeavingGuest | null>
}

/**
 * A page that asks to stay (`beforeunload`). It has already stayed when this
 * hears of it; the question decides whether the same action is done again.
 * Back, forward and reload start here; `expect` names any other action the pane is
 * about to start, `watch` follows a new guest.
 */
export function usePreviewLeave(options: PreviewLeaveOptions) {
  const { tabId, webviewRef } = options
  const visible = usePaneVisible()
  const [asked, setAsked] = useState<LeaveAction | null>(null)
  const expected = useRef<LeaveAction | null>(null)
  const latest = useRef({ ...options, visible })
  latest.current = { ...options, visible }
  // The page can only object after real input in it.
  const used = useRef(false)
  const closing = useRef<null | { byAgent: boolean; timer: number }>(null)
  const mayClose = useRef(false)

  const expect = useCallback((action: LeaveAction) => {
    expected.current = action
  }, [])

  const reload = useCallback(() => {
    expect({ kind: 'reload', run: reload })
    latest.current.reload()
  }, [expect])

  const move = useCallback(
    (kind: 'back' | 'forward') => {
      const moved = latest.current.step(kind)

      if (moved) {
        expect({ kind, run: () => void move(kind) })
      }

      return moved
    },
    [expect]
  )

  const goBack = useCallback(() => move('back'), [move])
  const goForward = useCallback(() => move('forward'), [move])

  const close = useCallback(() => {
    window.clearTimeout(closing.current?.timer)
    closing.current = null
    mayClose.current = true
    latest.current.onClose?.()
  }, [])

  useEffect(
    () =>
      window.hermesDesktop?.onPreviewLeave?.(({ command, link, webContentsId }) => {
        if (guestId(webviewRef.current) !== webContentsId) {
          return
        }

        const { onStay, open } = latest.current
        const own = expected.current

        // A gesture or a link in the page itself; the pane did not start it.
        const gesture: LeaveAction | undefined = command && {
          kind: command,
          run: { back: goBack, forward: goForward, reload }[command]
        }

        const followed: LeaveAction | null = link ? { address: link, kind: 'open', run: () => open(link) } : null
        const action = own ?? gesture ?? followed
        const closes = closing.current

        window.clearTimeout(closes?.timer)
        closing.current = null
        expected.current = null
        onStay()

        if (tabId && (closes?.byAgent ?? !userTouchedLast(tabId))) {
          noteHeldByPage(tabId)
        }

        // The user can close a tab that is not in front: bring its question there.
        if (closes && !closes.byAgent && !latest.current.visible) {
          revealTreePane(`${PREVIEW_TILE_PREFIX}:${tabId}`)
        } else if (!latest.current.visible) {
          return
        }

        // A page cannot swap the open question for one of its own.
        setAsked(current => (own || command ? action : (current ?? action)))
      }),
    [goBack, goForward, reload, tabId, webviewRef]
  )

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    if (!tabId) {
      return
    }

    return askPageBeforeClose(tabId, byAgent => {
      const webview = webviewRef.current

      if (mayClose.current || !used.current || !webview?.loadURL || guestId(webview) === null) {
        return false
      }

      if (!closing.current) {
        // Asking a page to close destroys it whatever it answers. Asking it to go to a blank page does not.
        closing.current = { byAgent, timer: window.setTimeout(close, CLOSE_ANSWER_MS) }
        expected.current = { kind: 'close', run: close }
        void webview.loadURL('about:blank').catch(() => undefined)
      }

      return true
    })
  }, [close, tabId, webviewRef])

  /** Returns the stop for the guest's removal. */
  const watch = useCallback(
    (webview: LeavingGuest) => {
      const lifetime = new AbortController()
      const { signal } = lifetime

      used.current = false
      webview.addEventListener(
        'ipc-message',
        event => {
          used.current ||= (event as Event & { channel?: string }).channel === USER_INPUT_CHANNEL
        },
        { signal }
      )
      webview.addEventListener(
        'did-start-navigation',
        event => {
          const { isInPlace, isMainFrame } = event as Event & { isInPlace?: boolean; isMainFrame?: boolean }

          if (isMainFrame && !isInPlace) {
            expected.current = null

            if (closing.current) {
              close()
            }
          }
        },
        { signal }
      )
      webview.addEventListener('did-navigate-in-page', () => (expected.current = null), { signal })
      webview.addEventListener(
        'did-navigate',
        () => {
          used.current = false
          setAsked(null)
        },
        { signal }
      )

      return () => {
        lifetime.abort()
        window.clearTimeout(closing.current?.timer)
        closing.current = null
      }
    },
    [close]
  )

  const answer = async (leave: boolean) => {
    const id = guestId(webviewRef.current)
    setAsked(null)

    if (leave && asked) {
      if (asked.kind !== 'close' && id !== null) {
        await window.hermesDesktop?.allowPreviewLeave?.(id)
      }

      asked.run()
    }
  }

  return { answer, asked, expect, goBack, goForward, reload, watch }
}

/** Leave or stay. It opens on Stay, so a stray Enter loses nothing. */
export function PreviewLeave({ answer, asked }: Pick<ReturnType<typeof usePreviewLeave>, 'answer' | 'asked'>) {
  const { t } = useI18n()
  const copy = t.preview.web
  const id = useId()

  if (!asked) {
    return null
  }

  const { address = '', kind } = asked

  return (
    <PageQuestion onCancel={() => void answer(false)} slot="preview-leave">
      <form
        aria-describedby={`${id}-body`}
        aria-labelledby={`${id}-title`}
        className="grid gap-4"
        onSubmit={event => {
          event.preventDefault()
          void answer(true)
        }}
        ref={focusOnOpen}
      >
        <DialogHeader>
          <DialogTitle icon={AlertTriangle} id={`${id}-title`}>
            {copy.leaveTitle}
          </DialogTitle>
          <DialogDescription className="break-words" id={`${id}-body`}>
            {kind === 'open' ? copy.leaveAsk.open(address) : copy.leaveAsk[kind]}
          </DialogDescription>
        </DialogHeader>
        <DialogFooter>
          <Button onClick={() => void answer(false)} type="button" variant="ghost">
            {copy.leaveStay}
          </Button>
          <Button type="submit" variant="destructive">
            {copy.leaveConfirm}
          </Button>
        </DialogFooter>
      </form>
    </PageQuestion>
  )
}
