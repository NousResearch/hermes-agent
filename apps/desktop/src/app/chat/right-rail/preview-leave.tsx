import { type RefObject, useCallback, useEffect, useId, useRef, useState } from 'react'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { revealTreePane } from '@/components/pane-shell/tree/store'
import { Button } from '@/components/ui/button'
import { DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { useI18n } from '@/i18n'
import { AlertTriangle } from '@/lib/icons'
import { noteHeldByPage } from '@/lib/preview-leave'
import { originalPageUrl } from '@/lib/preview-origin'
import { userTouchedLast, watchAgentTouch } from '@/lib/preview-touch'
import { notify } from '@/store/notifications'
import { $previewTabs } from '@/store/preview'
import { PREVIEW_TILE_PREFIX } from '@/store/preview-explicit'
import { askPageBeforeClose, type PendingClose } from '@/store/preview-page-close'

import type { LeaveKind, PreviewNavigationNotice } from '../../../../electron/preview-guest-leave'

import { guestId, type OffscreenGuest } from './preview-guest-offscreen'
import { focusOnOpen, PageQuestion } from './preview-page-question'
import { USER_INPUT_CHANNEL } from './preview-visits'

/** One thing that takes the page away, to be done again if the user says Leave. */
interface LeaveAction {
  /** Where `open` goes, as the address bar shows it. */
  address?: string
  kind: LeaveKind
  /** Does it again as the answer to `question`. */
  run: (question: number) => void
}

type LeavingGuest = HTMLElement & OffscreenGuest & { loadURL?: (url: string) => Promise<void> }

/** A page that does not answer whether it may close is closed. */
const CLOSE_ANSWER_MS = 1_500

interface PreviewLeaveOptions {
  onClose?: () => void
  /** The page stays: show its own address again. */
  onStay: () => void
  reload: () => void
  /** False when there is nowhere to go. */
  step: (kind: 'back' | 'forward') => boolean
  tabId?: string
  webviewRef: RefObject<LeavingGuest | null>
}

/**
 * A page that asks to stay (`beforeunload`). It has already stayed when this
 * hears of it; the question decides whether the same action is done again.
 * Everything that sends the page away starts here, so main knows what it was
 * (electron/preview-guest-leave.ts); `watch` follows a new guest.
 */
export function usePreviewLeave(options: PreviewLeaveOptions) {
  const { tabId, webviewRef } = options
  const visible = usePaneVisible()
  const { t } = useI18n()
  const [asked, setAsked] = useState<(LeaveAction & { question: number }) | null>(null)
  const expected = useRef<LeaveAction | null>(null)
  const latest = useRef({ ...options, gone: t.preview.web.leaveGone, visible })
  latest.current = { ...options, gone: t.preview.web.leaveGone, visible }
  // The page can only object after real input in it.
  const used = useRef(false)
  const closing = useRef<null | { asked: PendingClose[]; byAgent: boolean; timer: number }>(null)
  const mayClose = useRef(false)

  const announce = useCallback(
    (notice: PreviewNavigationNotice) => {
      // The user or the agent does something newer; Leave must not send the page to the older one.
      setAsked(null)
      const id = guestId(webviewRef.current)

      if (id !== null) {
        window.hermesDesktop?.announcePreviewNavigation?.(id, notice)
      }
    },
    [webviewRef]
  )

  const reload = useCallback(
    (question?: number) => {
      expected.current = { kind: 'reload', run: reload }
      announce({ kind: 'reload', question })
      latest.current.reload()
    },
    [announce]
  )

  const reloadByUser = useCallback(() => reload(), [reload])

  /** Load `url`, shown as `address`: `load` does it. */
  const open = useCallback(
    (address: string, url: string, load: () => void, question?: number) => {
      expected.current = { address, kind: 'open', run: answered => open(address, url, load, answered) }
      announce({ kind: 'open', question, url })
      load()
    },
    [announce]
  )

  const move = useCallback(
    (kind: 'back' | 'forward') => {
      announce({ kind })

      return latest.current.step(kind)
    },
    [announce]
  )

  const goBack = useCallback(() => move('back'), [move])
  const goForward = useCallback(() => move('forward'), [move])

  const close = useCallback(() => {
    const closes = closing.current
    window.clearTimeout(closes?.timer)
    closing.current = null
    mayClose.current = true

    // The user's close is the tab's own; an agent's, or one whose profile has left the view, ends as it began.
    if (!closes?.byAgent && $previewTabs.get().some(tab => tab.id === tabId)) {
      latest.current.onClose?.()
    }

    closes?.asked.forEach(({ settle }) => settle(true))
  }, [tabId])

  // An action by the agent can never use a Leave that the user gave.
  useEffect(() => (tabId ? watchAgentTouch(tabId, () => announce({ kind: 'none' })) : undefined), [announce, tabId])

  useEffect(
    () =>
      window.hermesDesktop?.onPreviewLeave?.(({ command, link, question, webContentsId }) => {
        const webview = webviewRef.current

        if (!webview || guestId(webview) !== webContentsId) {
          return
        }

        const followLink = (url: string): LeaveAction => ({
          address: originalPageUrl(url),
          kind: 'open',
          run: answered =>
            open(originalPageUrl(url), url, () => void webview.loadURL?.(url).catch(() => undefined), answered)
        })

        // Main knows which entry the user meant; one step from here may be another by now.
        const repeatStep = (kind: 'back' | 'forward'): LeaveAction => ({
          kind,
          run: async answered => {
            if ((await window.hermesDesktop?.repeatPreviewStep?.(webContentsId, answered)) === false) {
              notify({ kind: 'info', message: latest.current.gone })
            }
          }
        })

        const own = expected.current?.kind === command ? expected.current : null
        const isStep = command === 'back' || command === 'forward'
        const gesture = isStep ? repeatStep(command) : command === 'reload' ? { kind: command, run: reload } : null
        const action = own ?? gesture ?? (link ? followLink(link) : null)
        const closes = closing.current

        window.clearTimeout(closes?.timer)
        closing.current = null
        expected.current = null
        latest.current.onStay()

        closes?.asked.forEach(({ settle }) => settle(false))

        if (tabId && !closes && !userTouchedLast(tabId)) {
          noteHeldByPage(tabId)
        }

        // The user can close a tab that is not in front: bring its question there.
        if (closes && !closes.byAgent && !latest.current.visible) {
          revealTreePane(`${PREVIEW_TILE_PREFIX}:${tabId}`)
        } else if (!latest.current.visible) {
          return
        }

        // A page cannot swap the open question for one of its own.
        setAsked(current => (current && !command ? current : action && { ...action, question }))
      }),
    [open, reload, tabId, webviewRef]
  )

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    if (!tabId) {
      return
    }

    return askPageBeforeClose(tabId, pending => {
      const webview = webviewRef.current

      if (mayClose.current || !used.current || !webview?.loadURL || guestId(webview) === null) {
        return false
      }

      if (closing.current) {
        closing.current.asked.push(pending)
        closing.current.byAgent &&= pending.byAgent
      } else {
        // Asking a page to close destroys it whatever it answers. Asking it to go to a blank page does not.
        const timer = window.setTimeout(close, CLOSE_ANSWER_MS)
        closing.current = { asked: [pending], byAgent: pending.byAgent, timer }
        expected.current = { kind: 'close', run: close }
        announce({ kind: 'close' })
        void webview.loadURL('about:blank').catch(() => undefined)
      }

      return true
    })
  }, [announce, close, tabId, webviewRef])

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
      webview.addEventListener(
        'did-navigate',
        () => {
          // Another page is on screen: the question was not about this one.
          used.current = false
          setAsked(null)
        },
        { signal }
      )

      return () => {
        lifetime.abort()

        // The page is gone, so nothing is left to object.
        if (closing.current) {
          close()
        }
      }
    },
    [close]
  )

  const answer = (leave: boolean) => {
    setAsked(null)

    if (leave) {
      asked?.run(asked.question)
    }
  }

  return { answer, asked, goBack, goForward, open, reload: reloadByUser, watch }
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
    <PageQuestion onCancel={() => answer(false)} slot="preview-leave">
      <form
        aria-describedby={`${id}-body`}
        aria-labelledby={`${id}-title`}
        className="grid gap-4"
        onSubmit={event => {
          event.preventDefault()
          answer(true)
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
          <Button onClick={() => answer(false)} type="button" variant="ghost">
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
