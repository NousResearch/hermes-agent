'use client'

import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useMemo, useState } from 'react'

import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { openExternalLink } from '@/lib/external-open'
import { triggerHaptic } from '@/lib/haptics'
import { ExternalLink, Loader2, Monitor, ShieldLock } from '@/lib/icons'
import {
  type BrowserHandoffRequest,
  clearBrowserHandoffRequest,
  sessionBrowserHandoffRequest
} from '@/store/prompts'
import { forgetServerRequest, respondToServerRequest } from '@/store/server-requests'

interface CompletedHandoffChip {
  handoffId: string
  site: string
  takeoverUrl: string
}

/**
 * 3-state "Computer" browser human-handoff surface for Hermes Desktop & Webapp,
 * built on the Portal Design System (flat over boxed, token hairlines, sharp 2px/3px/8px radii):
 *  1. Action needed dialog — states what the agent needs, plain security footnote, "I'm done" + "Take over".
 *  2. Live takeover dialog — embeds `/api/browser-handoff/{token}?embed=1` (live CDP tab + phone keyboard + blind secret fill).
 *  3. Done receipt bar — collapses to "Computer · DONE · Open computer" reopening a strictly sandboxed read-only snapshot.
 */
export function BrowserHandoffDialog({ sessionId }: { sessionId: string | null }) {
  const $request = useMemo(() => sessionBrowserHandoffRequest(sessionId), [sessionId])
  const request = useStore($request)
  const [takingOver, setTakingOver] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [completedChip, setCompletedChip] = useState<CompletedHandoffChip | null>(null)
  const [viewingDone, setViewingDone] = useState(false)

  const activeRequestId = request?.requestId ?? null

  useEffect(() => {
    setTakingOver(false)
    setSubmitting(false)
    if (activeRequestId) {
      setViewingDone(false)
    }
  }, [activeRequestId])

  const settle = useCallback(
    async (req: BrowserHandoffRequest, outcome: 'done' | 'cancel') => {
      setSubmitting(true)
      try {
        if (!respondToServerRequest(req.requestId, { value: outcome })) {
          forgetServerRequest(req.requestId)
        }
        triggerHaptic('submit')
        if (outcome === 'done') {
          setCompletedChip({
            handoffId: req.handoffId,
            site: req.site,
            takeoverUrl: req.takeoverUrl
          })
        }
        clearBrowserHandoffRequest(req.sessionId, req.requestId)
      } finally {
        setSubmitting(false)
        setTakingOver(false)
      }
    },
    []
  )

  // State 3: Compact Portal-styled "Computer · DONE · Open computer" receipt bar.
  if (!request) {
    if (!completedChip) {
      return null
    }
    return (
      <>
        <div
          className="fixed bottom-20 right-4 z-40 flex items-center gap-2.5 rounded-[8px] border border-border bg-card px-3 py-2 text-xs shadow-lg"
          data-slot="browser-handoff-done-card"
        >
          <Monitor className="size-3.5 shrink-0 text-foreground" />
          <span className="font-medium text-foreground">Computer</span>
          <span className="rounded-[2px] bg-primary/15 px-1.5 py-0.5 font-mono text-[10px] font-medium uppercase tracking-[0.04em] text-primary">
            Done
          </span>
          <span className="max-w-[150px] truncate font-mono text-[11px] text-muted-foreground">
            {completedChip.site}
          </span>
          <Button onClick={() => setViewingDone(true)} size="sm" type="button" variant="outline">
            Open computer
          </Button>
          <Button
            aria-label="Dismiss"
            onClick={() => setCompletedChip(null)}
            size="sm"
            type="button"
            variant="ghost"
          >
            ✕
          </Button>
        </div>

        {viewingDone && (
          <Dialog onOpenChange={open => !open && setViewingDone(false)} open>
            <DialogContent className="flex max-h-[86vh] max-w-3xl flex-col overflow-hidden p-0" showCloseButton>
              <DialogHeader className="shrink-0 border-b border-border px-4 py-3">
                <DialogTitle icon={Monitor}>
                  <span className="inline-flex items-center gap-2">
                    <span>Computer</span>
                    <span className="rounded-[2px] bg-muted px-1.5 py-0.5 font-mono text-[10px] font-medium uppercase tracking-[0.04em] text-muted-foreground">
                      Done · Read-only
                    </span>
                  </span>
                </DialogTitle>
                <DialogDescription>
                  <span className="font-mono text-xs">{completedChip.site}</span>
                </DialogDescription>
              </DialogHeader>
              <iframe
                className="h-[68vh] min-h-[420px] w-full flex-1 border-0 bg-background"
                sandbox=""
                src={completedChip.takeoverUrl}
                title={`Completed browser handoff for ${completedChip.site}`}
              />
            </DialogContent>
          </Dialog>
        )}
      </>
    )
  }

  // State 2: Live embedded takeover + model-blind secret fill sheet.
  if (takingOver) {
    return (
      <Dialog onOpenChange={open => !open && setTakingOver(false)} open>
        <DialogContent className="flex max-h-[88vh] max-w-5xl flex-col overflow-hidden p-0" showCloseButton={false}>
          <div className="flex shrink-0 items-center justify-between gap-3 border-b border-border px-4 py-2.5">
            <div className="flex min-w-0 items-center gap-2.5">
              <Monitor className="size-4 shrink-0 text-foreground" />
              <span className="text-sm font-medium text-foreground">Computer</span>
              <span className="rounded-[2px] bg-primary/15 px-1.5 py-0.5 font-mono text-[10px] font-medium uppercase tracking-[0.04em] text-primary">
                Live
              </span>
              <span className="truncate font-mono text-xs text-muted-foreground">{request.site}</span>
            </div>
            <div className="flex shrink-0 items-center gap-2">
              <Button
                onClick={() => openExternalLink(request.takeoverUrl)}
                size="sm"
                type="button"
                variant="ghost"
              >
                <ExternalLink className="mr-1.5 size-3.5" />
                Pop out
              </Button>
              <Button
                disabled={submitting}
                onClick={() => void settle(request, 'done')}
                size="sm"
                type="button"
              >
                {submitting ? <Loader2 className="size-3.5 animate-spin" /> : "I'm done"}
              </Button>
            </div>
          </div>
          <iframe
            className="h-[70vh] min-h-[480px] w-full flex-1 border-0 bg-background"
            sandbox="allow-scripts allow-forms allow-same-origin"
            src={`${request.takeoverUrl}${request.takeoverUrl.includes('?') ? '&' : '?'}embed=1`}
            title={`Take over browser for ${request.site}`}
          />
        </DialogContent>
      </Dialog>
    )
  }

  // State 1: Flat Portal-styled "Computer — Action needed" dialog (matches VaultCodeDialog).
  return (
    <Dialog onOpenChange={open => !open && !submitting && void settle(request, 'cancel')} open>
      <DialogContent data-slot="browser-handoff-card" showCloseButton={false}>
        <DialogHeader>
          <DialogTitle icon={ShieldLock}>
            <span className="inline-flex items-center gap-2">
              <span>Computer</span>
              <span className="rounded-[2px] bg-primary/15 px-1.5 py-0.5 font-mono text-[10px] font-medium uppercase tracking-[0.04em] text-primary">
                Action needed
              </span>
            </span>
          </DialogTitle>
          <DialogDescription>
            <span className="font-mono text-xs">{request.site}</span>
          </DialogDescription>
        </DialogHeader>

        <div className="grid gap-3 text-sm">
          <p className="leading-relaxed text-foreground">{request.reason}</p>
          <p className="border-t border-border/70 pt-2.5 text-xs leading-relaxed text-muted-foreground">
            {request.securityNote ||
              "You will sign in or act inside the agent's browser session. Some sites may show a new-device alert. Passwords, codes, and cards typed here never enter chat history or model context."}
          </p>
        </div>

        <DialogFooter>
          <Button
            disabled={submitting}
            onClick={() => void settle(request, 'done')}
            type="button"
            variant="ghost"
          >
            {submitting ? <Loader2 className="size-3.5 animate-spin" /> : "I'm done"}
          </Button>
          <Button disabled={submitting} onClick={() => setTakingOver(true)} type="button">
            Take over
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
