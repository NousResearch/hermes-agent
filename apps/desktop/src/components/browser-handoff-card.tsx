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
 * 3-state "Computer" browser human-handoff surface for Hermes Desktop & Mobile Webapp:
 *  1. Action needed card — explains what the agent needs, displays security notice, offers "Take over" + "I'm done".
 *  2. Live interactive sheet — embeds `/api/browser-handoff/{token}` (live CDP browser + native phone keyboard + blind secret fill).
 *  3. Done — collapses to a compact "Computer · Done · Open computer" chip so the user can reopen read-only state.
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

  // State 3: Compact "Computer · Done · Open computer" receipt pill after control returns.
  if (!request) {
    if (!completedChip) {
      return null
    }
    return (
      <>
        <div
          className="fixed bottom-20 right-4 z-40 flex items-center gap-2.5 rounded-xl border border-border/80 bg-card/95 px-3.5 py-2 text-xs shadow-lg backdrop-blur"
          data-slot="browser-handoff-done-card"
        >
          <Monitor className="size-3.5 text-emerald-500" />
          <span className="font-semibold">Computer</span>
          <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 font-medium text-emerald-400">Done</span>
          <span className="max-w-[140px] truncate text-muted-foreground">{completedChip.site}</span>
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
            <DialogContent className="max-w-3xl p-0 overflow-hidden" showCloseButton>
              <DialogHeader className="px-4 pt-4 pb-2">
                <DialogTitle icon={Monitor}>Computer · Done ({completedChip.site})</DialogTitle>
              </DialogHeader>
              <iframe
                className="h-[70vh] w-full border-0 bg-background"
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
          <div className="flex shrink-0 items-center justify-between gap-2 border-b border-border px-4 py-2.5">
            <div className="flex min-w-0 items-center gap-2">
              <Monitor className="size-4 shrink-0 text-emerald-500" />
              <span className="font-semibold text-sm">Computer</span>
              <span className="truncate rounded-md bg-muted px-2 py-0.5 font-mono text-xs text-muted-foreground">
                {request.site}
              </span>
            </div>
            <div className="flex shrink-0 items-center gap-2">
              <Button
                onClick={() => window.open(request.takeoverUrl, '_blank', 'noopener,noreferrer')}
                size="sm"
                type="button"
                variant="outline"
              >
                <ExternalLink className="mr-1 size-3.5" />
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

  // State 1: "Computer — Action needed" card (mirrors Grok Bot reference screenshot 1).
  return (
    <Dialog onOpenChange={open => !open && !submitting && void settle(request, 'cancel')} open>
      <DialogContent data-slot="browser-handoff-card" showCloseButton={false}>
        <DialogHeader>
          <DialogTitle icon={ShieldLock}>
            <span className="inline-flex items-center gap-2">
              <span>Computer</span>
              <span className="rounded-full bg-amber-500/15 px-2 py-0.5 text-xs font-medium text-amber-400">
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
          <div className="rounded-lg border border-border/70 bg-muted/40 px-3 py-2 text-xs leading-relaxed text-muted-foreground">
            {request.securityNote ||
              "You will sign in or act inside the agent's browser session. Some sites may show a new-device alert. Passwords, codes, and cards typed here never enter chat history or model context."}
          </div>
        </div>

        <DialogFooter className="gap-2 sm:justify-between">
          <Button
            disabled={submitting}
            onClick={() => void settle(request, 'done')}
            type="button"
            variant="outline"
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
