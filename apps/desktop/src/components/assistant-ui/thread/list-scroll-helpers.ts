import { type RefObject, useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'

import { hasNativeResizeObserver } from '@/lib/native-observer'
import {
  onThreadEditClose,
  onThreadEditOpen,
  readThreadScrollResizeMetrics,
  saveThreadScrollPosition,
  THREAD_SCROLL_BOTTOM,
  type ThreadScrollRestoreResizeMetrics,
  type ThreadScrollState,
  threadScrollStorageKey
} from '@/store/thread-scroll'

import { holdSessionSwitching } from './session-switching'

export interface HiddenCleanSnapshot {
  sessionKey: string
  storageKey: string
  sig: string
}

export interface InitialResizeSnapshot {
  metrics: ThreadScrollRestoreResizeMetrics
  scrollTop: number
}

export function captureHiddenCleanSnapshot(
  loadSettled: boolean,
  restoredContentKey: string | null | undefined,
  sessionKey: string | null | undefined,
  storageKey: string,
  sig: string
): HiddenCleanSnapshot | null {
  if (loadSettled && restoredContentKey === sessionKey && sessionKey) {
    return { sessionKey, storageKey, sig }
  }

  return null
}

export function isUnchangedKeepAliveReveal(
  cleanSnap: HiddenCleanSnapshot | null,
  sessionKey: string | null | undefined,
  storageKey: string,
  sig: string,
  hasGroups: boolean,
  sessionSwitched: boolean,
  isRunning: boolean
): boolean {
  return Boolean(
    cleanSnap &&
      cleanSnap.sessionKey === sessionKey &&
      cleanSnap.storageKey === storageKey &&
      cleanSnap.sig === sig &&
      hasGroups &&
      !sessionSwitched &&
      !isRunning
  )
}

export function resolveInitialScrollRestoreMetrics(
  el: HTMLElement,
  clearanceEl: HTMLElement | null,
  hasContentNode: boolean,
  unchangedReveal: boolean,
  cachedSnapshot: InitialResizeSnapshot | null
): { nativeRO: boolean; deferInitialRead: boolean; initialMetrics: ThreadScrollRestoreResizeMetrics | null } {
  const nativeRO = hasNativeResizeObserver()
  const deferInitialRead = unchangedReveal || (nativeRO && hasContentNode)

  if (!deferInitialRead) {
    return { nativeRO, deferInitialRead, initialMetrics: readThreadScrollResizeMetrics(el, clearanceEl) }
  }

  return {
    nativeRO,
    deferInitialRead,
    initialMetrics: unchangedReveal ? (cachedSnapshot?.metrics ?? null) : null
  }
}

export function computePrependRestoreFromBottom(el: HTMLElement, liveState: ThreadScrollState): number {
  return liveState.kind === 'bottom' ? el.clientHeight : el.scrollHeight - el.scrollTop
}

export function computeVisibleGroupsSig(totalGroups: number, visibleGroups: readonly { id: string }[]): string {
  return `${totalGroups}:${visibleGroups.length}:${visibleGroups[0]?.id ?? ''}:${visibleGroups.at(-1)?.id ?? ''}`
}

export function resolveInitialObservedScrollTop(
  ownScrollTop: number | null,
  unchangedReveal: boolean,
  cachedSnapshot: InitialResizeSnapshot | null
): number {
  if (ownScrollTop !== null) {
    return ownScrollTop
  }

  return unchangedReveal ? (cachedSnapshot?.scrollTop ?? 0) : 0
}

export function scheduleScrollSettleRaf(
  nativeRO: boolean,
  isAlive: () => boolean,
  settle: () => void,
  onRafId: (id: number) => void
): void {
  if (nativeRO) {
    queueMicrotask(() => {
      if (isAlive()) {
        onRafId(requestAnimationFrame(settle))
      }
    })
  } else {
    onRafId(requestAnimationFrame(settle))
  }
}

export function computeInitialResizeSnapshot(
  deferInitialRead: boolean,
  initialMetrics: ThreadScrollRestoreResizeMetrics | null,
  unchangedReveal: boolean,
  previousSnapshot: InitialResizeSnapshot | null,
  applyInitial: (metrics: ThreadScrollRestoreResizeMetrics) => number | null,
  fallbackScrollTop: () => number
): InitialResizeSnapshot | null {
  if (!deferInitialRead && initialMetrics) {
    const appliedTop = applyInitial(initialMetrics)

    return {
      metrics: initialMetrics,
      scrollTop: appliedTop ?? fallbackScrollTop()
    }
  }

  return unchangedReveal ? previousSnapshot : null
}

export function useThreadEditHold(scrollRef: RefObject<HTMLElement | null>, stopScroll: () => void): void {
  const endEditHold = useCallback(() => {
    scrollRef.current?.removeAttribute('data-editing')
  }, [scrollRef])

  // Inline edit grows a sticky bubble. Escape before focus/layout so the
  // resize-follow can't snap scrollTop; native anchoring holds the viewport.
  const beginEditHold = useCallback(() => {
    const el = scrollRef.current

    if (!el) {
      return
    }

    endEditHold()
    stopScroll()
    el.setAttribute('data-editing', 'true')
  }, [endEditHold, scrollRef, stopScroll])

  useEffect(() => onThreadEditOpen(beginEditHold), [beginEditHold])
  useEffect(() => onThreadEditClose(endEditHold), [endEditHold])
  useEffect(() => () => endEditHold(), [endEditHold])
}

// Bind persistence to this transcript, not whichever Bot most recently
// changed the global profile. Visibility changes do not transfer ownership.
export function useThreadScrollStorageKey(
  sessionKey: string | null | undefined,
  scrollProfile: string | undefined
): string {
  const [scrollOwner, setScrollOwner] = useState(() => ({
    sessionKey,
    profile: scrollProfile,
    storageKey: threadScrollStorageKey(scrollProfile)
  }))

  if (scrollOwner.sessionKey !== sessionKey || scrollOwner.profile !== scrollProfile) {
    setScrollOwner({ sessionKey, profile: scrollProfile, storageKey: threadScrollStorageKey(scrollProfile) })
  }

  return scrollOwner.storageKey
}

export function useThreadScrollFlush(
  sessionKey: string | null | undefined,
  scrollStorageKey: string,
  loadSettledRef: RefObject<boolean>,
  restoredContentKeyRef: RefObject<string | null | undefined>,
  liveScrollStateRef: RefObject<ThreadScrollState>
): void {
  // Persist the live position on app close, so a reading position survives a
  // quit without a session switch (the switch cleanup only runs on
  // committed switches). Guarded by the same restored-content gate AND the
  // settled gate — a close mid-settle must not persist transient clamped
  // metrics.
  useEffect(() => {
    const storageKey = scrollStorageKey

    const flush = () => {
      if (sessionKey && loadSettledRef.current && restoredContentKeyRef.current === sessionKey) {
        saveThreadScrollPosition(sessionKey, liveScrollStateRef.current, storageKey)
      }
    }

    window.addEventListener('beforeunload', flush)

    return () => window.removeEventListener('beforeunload', flush)
  }, [liveScrollStateRef, loadSettledRef, restoredContentKeyRef, scrollStorageKey, sessionKey])
}

// Reading intent lasts until restore is cancelled by input or replaced by a jump.
// Both a live runStart event and the initial isRunning snapshot may arrive
// before history backfill, when the clamped viewport looks near the bottom.
export function useReplyRestore() {
  const loadTargetRef = useRef<ThreadScrollState>(THREAD_SCROLL_BOTTOM)
  const applyRestoreRef = useRef<(() => void) | null>(null)
  const restoringReply = useCallback(() => {
    const target = loadTargetRef.current

    return Boolean(applyRestoreRef.current && target.kind === 'offset' && target.anchor)
  }, [])

  return { applyRestoreRef, loadTargetRef, restoringReply }
}

export function useRunningRestore(
  isRunning: boolean,
  hasGroups: boolean,
  sessionKey: string | null | undefined,
  restoringReply: () => boolean,
  cancelRestoreRef: RefObject<(() => void) | null>
): void {
  // A thread can mount with a run already active, without a runStart event.
  // That is not reader input. Keep an anchored restore alive until the reply
  // mounts: the first page may contain only the live tail, not the saved row.
  useEffect(() => {
    if (isRunning && !restoringReply()) {
      cancelRestoreRef.current?.()
    }
  }, [cancelRestoreRef, hasGroups, isRunning, restoringReply, sessionKey])
}

export function useThreadLoadingMask(
  scrollRef: RefObject<HTMLElement | null>,
  paneVisible: boolean,
  sessionLoading: boolean
): void {
  // The load phase of a switch: the route names a session whose transcript
  // has not arrived. The restore loop above takes over the marker when it does.
  useLayoutEffect(() => {
    if (!sessionLoading || !paneVisible) {
      return
    }

    return holdSessionSwitching(scrollRef.current)
  }, [paneVisible, scrollRef, sessionLoading])
}
