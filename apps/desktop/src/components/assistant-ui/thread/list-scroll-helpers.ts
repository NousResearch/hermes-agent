import { type MutableRefObject, type RefObject, useEffect, useLayoutEffect, useRef } from 'react'

import { hasNativeResizeObserver } from '@/lib/native-observer'
import {
  readThreadScrollResizeMetrics,
  saveThreadScrollPosition,
  THREAD_SCROLL_BOTTOM,
  type ThreadScrollResizeMetrics,
  type ThreadScrollState
} from '@/store/thread-scroll'

import { holdSessionSwitching } from './session-switching'

export interface HiddenCleanSnapshot {
  sessionKey: string
  storageKey: string
  sig: string
}

export interface InitialResizeSnapshot {
  metrics: ThreadScrollResizeMetrics
  scrollTop: number
}

export function captureHiddenCleanSnapshot(
  loadSettled: boolean,
  restoredContentKey: string | null | undefined,
  sessionKey: string | undefined,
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
  sessionKey: string | undefined,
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
): { nativeRO: boolean; deferInitialRead: boolean; initialMetrics: ThreadScrollResizeMetrics | null } {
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

export function computePrependRestoreFromBottom(
  el: HTMLElement,
  liveState: ThreadScrollState
): number {
  return liveState.kind === 'bottom' ? el.clientHeight : el.scrollHeight - el.scrollTop
}

export function computeVisibleGroupsSig(
  totalGroups: number,
  visibleGroups: readonly { id: string }[]
): string {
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
  initialMetrics: ThreadScrollResizeMetrics | null,
  unchangedReveal: boolean,
  previousSnapshot: InitialResizeSnapshot | null,
  applyInitial: (metrics: ThreadScrollResizeMetrics) => number | null,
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

/** Persist the live position on app close, so a reading position survives a
 *  quit without a session switch. */
export function useThreadBeforeUnloadSave(
  scrollStorageKey: string,
  sessionKey: string | undefined,
  loadSettledRef: RefObject<boolean>,
  restoredContentKeyRef: RefObject<string | null | undefined>,
  liveScrollStateRef: RefObject<ThreadScrollState>
): void {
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

export function useThreadSwitchLifecycle(args: {
  cancelRestoreRef: MutableRefObject<(() => void) | null>
  hasGroups: boolean
  isRunning: boolean
  paneVisible: boolean
  scrollRef: RefObject<HTMLElement | null>
  scrollStorageKey: string
  sessionKey: string | undefined
  sessionLoading: boolean
  windowCommitRef: MutableRefObject<string | null>
  windowRequestRef: MutableRefObject<object | null>
}): void {
  const {
    cancelRestoreRef,
    hasGroups,
    isRunning,
    paneVisible,
    scrollRef,
    scrollStorageKey,
    sessionKey,
    sessionLoading,
    windowCommitRef,
    windowRequestRef
  } = args

  useLayoutEffect(() => {
    if (!sessionLoading || !paneVisible) {
      return
    }

    return holdSessionSwitching(scrollRef.current)
  }, [paneVisible, scrollRef, sessionLoading])

  useEffect(() => {
    if (isRunning) {
      cancelRestoreRef.current?.()
    }
  }, [cancelRestoreRef, hasGroups, isRunning, sessionKey])

  useLayoutEffect(
    () => () => {
      windowRequestRef.current = null
      windowCommitRef.current = null
    },
    [paneVisible, scrollStorageKey, sessionKey, windowCommitRef, windowRequestRef]
  )
}

export function useThreadRestoreRefs(sessionKey: string | undefined) {
  return {
    anchorHeightRef: useRef<number | null>(null),
    applyRestoreRef: useRef<(() => void) | null>(null),
    autoGrowPagesRef: useRef(0),
    cancelRestoreRef: useRef<(() => void) | null>(null),
    hiddenCleanSnapshotRef: useRef<HiddenCleanSnapshot | null>(null),
    initialResizeMetricsRef: useRef<InitialResizeSnapshot | null>(null),
    liveScrollStateRef: useRef<ThreadScrollState>(THREAD_SCROLL_BOTTOM),
    loadSettledRef: useRef(false),
    loadTargetRef: useRef<ThreadScrollState>(THREAD_SCROLL_BOTTOM),
    restoredContentKeyRef: useRef<string | null | undefined>(undefined),
    restoreFromBottomRef: useRef<number | null>(null),
    settleActiveRef: useRef(false),
    settleJustReleasedRef: useRef(false),
    settleKeyRef: useRef(sessionKey),
    skipCommitApplyRestoreRef: useRef(false),
    visibleGroupsSigRef: useRef(''),
    windowCommitRef: useRef<string | null>(null),
    windowRequestRef: useRef<object | null>(null)
  }
}
