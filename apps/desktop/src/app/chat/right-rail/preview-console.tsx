import { useStore } from '@nanostores/react'
import type { CSSProperties, MutableRefObject, PointerEvent as ReactPointerEvent, RefObject } from 'react'
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'

import { requestComposerInsert } from '@/app/chat/composer/focus'
import { CopyButton } from '@/components/ui/copy-button'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { Activity, PanelBottom, Send, Trash2 } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { notify } from '@/store/notifications'

import type { ConsoleEntry, FailedRequest, NetworkWatchState, PreviewConsoleState } from './preview-console-state'
import { formatFailedRequest, withoutScheme } from './preview-network'

/**
 * Subscribe the console panel to at most one value per animation frame.
 *
 * A chatty preview page emits `console-message` events in bursts (an animation
 * loop can produce hundreds per second, each one its own task). `useStore`
 * re-rendered the whole log panel and re-armed its scroll effect per message.
 * The panel only needs the latest log list per paint; intermediate lists are
 * never visible. Store writes themselves are cheap and stay untouched.
 */
export function useFrameStore<T>(
  store: { get: () => T; listen: (listener: () => void) => () => void },
  publishImmediately?: (value: T) => boolean
): T {
  const [value, setValue] = useState<T>(() => store.get())
  const frame = useRef<number | null>(null)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- a frame id, not an atom mirror
  useEffect(() => {
    const schedule = () => {
      const next = store.get()

      if (publishImmediately?.(next)) {
        setValue(next)

        return
      }

      // A frame is already pending and will read the latest store value when it
      // runs; writing state now would render once per console message again.
      if (frame.current !== null) {
        return
      }

      frame.current = window.requestAnimationFrame(() => {
        frame.current = null
        setValue(store.get())
      })
    }

    const stop = store.listen(schedule)
    setValue(store.get())

    return () => {
      stop()

      if (frame.current !== null) {
        window.cancelAnimationFrame(frame.current)
        frame.current = null
      }
    }
  }, [publishImmediately, store])

  return value
}

const isEmptyLogList = (logs: ConsoleEntry[]) => logs.length === 0
const isEmptyRequestList = (requests: FailedRequest[]) => requests.length === 0

const consoleLevelLabel: Record<number, string> = {
  0: 'log',
  1: 'info',
  2: 'warn',
  3: 'error'
}

const consoleLevelClass: Record<number, string> = {
  0: 'text-foreground',
  1: 'text-sky-700 dark:text-sky-300',
  2: 'text-ds-warning',
  3: 'text-destructive'
}

const CONSOLE_BOTTOM_THRESHOLD = 24
const CONSOLE_HEADER_HEIGHT = 32

export function compactUrl(value: string): string {
  try {
    const url = new URL(value)

    if (url.protocol === 'file:') {
      return decodeURIComponent(url.pathname)
    }

    return `${url.host}${url.pathname}${url.search}`
  } catch {
    return value
  }
}

export function formatLogLine(log: ConsoleEntry): string {
  const head = `[${consoleLevelLabel[log.level] || 'log'}]`
  const tail = log.source ? ` (${compactUrl(log.source)}${log.line ? `:${log.line}` : ''})` : ''

  return `${head} ${log.message}${tail}`.trim()
}

export function formatConsoleEntries(entries: ConsoleEntry[]): string {
  return entries.map(formatLogLine).join('\n')
}

export function isNearConsoleBottom(element: HTMLDivElement | null): boolean {
  if (!element) {
    return true
  }

  return element.scrollHeight - element.scrollTop - element.clientHeight <= CONSOLE_BOTTOM_THRESHOLD
}

export function clampConsoleHeight(value: number): number {
  return Math.max(value, CONSOLE_HEADER_HEIGHT)
}

interface ConsoleRowProps {
  copyText: string
  log: ConsoleEntry
  onSend: () => void
  onToggleSelect: () => void
  selected: boolean
}

function ConsoleRow({ copyText, log, onSend, onToggleSelect, selected }: ConsoleRowProps) {
  const { t } = useI18n()
  const copy = t.preview.console

  return (
    <div
      className={cn(
        'group/row grid grid-cols-[3.25rem_minmax(0,1fr)_auto] items-start gap-2 rounded-md border border-transparent px-1 py-1 transition-colors hover:bg-accent/40',
        selected && 'border-border/60 bg-accent/40'
      )}
    >
      <Tip label={selected ? copy.deselect : copy.select}>
        <button
          className={cn(
            'mt-0.5 text-left uppercase opacity-70 transition-colors hover:opacity-100',
            consoleLevelClass[log.level] ?? consoleLevelClass[0]
          )}
          onClick={onToggleSelect}
          type="button"
        >
          {consoleLevelLabel[log.level] || 'log'}
        </button>
      </Tip>
      <div className="min-w-0" data-selectable-text="true">
        <span className={cn('block wrap-break-word', consoleLevelClass[log.level] ?? consoleLevelClass[0])}>
          {log.message}
        </span>
        {log.source && (
          <span className="block truncate text-muted-foreground/60">
            {compactUrl(log.source)}
            {log.line ? `:${log.line}` : ''}
          </span>
        )}
      </div>
      <span className="opacity-0 transition-opacity focus-within:opacity-100 group-hover/row:opacity-100">
        <CopyButton
          appearance="inline"
          className="rounded-md p-1 text-muted-foreground transition-colors hover:bg-accent hover:text-foreground"
          errorMessage={copy.copyFailed}
          iconClassName="size-3"
          label={copy.copyEntry}
          showLabel={false}
          text={copyText}
        />
        <Tip label={copy.sendEntry}>
          <button
            className="rounded-md p-1 text-muted-foreground transition-colors hover:bg-accent hover:text-foreground"
            onClick={onSend}
            type="button"
          >
            <Send className="size-3" />
          </button>
        </Tip>
      </span>
    </div>
  )
}

const HEADER_BUTTON =
  'inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md p-1 text-[0.625rem] text-muted-foreground transition-colors hover:bg-accent hover:text-foreground disabled:opacity-40'

const STRIP_ICON_BUTTON =
  'inline-flex shrink-0 items-center rounded-md p-1 text-muted-foreground transition-colors hover:bg-accent hover:text-foreground disabled:opacity-40'

function useMinutesLeft(watch: NetworkWatchState): number {
  const [now, setNow] = useState(() => Date.now())
  const expiresAt = watch.status === 'on' ? watch.expiresAt : 0

  useEffect(() => {
    if (!expiresAt) {
      return
    }

    setNow(Date.now())
    const timer = window.setInterval(() => setNow(Date.now()), 10_000)

    return () => window.clearInterval(timer)
  }, [expiresAt])

  return expiresAt ? Math.max(1, Math.ceil((expiresAt - now) / 60_000)) : 0
}

function NetworkWatchToggle({ consoleState, onToggle }: { consoleState: PreviewConsoleState; onToggle: () => void }) {
  const { t } = useI18n()
  const copy = t.preview.console.network
  const watch = useStore(consoleState.$networkWatch)
  const minutesLeft = useMinutesLeft(watch)
  const active = watch.status !== 'off'

  // Keep the toggle under the pointer when the countdown appears or disappears.
  return (
    <>
      {watch.status === 'on' && (
        <span className="max-w-20 truncate text-[0.6875rem] text-muted-foreground tabular-nums">
          {copy.watching(minutesLeft)}
        </span>
      )}
      <Tip label={active ? copy.stopHint : copy.startHint}>
        <button
          aria-label={copy.toggle}
          aria-pressed={active}
          className={cn(HEADER_BUTTON, active && 'bg-accent/60 text-foreground')}
          data-testid="preview-network-toggle"
          disabled={watch.status === 'starting'}
          onClick={onToggle}
          type="button"
        >
          <Activity className="size-3" />
        </button>
      </Tip>
    </>
  )
}

function FailedRequestStrip({ consoleState }: { consoleState: PreviewConsoleState }) {
  const { t } = useI18n()
  const copy = t.preview.console.network
  // A page re-requesting a missing asset fails in bursts; paint once per frame.
  const requests = useFrameStore(consoleState.$requests, isEmptyRequestList)
  const watch = useStore(consoleState.$networkWatch)

  if (watch.status === 'off' && requests.length === 0 && !watch.error) {
    return null
  }

  function send() {
    if (!requests.length) {
      return
    }

    const block = [copy.promptHeader, '```', ...requests.map(formatFailedRequest), '```'].join('\n')

    requestComposerInsert(block, { mode: 'block', target: 'main' })
    notify({ kind: 'success', title: t.preview.console.sentTitle, message: copy.sentMessage(requests.length) })
  }

  return (
    <div
      className="flex max-h-[45%] shrink-0 flex-col border-b border-border/50 bg-destructive/3"
      data-slot="preview-failed-requests"
    >
      <div className="flex h-7 shrink-0 items-center justify-between gap-2 px-2">
        <span className="min-w-0 truncate text-[0.625rem] font-medium text-muted-foreground">
          {copy.title(requests.length)}
          <span className="ml-2 font-normal text-muted-foreground/60">{copy.privacy}</span>
        </span>
        <span className="flex shrink-0 items-center">
          <Tip label={t.preview.console.sendToChat}>
            <button
              aria-label={t.preview.console.sendToChat}
              className={STRIP_ICON_BUTTON}
              data-testid="preview-network-send"
              disabled={requests.length === 0}
              onClick={send}
              type="button"
            >
              <Send className="size-3" />
            </button>
          </Tip>
          <CopyButton
            appearance="inline"
            className={STRIP_ICON_BUTTON}
            disabled={requests.length === 0}
            errorMessage={t.preview.console.copyFailed}
            iconClassName="size-3"
            label={t.preview.console.copyAll}
            showLabel={false}
            text={() => requests.map(formatFailedRequest).join('\n')}
          />
          <Tip label={t.preview.console.clear}>
            <button
              aria-label={t.preview.console.clear}
              className={STRIP_ICON_BUTTON}
              disabled={requests.length === 0}
              onClick={consoleState.clearRequests}
              type="button"
            >
              <Trash2 className="size-3" />
            </button>
          </Tip>
        </span>
      </div>
      <div className="min-h-0 overflow-y-auto px-2 pb-1 font-mono text-[0.6875rem] leading-relaxed">
        {watch.status === 'off' && watch.error ? (
          <div className="py-1 text-destructive">{copy.unavailable}</div>
        ) : requests.length === 0 ? (
          <div className="py-1 text-muted-foreground/70">{copy.empty}</div>
        ) : (
          requests.map(request => (
            <div
              className="grid grid-cols-[3.25rem_minmax(0,1fr)_auto] items-baseline gap-2 py-0.5"
              data-selectable-text="true"
              data-slot="preview-failed-request"
              key={request.id}
            >
              <span className="text-muted-foreground">{request.method}</span>
              <span className="min-w-0">
                <span className="block truncate text-foreground">{withoutScheme(request.url)}</span>
                {(request.type || request.initiator) && (
                  <span className="block truncate text-muted-foreground/60">
                    {[request.type, request.initiator].filter(Boolean).join(' · ')}
                  </span>
                )}
              </span>
              <span className="text-destructive">
                {request.status ?? request.error ?? 'failed'}
                {request.count > 1 && <span className="ml-1 text-muted-foreground">×{request.count}</span>}
              </span>
            </div>
          ))
        )}
      </div>
    </div>
  )
}

interface PreviewConsolePanelProps {
  consoleBodyRef: RefObject<HTMLDivElement | null>
  consoleShouldStickRef: MutableRefObject<boolean>
  consoleState: PreviewConsoleState
  /** Present only where the host can watch this tab's guest (Electron `<webview>`). */
  onToggleNetworkWatch?: () => void
  startConsoleResize: (event: ReactPointerEvent<HTMLDivElement>) => void
}

export function PreviewConsolePanel({
  consoleBodyRef,
  consoleShouldStickRef,
  consoleState,
  onToggleNetworkWatch,
  startConsoleResize
}: PreviewConsolePanelProps) {
  const { t } = useI18n()
  const copy = t.preview.console
  const consoleHeight = useStore(consoleState.$height)
  const logs = useFrameStore(consoleState.$logs, isEmptyLogList)
  const selectedLogIds = useStore(consoleState.$selectedLogIds)
  const visibleSelection = useMemo(() => logs.filter(log => selectedLogIds.has(log.id)), [logs, selectedLogIds])
  const sendableLogs = visibleSelection.length > 0 ? visibleSelection : logs

  // Follow in the batched commit, before another append checks the bottom gap.
  useLayoutEffect(() => {
    if (!consoleShouldStickRef.current) {
      return
    }

    const consoleBody = consoleBodyRef.current
    consoleBody?.scrollTo({ top: consoleBody.scrollHeight })
  }, [consoleBodyRef, consoleHeight, consoleShouldStickRef, logs])

  function sendLogsToComposer(entries: ConsoleEntry[]) {
    if (!entries.length) {
      return
    }

    const block = [copy.promptHeader, '```', ...entries.map(formatLogLine), '```'].join('\n')

    requestComposerInsert(block, { mode: 'block', target: 'main' })
    consoleState.clearSelection()
    notify({
      kind: 'success',
      title: copy.sentTitle,
      message: copy.sentMessage(entries.length)
    })
  }

  return (
    <div
      className="pointer-events-auto absolute inset-x-0 bottom-0 z-20 flex h-(--preview-console-height) min-h-8 flex-col overflow-hidden border-t border-border/60 bg-background"
      style={{ '--preview-console-height': `${consoleHeight}px` } as CSSProperties}
    >
      <div
        aria-label={copy.resize}
        className="group absolute inset-x-0 -top-1 z-1 h-2 cursor-row-resize"
        onDoubleClick={() => consoleState.setHeight(CONSOLE_HEADER_HEIGHT)}
        onPointerDown={startConsoleResize}
        role="separator"
      >
        <span className="absolute left-1/2 top-1/2 h-0.75 w-23 -translate-x-1/2 -translate-y-1/2 rounded-full bg-muted-foreground/80 opacity-0 transition-opacity duration-100 group-hover:opacity-[0.5]" />
      </div>
      <div className="flex h-8 shrink-0 items-center justify-between gap-2 border-b border-border/50 px-2">
        <div className="flex min-w-0 items-center gap-2 text-[0.6875rem] font-medium text-muted-foreground">
          <PanelBottom className="size-3.5 shrink-0" />
          <span className="truncate">{copy.title}</span>
          {selectedLogIds.size > 0 && (
            <span className="rounded-full bg-muted px-1.5 py-px text-[0.5625rem] text-muted-foreground">
              {copy.selected(selectedLogIds.size)}
            </span>
          )}
        </div>
        <div className="flex shrink-0 items-center gap-0.5 whitespace-nowrap" data-slot="preview-console-actions">
          {onToggleNetworkWatch && <NetworkWatchToggle consoleState={consoleState} onToggle={onToggleNetworkWatch} />}
          <Tip label={copy.sendToChat}>
            <button
              aria-label={copy.sendToChat}
              className={HEADER_BUTTON}
              disabled={sendableLogs.length === 0}
              onClick={() => sendLogsToComposer(sendableLogs)}
              type="button"
            >
              <Send className="size-3" />
            </button>
          </Tip>
          <CopyButton
            appearance="inline"
            className={HEADER_BUTTON}
            disabled={sendableLogs.length === 0}
            errorMessage={copy.copyFailed}
            iconClassName="size-3"
            label={visibleSelection.length > 0 ? copy.copySelected : copy.copyAll}
            showLabel={false}
            text={() => formatConsoleEntries(sendableLogs)}
          />
          <Tip label={copy.clear}>
            <button
              aria-label={copy.clear}
              className={HEADER_BUTTON}
              disabled={logs.length === 0}
              onClick={consoleState.clear}
              type="button"
            >
              <Trash2 className="size-3" />
            </button>
          </Tip>
        </div>
      </div>
      <FailedRequestStrip consoleState={consoleState} />
      <div
        className="min-h-0 flex-1 overflow-y-auto px-2 py-1.5 font-mono text-[0.6875rem] leading-relaxed"
        ref={consoleBodyRef}
      >
        {logs.length > 0 ? (
          logs.map(log => {
            const selected = selectedLogIds.has(log.id)

            return (
              <ConsoleRow
                copyText={formatLogLine(log)}
                key={log.id}
                log={log}
                onSend={() => sendLogsToComposer([log])}
                onToggleSelect={() => consoleState.toggleSelection(log.id)}
                selected={selected}
              />
            )
          })
        ) : (
          <div className="py-2 text-muted-foreground/70">{copy.empty}</div>
        )}
      </div>
    </div>
  )
}
