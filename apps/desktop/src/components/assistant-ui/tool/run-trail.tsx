import { ChevronDownIcon } from 'lucide-react'
import {
  Children,
  type CSSProperties,
  type FocusEvent,
  isValidElement,
  type MouseEvent,
  type ReactNode,
  useEffect,
  useRef,
  useState
} from 'react'

import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'

/**
 * Step-aware scroll duration from the tool-call motion spec (`tool-call-motion.md`):
 * - Step 1: 0ms (starts centered without an entrance animation)
 * - Steps 2–3: 650ms
 * - Step 4: 595ms
 * - Step 5: 530ms
 * - Step 6: 450ms
 * - Step 7+: 370ms
 */
export function trailScrollDurationMs(visibleCount: number): number {
  if (visibleCount <= 1) {
    return 0
  }

  if (visibleCount <= 3) {
    return 650
  }

  if (visibleCount === 4) {
    return 595
  }

  if (visibleCount === 5) {
    return 530
  }

  if (visibleCount === 6) {
    return 450
  }

  return 370
}

type TrailPosition = 'center' | 'next' | 'offscreen' | 'prev'

function trailPosition(visibleIndex: number, activeIndex: number): TrailPosition {
  const delta = visibleIndex - activeIndex

  if (delta === 0) {
    return 'center'
  }

  if (delta === -1) {
    return 'prev'
  }

  if (delta === 1) {
    return 'next'
  }

  return 'offscreen'
}

function rowKeyFor(row: ReactNode, index: number): string {
  return isValidElement(row) && row.key !== null ? String(row.key) : String(index)
}

function computeVisibleIndices(count: number, silentFlags?: readonly boolean[]) {
  const visibleIndices: number[] = []
  let visibleCount = 0

  for (let index = 0; index < count; index++) {
    if (silentFlags?.[index]) {
      visibleIndices.push(-1)
    } else {
      visibleIndices.push(visibleCount)
      visibleCount += 1
    }
  }

  return { visibleCount, visibleIndices }
}

function syncEnteringKeys(
  keys: readonly string[],
  seenKeys: ReadonlySet<string>,
  enteringKeys: Set<string>,
  engaged: boolean,
  instant?: boolean
) {
  if (!engaged || instant) {
    enteringKeys.clear()

    return
  }

  const newlyAppended = keys.filter(key => !seenKeys.has(key))

  if (newlyAppended.length > 0) {
    enteringKeys.clear()

    for (const key of newlyAppended) {
      enteringKeys.add(key)
    }
  }
}

function ToolRunTrailChrome({
  expanded,
  onToggleExpand,
  visibleCount
}: {
  expanded: boolean
  onToggleExpand?: () => void
  visibleCount: number
}) {
  const { t } = useI18n()

  return (
    <div className="tool-trail__chrome flex shrink-0 items-center gap-1.5" data-tool-trail-chrome="">
      <span
        aria-hidden="true"
        className="text-[length:calc(0.6875rem*var(--conversation-meta-scale,1))] tabular-nums text-(--conversation-scaffold-meta)"
        data-tool-trail-counter=""
      >
        {visibleCount}
      </span>
      {onToggleExpand && (
        <button
          aria-expanded={expanded}
          aria-label={expanded ? t.common.collapse : t.common.expand}
          className="tool-trail__toggle inline-flex size-5 items-center justify-center rounded-sm text-(--conversation-scaffold-meta) transition-colors hover:text-(--ui-text-primary) focus-visible:outline-2 focus-visible:outline-(--ui-focus-ring)"
          data-tool-trail-toggle=""
          onClick={onToggleExpand}
          type="button"
        >
          <ChevronDownIcon className={cn('size-3.5 transition-transform duration-150', expanded && 'rotate-180')} />
        </button>
      )}
    </div>
  )
}

/**
 * Scrolling-row live tool reel (`tool-call-motion.md`).
 *
 * Keeps the active logo, service name and action sharp in the center of a
 * stationary 56px masked viewport (23px row pitch) while the track shifts
 * upward one row per tool call. The progress counter (without a fabricated
 * denominator) and keyboard-operable disclosure chevron stay stationary on the
 * right and remain mounted across expand/collapse toggles so focus stays on the
 * trigger.
 *
 * While keyboard focus sits inside any row, clipping and `inert` stay off so a
 * newly arriving call never drops focus to `document.body`.
 *
 * Summarized record views (`summarized`) keep the plain direct-child grid that
 * record-view CSS expects.
 */
export function ToolRunTrail({
  active,
  children,
  expanded = false,
  instant,
  onToggleExpand,
  silentFlags,
  summarized
}: {
  active: boolean
  children: ReactNode
  expanded?: boolean
  instant?: boolean
  onToggleExpand?: () => void
  silentFlags?: readonly boolean[]
  summarized?: boolean
}) {
  const [rowFocused, setRowFocused] = useState(false)
  const pointerDownRef = useRef(false)
  const rows = Children.toArray(children)
  const keys = rows.map(rowKeyFor)
  const seenKeysRef = useRef<Set<string>>(new Set(keys))
  const enteringKeysRef = useRef<Set<string>>(new Set())
  const { visibleCount, visibleIndices } = computeVisibleIndices(rows.length, silentFlags)

  const eligible = !summarized && active && visibleCount >= 2
  const engaged = eligible && !expanded && !rowFocused
  const activeVisibleIndex = engaged ? visibleCount - 1 : 0
  const durationMs = instant ? 0 : trailScrollDurationMs(visibleCount)

  syncEnteringKeys(keys, seenKeysRef.current, enteringKeysRef.current, engaged, instant)

  useEffect(() => {
    for (const key of keys) {
      seenKeysRef.current.add(key)
    }
  })

  if (summarized) {
    return (
      <div className="grid grid-cols-1 min-w-0 max-w-full gap-(--tool-row-gap)" data-tool-steps="">
        {children}
      </div>
    )
  }

  const handleStepsBlur = (event: FocusEvent<HTMLDivElement>) => {
    pointerDownRef.current = false
    if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
      setRowFocused(false)
    }
  }

  const handleStepsFocus = () => {
    if (!pointerDownRef.current) {
      setRowFocused(true)
    }
  }

  const handleStepsClick = (event: MouseEvent<HTMLDivElement>) => {
    pointerDownRef.current = false
    if (event.currentTarget.contains(event.currentTarget.ownerDocument.activeElement)) {
      setRowFocused(true)
    }
  }

  return (
    <div
      className={
        eligible
          ? cn('tool-trail-bar flex min-w-0 max-w-full gap-2', engaged ? 'items-center' : 'items-start')
          : 'min-w-0 max-w-full'
      }
    >
      <div
        className={engaged ? 'tool-trail min-w-0 flex-1' : 'min-w-0 flex-1 max-w-full'}
        data-tool-trail={engaged ? '' : undefined}
        data-tool-trail-faded={engaged ? '' : undefined}
        data-tool-trail-instant={engaged && instant ? '' : undefined}
      >
        <div
          className={
            engaged
              ? 'tool-trail__reel grid grid-cols-1 min-w-0 max-w-full'
              : 'grid grid-cols-1 min-w-0 max-w-full gap-(--tool-row-gap)'
          }
          data-tool-steps=""
          onBlurCapture={handleStepsBlur}
          onClickCapture={handleStepsClick}
          onFocusCapture={handleStepsFocus}
          onKeyDownCapture={() => {
            pointerDownRef.current = false
          }}
          onPointerCancelCapture={() => {
            pointerDownRef.current = false
          }}
          onPointerDownCapture={() => {
            pointerDownRef.current = true
          }}
          style={
            engaged
              ? ({
                  '--tool-trail-duration': `${durationMs}ms`,
                  '--tool-trail-offset': activeVisibleIndex
                } as CSSProperties)
              : undefined
          }
        >
          {rows.map((row, index) => {
            const key = keys[index]
            const silent = silentFlags?.[index] === true
            const pos = engaged && !silent ? trailPosition(visibleIndices[index], activeVisibleIndex) : undefined
            const hiddenFromAt = engaged && !silent && pos !== 'center'
            const entering = pos === 'center' && enteringKeysRef.current.has(key)

            return (
              <div
                aria-hidden={hiddenFromAt || undefined}
                className={silent ? 'contents' : engaged ? 'tool-trail__row' : 'min-w-0'}
                data-tool-trail-entering={entering ? '' : undefined}
                data-tool-trail-pos={pos}
                inert={hiddenFromAt || undefined}
                key={key}
              >
                {row}
              </div>
            )
          })}
        </div>
      </div>
      {eligible && (
        <ToolRunTrailChrome expanded={expanded} onToggleExpand={onToggleExpand} visibleCount={visibleCount} />
      )}
    </div>
  )
}
