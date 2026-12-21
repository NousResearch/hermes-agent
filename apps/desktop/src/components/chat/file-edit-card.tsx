'use client'

import { type ReactNode, type Ref, useRef, useState } from 'react'

import { countDiffLineStats } from '@/components/assistant-ui/tool/fallback-model'
import {
  TOOL_DRAWER_HEIGHT_EASE,
  TOOL_DRAWER_HEIGHT_MS,
  ToolDrawerBody,
  useDrawerMotionInstant
} from '@/components/assistant-ui/tool/drawer'
import { DisclosureRow } from '@/components/chat/disclosure-row'
import { FileDiffPanel } from '@/components/chat/diff-lines'
import { CopyButton } from '@/components/ui/copy-button'
import { cn } from '@/lib/utils'

/** The open file-edit shell. Tool rows and review diffs share this, so a frame change lands once. */
export const FILE_EDIT_SHELL_CLASS = 'rounded-[0.3125rem] border border-(--ui-stroke-tertiary)'

export function FileEditCard({
  action,
  copyLabel,
  copyText,
  diff,
  enterRef,
  extra,
  heading,
  onToggle,
  open: openProp,
  path,
  scaffold,
  title,
  trailing
}: {
  action?: ReactNode
  /** Tool rows copy the full payload. Review rows copy the diff. */
  copyLabel?: string
  copyText?: string | (() => Promise<string>)
  diff: string
  enterRef?: Ref<HTMLDivElement>
  /** Technical payload or another block that belongs inside this same drawer. */
  extra?: ReactNode
  /** Replaces the plain path label. The tool row passes its glyph, title and badges. */
  heading?: ReactNode
  onToggle?: () => void
  /** Controlled open state. Omit it and the card keeps its own, starting open. */
  open?: boolean
  path?: string
  scaffold?: boolean
  title?: string
  trailing?: ReactNode
}) {
  const [uncontrolledOpen, setUncontrolledOpen] = useState(true)
  const controlled = openProp !== undefined
  const open = controlled ? openProp : uncontrolledOpen
  const instant = useDrawerMotionInstant()
  const toggleRef = useRef<HTMLButtonElement>(null)
  const stats = countDiffLineStats(diff)
  const label = title || path || 'file'
  const toggle =
    onToggle ??
    (controlled
      ? undefined
      : () => {
          setUncontrolledOpen(value => !value)
        })

  return (
    <div
      className={cn(
        'group/tool-block min-w-0 max-w-full overflow-hidden text-[length:var(--conversation-tool-font-size)] text-(--ui-text-tertiary)',
        open && FILE_EDIT_SHELL_CLASS
      )}
      data-conversation-scaffold={scaffold ? '' : undefined}
      data-file-edit={open ? '' : undefined}
      data-slot="tool-block"
      data-tool-open={open ? '' : undefined}
      data-tool-row=""
      ref={enterRef}
    >
      <div className={cn(open && 'border-b border-(--ui-stroke-tertiary) px-2 py-1.5')}>
        <DisclosureRow
          action={action}
          caretDurationMs={TOOL_DRAWER_HEIGHT_MS}
          caretEase={TOOL_DRAWER_HEIGHT_EASE}
          instantMotion={instant}
          onToggle={toggle}
          open={open}
          toggleRef={toggleRef}
          trailing={trailing}
        >
          {heading ?? (
            <span className="flex min-w-0 items-center gap-1.5">
              <span className="min-w-0 truncate">{label}</span>
              {(stats.added > 0 || stats.removed > 0) && (
                <span className="flex shrink-0 items-center gap-1 font-mono text-[length:calc(0.625rem*var(--conversation-meta-scale,1))] tabular-nums">
                  {stats.added > 0 && <span className="text-emerald-600 dark:text-emerald-400">+{stats.added}</span>}
                  {stats.removed > 0 && <span className="text-rose-600 dark:text-rose-400">−{stats.removed}</span>}
                </span>
              )}
            </span>
          )}
        </DisclosureRow>
      </div>
      <ToolDrawerBody focusRef={toggleRef} open={open}>
        <div className="relative grid w-full min-w-0 max-w-full gap-1.5 overflow-hidden p-1.5" data-slot="tool-entry-body">
          <CopyButton
            appearance="inline"
            className="absolute right-4 top-1.5 z-10 h-5 gap-0 rounded-md px-1 opacity-5 transition-opacity group-hover/tool-block:opacity-100 hover:opacity-100 focus-visible:opacity-100"
            iconClassName="size-3"
            label={copyLabel ?? 'Copy'}
            showLabel={false}
            side="left"
            stopPropagation
            text={copyText ?? diff}
          />
          <FileDiffPanel className="-mt-1.5" diff={diff} path={path} />
          {extra}
        </div>
      </ToolDrawerBody>
    </div>
  )
}
