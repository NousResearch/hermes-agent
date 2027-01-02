import { stringWidth } from '@hermes/ink'

export interface TextInputGhostApi {
  /** Synchronously commit an accepted suggestion into TextInput's live buffer and parent state. */
  acceptText: (next: string) => void
  /** True when `suffix` can paint after `draft` at the live caret and terminal width. */
  canPaintSuffix: (draft: string, suffix: string) => boolean
  /** True when the live caret sits at the end of the buffer with no active selection. */
  isCaretAtEnd: () => boolean
  /** True while an Enter submit from the current stdin read is waiting to settle. */
  isSubmitPending: () => boolean
}

/** Clip an inline ghost suffix to the cells remaining on a single-line draft, or '' when hidden. */
export function clipInlineGhost(
  display: string,
  ghostSuffix: string | undefined,
  columns: number,
  mask: string | undefined,
  cur: number,
  selected: unknown
): string {
  if (!display || !ghostSuffix || mask || selected || display.includes('\n') || cur !== display.length) {
    return ''
  }

  const avail = Math.max(0, columns - stringWidth(display))
  let clipped = ''
  let used = 0

  for (const ch of ghostSuffix) {
    const w = stringWidth(ch)

    if (used + w > avail) {
      break
    }

    clipped += ch
    used += w
  }

  return clipped
}

export interface GhostBindContext {
  cbChange: { current: (value: string) => void }
  columns: number
  curRef: { current: number }
  editCursorRef: { current: number }
  emittedValueRef: { current: null | string }
  focus: boolean
  lineWidthRef: { current: number }
  liveValueTarget: { current: { current: string } | undefined }
  mask: string | undefined
  parentChangeTimer: { current: null | ReturnType<typeof setTimeout> }
  pendingParentValue: { current: null | string }
  postSubmitKeys: { current: null | unknown[] }
  selRef: { current: unknown }
  self: { current: boolean }
  setCur: (cursor: number) => void
  setSel: (selection: null) => void
  vRef: { current: string }
}

export function bindGhostApi(target: { current: null | TextInputGhostApi } | undefined, ctx: GhostBindContext): void {
  if (!target) {
    return
  }

  target.current = {
    acceptText: (next: string) => {
      if (ctx.parentChangeTimer.current) {
        clearTimeout(ctx.parentChangeTimer.current)
        ctx.parentChangeTimer.current = null
      }

      ctx.pendingParentValue.current = null
      ctx.vRef.current = next
      ctx.curRef.current = next.length
      ctx.editCursorRef.current = next.length
      ctx.selRef.current = null
      ctx.emittedValueRef.current = next
      ctx.self.current = true

      if (ctx.liveValueTarget.current) {
        ctx.liveValueTarget.current.current = next
      }

      ctx.lineWidthRef.current = stringWidth(next.includes('\n') ? next.slice(next.lastIndexOf('\n') + 1) : next)
      ctx.setCur(next.length)
      ctx.setSel(null)
      ctx.cbChange.current(next)
    },
    canPaintSuffix: (draft: string, suffix: string) =>
      Boolean(
        ctx.focus &&
          clipInlineGhost(
            ctx.mask ? ctx.mask.repeat(draft.length) : draft,
            suffix,
            ctx.columns,
            ctx.mask,
            ctx.curRef.current,
            ctx.selRef.current
          )
      ),
    isCaretAtEnd: () => !ctx.selRef.current && ctx.curRef.current === ctx.vRef.current.length,
    isSubmitPending: () => Boolean(ctx.postSubmitKeys.current)
  }
}
