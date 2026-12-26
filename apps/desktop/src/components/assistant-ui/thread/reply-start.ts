import { browserUiScale } from '@/lib/browser-zoom'
import { $keepReplyStart } from '@/store/reply-start'

const GROUP_SLOT = 'aui_message-group'
const PROMPT = '[data-slot="aui_user-message-root"]'
const REPLY = '[data-reply-content]'
// What a turn adds below a note while it works. Prose with work under it is a passing note, not the
// text being read, and the chat keeps following past it.
const WORK = '[data-tool-row], [data-slot="aui_thinking-disclosure"]'
/** Room between the pinned prompt (or, with none, the chat's top edge) and the reply's first line. */
const GAP_PX = 12
const UNPINNED_GAP_PX = 64

/** The same text, drawn again: a live bubble is replaced by its stored row. */
const redrawn = (before: Element, now: Element): boolean =>
  before === now || Boolean(before.textContent && now.textContent?.startsWith(before.textContent.slice(0, 40)))

/**
 * Where a following view stops so the text being written keeps its first line on screen
 * (Settings > Appearance > Keep the start of replies in view).
 *
 * A text is offered one stop. It is never offered to a reader who has moved past its start: one who
 * opened the chat mid-reply, or who was stopped and then went on to the latest text.
 */
export class ReplyStart {
  private text: Element | null = null
  private open = false
  private watching = false

  constructor(private readonly viewport: HTMLElement) {}

  /** The scrollTop that puts the newest text's first line under the pinned prompt, if it has a stop left. */
  stopAt(running: boolean): number | undefined {
    if (!running || !$keepReplyStart.get()) {
      this.text = null
      this.watching = true

      return undefined
    }

    const joined = !this.watching
    this.watching = true

    const group = Array.from(this.viewport.firstElementChild?.children ?? []).findLast(
      child => child.getAttribute('data-slot') === GROUP_SLOT
    )
    const prompt = group?.querySelector<HTMLElement>(PROMPT)
    const text = Array.from(group?.querySelectorAll(`${REPLY}, ${WORK}`) ?? []).at(-1)

    if (!text?.matches(REPLY) || prompt?.contains(text)) {
      return undefined
    }

    const view = this.viewport.getBoundingClientRect()
    const scale = browserUiScale(this.viewport, view)
    const above = (text.getBoundingClientRect().top - view.top) / scale - this.edge(prompt, scale)

    const fresh = !this.text || !redrawn(this.text, text)
    this.open = (fresh || this.open) && (!joined || above >= 0)
    this.text = text

    return this.open ? this.viewport.scrollTop + above : undefined
  }

  /** The view is not following. The reader may come back past the start of whatever is being written. */
  pause(): void {
    this.watching = false
  }

  /** The view stopped here: this text has had its stop. */
  stopped(): void {
    this.open = false
  }

  private edge(prompt: HTMLElement | null | undefined, scale: number): number {
    const style = prompt && getComputedStyle(prompt)

    return style?.position === 'sticky'
      ? (Number.parseFloat(style.top) || 0) + prompt!.getBoundingClientRect().height / scale + GAP_PX
      : UNPINNED_GAP_PX
  }
}
