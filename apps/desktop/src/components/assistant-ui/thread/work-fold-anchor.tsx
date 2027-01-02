import { Component, createContext, type RefObject } from 'react'

/** Told when the reader opens or closes a "Worked for" line or a long command answer in this pane (`useFoldHold`). */
export const FoldToggleContext = createContext<(opening: boolean) => void>(() => undefined)

interface Props {
  reader: RefObject<() => HTMLElement | null>
  running: boolean
  session?: string | null
}

interface Snapshot {
  el: HTMLElement
  y: number
  text: string
  summaries: number
}

function tailAnswer(el: HTMLElement) {
  const group = Array.from(el.querySelectorAll('[data-slot="aui_response-group"]')).at(-1)
  const answer = group && Array.from(group.querySelectorAll('[data-reply-content]')).at(-1)

  if (!answer) {
    return null
  }

  return {
    box: answer.getBoundingClientRect(),
    text: answer.textContent,
    summaries: group.querySelectorAll('[data-slot="aui_turn-work-summary"]').length
  }
}

// React replaces the live bubbles with one stored message. Take the last
// answer's position immediately before that commit, not on every scroll or
// token. Only an automatic fold can add a summary as the run ends.
export class WorkFoldAnchor extends Component<Props, unknown, Snapshot | null> {
  getSnapshotBeforeUpdate(previous: Props): Snapshot | null {
    if (!previous.running || this.props.running || previous.session !== this.props.session) {
      return null
    }

    const el = this.props.reader.current()
    const answer = el && tailAnswer(el)
    if (!el || !answer?.text) {
      return null
    }

    const viewport = el.getBoundingClientRect()
    const { box, text, summaries } = answer

    return box.bottom > viewport.top && box.top < viewport.bottom ? { el, y: box.top, text, summaries } : null
  }

  componentDidUpdate(_previous: Props, _state: unknown, snapshot?: Snapshot | null) {
    if (!snapshot) {
      return
    }

    const { el, y, text, summaries } = snapshot
    const answer = tailAnswer(el)
    if (answer && answer.summaries > summaries && answer.text === text && answer.box.top < y) {
      el.scrollTop += answer.box.top - y
    }
  }

  render() {
    return null
  }
}
