/**
 * Guest-side engine for "Adjust" on a browser comment: preview-only inline
 * overrides for a short allowlist of type, color and spacing properties, plus
 * plain text on a text-only element. Nothing here reaches a file; the tried
 * values ride the comment so the agent makes the edit.
 *
 * Injected as source beside `annotateInPageCore` (the guest page has no module
 * graph), so the factory must stay self-contained: no imports at runtime, no
 * references outside its own body.
 *
 * Model: one record per adjusted element holding the page's ORIGINAL inline
 * longhands and text, plus an ordered list of layers (saved comments by
 * number, and at most one unsaved draft). Every change repaints the element
 * from that one baseline, so dropping any layer in any order restores exactly
 * what the page had. Text written by the preview is remembered; once the page
 * changes it, the preview stops writing or restoring it.
 */

/** What an adjustable element looks like: allowlisted computed styles, plus its text when it is text-only. */
export interface AnnotateAdjustValues {
  /** The pick these values were read from (set by the overlay's `readAdjust`). */
  pick?: number
  styles: Record<string, string>
  text?: string
}

export interface AnnotateAdjustRequest {
  /** Only apply while this pick is still the draft; a newer pick refuses it. */
  pick?: number
  styles: Record<string, string>
  text?: string
}

export type AnnotateAdjustResult =
  | { after: AnnotateAdjustValues; before: AnnotateAdjustValues; ok: true }
  | { ok: false; property?: string; reason: 'no-element' | 'rejected' | 'stale' }

export interface AnnotateAdjustEngine {
  /** Replace the draft layer on `el` with `request`. Fields left out fall back to the page. */
  adjust: (el: Element | null, request: AnnotateAdjustRequest) => AnnotateAdjustResult
  /** Keep the draft layer as saved comment `number`; a previous layer with that number goes. */
  commit: (number: number) => void
  /** Drop the unsaved draft layer (Cancel, a new pick). */
  dropDraft: () => void
  /** Drop saved layers whose comment is gone. */
  keepOnly: (numbers: number[]) => void
  /** Run `look` against the page's own styles and text, every try taken off for that one moment. */
  pristine: <T>(el: Element, look: () => T) => T
  /** Values the Adjust fields start from, or null without a live element. */
  read: (el: Element | null) => AnnotateAdjustValues | null
  /** Put every adjusted element back (teardown). */
  restoreAll: () => void
}

export function annotateAdjustKit(
  win: null | Window,
  doc: Document,
  plainText: (el: Element) => string | undefined
): AnnotateAdjustEngine {
  const keys = ['font-size', 'font-weight', 'line-height', 'letter-spacing', 'color', 'padding', 'margin']
  const sides = ['top', 'right', 'bottom', 'left']

  // Shorthands are saved and restored by longhand: reading `padding` off `padding-top: 8px` alone is ''.
  const savedKeys: string[] = []

  for (const key of keys) {
    if (key === 'padding' || key === 'margin') {
      for (const side of sides) {
        savedKeys.push(key + '-' + side)
      }
    } else {
      savedKeys.push(key)
    }
  }

  const valueShape = /^[#%(),.\-\w\s]{1,64}$/
  const blocked = /(url|image|expression|attr|var|env|element)\s*\(/i
  const textBudget = 500

  interface Layer {
    before: AnnotateAdjustValues
    number: null | number
    styles: Record<string, string>
    text?: string
  }

  interface Target {
    el: Element
    hadStyle: boolean
    inline: Record<string, { priority: string; value: string }>
    layers: Layer[]
    /** The page's text before the preview first wrote it. */
    original: null | string
    /** What the preview last wrote, to notice the page writing over it. */
    written: null | string
  }

  let targets: Target[] = []

  const readValues = (el: Element): AnnotateAdjustValues => {
    const computed = win ? win.getComputedStyle(el) : null
    const styles: Record<string, string> = {}

    for (const key of keys) {
      const value = computed ? computed.getPropertyValue(key).trim() : ''

      if (value) {
        styles[key] = value
      }
    }

    const text = plainText(el)

    return text === undefined ? { styles } : { styles, text }
  }

  const ownsText = (target: Target): boolean =>
    target.written !== null && target.el.children.length === 0 && (target.el.textContent || '') === target.written

  /** The page wrote over the preview's text: it is the page's again, never rewritten or restored. */
  const yieldText = (target: Target) => {
    if (target.written !== null && !ownsText(target)) {
      target.written = null
      target.original = null

      for (const layer of target.layers) {
        delete layer.text
      }
    }
  }

  const paint = (target: Target) => {
    const el = target.el as HTMLElement

    // A rerendered node is already gone with its overrides; never look for a stand-in.
    if (!el.isConnected) {
      return
    }

    yieldText(target)

    // Clear the shorthands too, then put back exactly the longhands the page had.
    for (const key of keys) {
      el.style.removeProperty(key)
    }

    for (const key of savedKeys) {
      const saved = target.inline[key]

      if (saved && saved.value) {
        el.style.setProperty(key, saved.value, saved.priority)
      } else {
        el.style.removeProperty(key)
      }
    }

    let text: string | undefined

    for (const layer of target.layers) {
      for (const name of Object.keys(layer.styles)) {
        el.style.setProperty(name, layer.styles[name], 'important')
      }

      if (layer.text !== undefined) {
        text = layer.text
      }
    }

    if (!target.hadStyle && !el.style.length) {
      el.removeAttribute('style')
    }

    if (text !== undefined) {
      if (target.written === null) {
        target.original = el.textContent || ''
      }

      if (el.textContent !== text) {
        el.textContent = text
      }

      target.written = text
    } else if (target.written !== null) {
      el.textContent = target.original
      target.written = null
      target.original = null
    }
  }

  /** Repaint after removing layers; an element with none left is forgotten. */
  const settle = (touched: Target[]) => {
    for (const target of touched) {
      paint(target)
    }

    targets = targets.filter(target => target.layers.length > 0)
  }

  const targetOf = (el: Element) => targets.find(target => target.el === el)

  // Synchronous, so the page never paints the bare element: saved tries stay on screen.
  const pristine = <T>(el: Element, look: () => T): T => {
    const target = targetOf(el)

    if (!target || !target.layers.length || !el.isConnected) {
      return look()
    }

    const layers = target.layers
    target.layers = []
    paint(target)

    try {
      return look()
    } finally {
      target.layers = layers
      paint(target)
    }
  }

  /** What the page itself shows: a second comment on a tried element starts from the page, not the try. */
  const pageValues = (el: Element) => pristine(el, () => readValues(el))

  const reject = (property: string): AnnotateAdjustResult => ({ ok: false, property, reason: 'rejected' })

  const check = (
    el: Element,
    target: Target | undefined,
    request: AnnotateAdjustRequest
  ): AnnotateAdjustResult | null => {
    const styles = request.styles || {}
    // The page's own parser decides what is a valid value; a detached node keeps the probe off-page.
    const probe = doc.createElement('div').style

    for (const name of Object.keys(styles)) {
      const value = String(styles[name] ?? '').trim()

      if (keys.indexOf(name) < 0) {
        return reject(name)
      }

      if (!value) {
        continue
      }

      probe.removeProperty(name)
      probe.setProperty(name, value)

      if (!valueShape.test(value) || blocked.test(value) || !probe.getPropertyValue(name)) {
        return reject(name)
      }
    }

    if (request.text !== undefined) {
      const editable = (target !== undefined && ownsText(target)) || plainText(el) !== undefined

      if (typeof request.text !== 'string' || request.text.length > textBudget || !editable) {
        return reject('text')
      }
    }

    return null
  }

  const adjust = (el: Element | null, request: AnnotateAdjustRequest): AnnotateAdjustResult => {
    if (!el) {
      return { ok: false, reason: 'no-element' }
    }

    if (!el.isConnected) {
      return { ok: false, reason: 'stale' }
    }

    let target = targetOf(el)

    if (target) {
      yieldText(target)
    }

    const refused = check(el, target, request)

    if (refused) {
      return refused
    }

    if (!target) {
      const style = (el as HTMLElement).style
      const inline: Target['inline'] = {}

      for (const key of savedKeys) {
        inline[key] = { priority: style.getPropertyPriority(key), value: style.getPropertyValue(key) }
      }

      target = { el, hadStyle: el.hasAttribute('style'), inline, layers: [], original: null, written: null }
      targets.push(target)
    }

    let draft = target.layers.find(layer => layer.number === null)

    if (!draft) {
      draft = { before: pageValues(el), number: null, styles: {} }
      target.layers.push(draft)
    }

    const styles: Record<string, string> = {}

    for (const name of Object.keys(request.styles || {})) {
      const value = String(request.styles[name] ?? '').trim()

      if (value) {
        styles[name] = value
      }
    }

    draft.styles = styles

    if (request.text === undefined) {
      delete draft.text
    } else {
      draft.text = request.text
    }

    paint(target)

    // The comment carries what the user asked for, never a computed read that a transition or `em` skews.
    const after: AnnotateAdjustValues = draft.text === undefined ? { styles } : { styles, text: draft.text }

    return { after, before: draft.before, ok: true }
  }

  const read = (el: Element | null): AnnotateAdjustValues | null => {
    if (!el || !el.isConnected) {
      return null
    }

    const target = targetOf(el)
    const draft = target ? target.layers.find(layer => layer.number === null) : undefined

    return draft ? draft.before : pageValues(el)
  }

  const commit = (number: number) => {
    const touched = targets.filter(target => target.layers.some(layer => layer.number === number))

    for (const target of touched) {
      target.layers = target.layers.filter(layer => layer.number !== number)
    }

    for (const target of targets) {
      for (const layer of target.layers) {
        if (layer.number === null) {
          layer.number = number
        }
      }
    }

    settle(touched)
  }

  const dropDraft = () => {
    const touched = targets.filter(target => target.layers.some(layer => layer.number === null))

    for (const target of touched) {
      target.layers = target.layers.filter(layer => layer.number !== null)
    }

    settle(touched)
  }

  const keepOnly = (numbers: number[]) => {
    const gone = (layer: Layer) => layer.number !== null && numbers.indexOf(layer.number) < 0
    const touched = targets.filter(target => target.layers.some(gone))

    for (const target of touched) {
      target.layers = target.layers.filter(layer => !gone(layer))
    }

    settle(touched)
  }

  const restoreAll = () => {
    const touched = targets

    for (const target of touched) {
      target.layers = []
    }

    settle(touched)
  }

  return { adjust, commit, dropDraft, keepOnly, pristine, read, restoreAll }
}
