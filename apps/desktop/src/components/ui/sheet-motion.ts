export const SHEET_ENTER_MS = 420
export const SHEET_EXIT_MS = 220
export const SHEET_SCRIM_ENTER_MS = 294
export const SHEET_SCRIM_EXIT_MS = 220
export const SHEET_CLOSE_BUTTON_LEAD_MS = 70

export const SHEET_ENTER_EASE = 'cubic-bezier(0.32, 0.72, 0, 1)'
export const SHEET_EXIT_EASE = 'cubic-bezier(0.4, 0, 1, 1)'

export const SHEET_LINE_DURATION_MS = 380
export const SHEET_LINE_BASE_DELAY_MS = 90
export const SHEET_LINE_STAGGER_STEP_MS = 35
export const SHEET_LINE_STAGGER_FACTOR = 0.75
export const SHEET_LINE_OFFSET_PX = 24

export const SHEET_WIPE_DURATION_MS = 800
export const SHEET_WIPE_DELAY_MS = 60
export const SHEET_WIPE_EASE = 'cubic-bezier(0.2, 0.6, 0.35, 1)'

export const SHEET_CLOSE_ENTER_MS = 220
export const SHEET_CLOSE_ENTER_DELAY_MS = 189
export const SHEET_CLOSE_ENTER_STROKE_GAP_MS = 60
export const SHEET_CLOSE_EXIT_FADE_MS = 180
export const SHEET_CLOSE_EXIT_STROKE_MS = 160
export const SHEET_CLOSE_EXIT_STROKE_GAP_MS = 30
export const SHEET_CLOSE_STROKE_LENGTH = 16

const LINE_SELECTOR = [
  '[data-slot="sheet-title"]',
  '[data-slot="sheet-description"]',
  '[data-slot="field"] > *',
  '[data-sheet-reveal="line"]',
  '[data-sheet-reveal="children"] > *',
  'details'
].join(', ')

const FOOTER_SELECTOR = '[data-slot="sheet-footer"], [data-sheet-footer]'
const SCROLL_SELECTOR = '[data-sheet-scroll]'

export interface CloseIconElements {
  strokes: readonly [SVGLineElement | null, SVGLineElement | null]
  svg: SVGSVGElement | null
}

export interface CloseIconMotionState {
  opacity: number
  strokeOffsets: readonly [number, number]
}

export interface SheetMotionState {
  opacity: number
  scrimOpacity: number
  tx: number
}

export interface SheetRevealTargets {
  footer: HTMLElement | null
  lines: HTMLElement[]
  scroll: HTMLElement | null
}

export interface SheetMotionSession {
  cancel: () => void
  isActive: () => boolean
}

/** The line, footer and wipe reveal. It outlives the panel's enter: a close mid-reveal freezes it where it
 *  is, a reopen mid-exit plays it on, and only a finished close or a fresh open drops it. */
export interface SheetReveal {
  cancel: () => void
  hold: () => void
  resume: () => void
}

const DRAWN_CLOSE_ICON: CloseIconMotionState = { opacity: 1, strokeOffsets: [0, 0] }

export function prefersReducedMotion(): boolean {
  return typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches === true
}

export function canAnimateSheet(element: HTMLElement | null): element is HTMLElement {
  return element !== null && typeof element.animate === 'function' && !prefersReducedMotion()
}

export function sheetLineDelayMs(index: number, lineCount: number): number {
  if (lineCount <= 1) {
    return SHEET_LINE_BASE_DELAY_MS
  }

  const clamped = Math.max(0, Math.min(index, lineCount - 1))
  const span = SHEET_LINE_STAGGER_STEP_MS * (lineCount - 1) * SHEET_LINE_STAGGER_FACTOR
  const progress = clamped / (lineCount - 1)
  const eased = 1 - (1 - progress) ** 2

  return SHEET_LINE_BASE_DELAY_MS + span * eased
}

export function parseTranslateX(transform: string): number {
  if (!transform || transform === 'none') {
    return 0
  }

  if (typeof DOMMatrix !== 'undefined') {
    try {
      const value = new DOMMatrix(transform).m41

      return Number.isFinite(value) ? value : 0
    } catch {
      // Fall back to regex parsing for non-standard transform strings.
    }
  }

  const m2d = /^matrix\(([^)]+)\)$/.exec(transform)

  if (m2d) {
    const value = Number.parseFloat(m2d[1]?.split(',')[4] ?? '0')

    return Number.isFinite(value) ? value : 0
  }

  const m3d = /^matrix3d\(([^)]+)\)$/.exec(transform)

  if (m3d) {
    const value = Number.parseFloat(m3d[1]?.split(',')[12] ?? '0')

    return Number.isFinite(value) ? value : 0
  }

  return 0
}

export function readSheetMotionState(sheet: HTMLElement, overlay: HTMLElement | null): SheetMotionState {
  const cs = getComputedStyle(sheet)
  const opacity = Number.parseFloat(cs.opacity)
  const scrimOpacity = overlay ? Number.parseFloat(getComputedStyle(overlay).opacity) : 0

  return {
    opacity: Number.isFinite(opacity) ? opacity : 1,
    scrimOpacity: Number.isFinite(scrimOpacity) ? scrimOpacity : 1,
    tx: parseTranslateX(cs.transform)
  }
}

export function readCloseIconState(closeIcon: CloseIconElements | null): CloseIconMotionState {
  if (!closeIcon?.svg) {
    return DRAWN_CLOSE_ICON
  }

  const svgOpacity = Number.parseFloat(getComputedStyle(closeIcon.svg).opacity)
  const readOffset = (line: SVGLineElement | null) => {
    if (!line) {
      return 0
    }

    const parsed = Number.parseFloat(getComputedStyle(line).strokeDashoffset)

    return Number.isFinite(parsed) ? parsed : 0
  }

  return {
    opacity: Number.isFinite(svgOpacity) ? svgOpacity : 1,
    strokeOffsets: [readOffset(closeIcon.strokes[0]), readOffset(closeIcon.strokes[1])]
  }
}

export function queryCloseIcon(content: HTMLElement): CloseIconElements | null {
  const svg = content.querySelector<SVGSVGElement>('[data-slot="sheet-close-icon"]')

  if (!svg) {
    return null
  }

  return {
    strokes: [
      svg.querySelector<SVGLineElement>('[data-sheet-close-stroke="0"]'),
      svg.querySelector<SVGLineElement>('[data-sheet-close-stroke="1"]')
    ],
    svg
  }
}

function hasAncestorInSet(element: HTMLElement, root: HTMLElement, kept: Set<HTMLElement>): boolean {
  let parent = element.parentElement

  while (parent && parent !== root) {
    if (kept.has(parent)) {
      return true
    }

    parent = parent.parentElement
  }

  return false
}

export function collectSheetRevealTargets(content: HTMLElement): SheetRevealTargets {
  const footer = content.querySelector<HTMLElement>(FOOTER_SELECTOR)
  const explicitScroll = content.querySelector<HTMLElement>(SCROLL_SELECTOR)
  const scroll = explicitScroll ?? (!footer ? content.querySelector<HTMLElement>('[data-slot="sheet-header"]') : null)

  const lines: HTMLElement[] = []
  const kept = new Set<HTMLElement>()

  for (const candidate of content.querySelectorAll<HTMLElement>(LINE_SELECTOR)) {
    if (candidate.classList.contains('sr-only') || candidate.hasAttribute('hidden') || candidate.closest('[hidden]')) {
      continue
    }

    // Radix keeps a hidden native control beside its own for form submits: never a line the reader sees.
    if (candidate.matches('select[aria-hidden="true"], input[aria-hidden="true"]')) {
      continue
    }

    if (footer && (candidate === footer || footer.contains(candidate))) {
      continue
    }

    const closedDetails = candidate.closest('details:not([open])')

    if (closedDetails && closedDetails !== candidate && candidate.tagName !== 'SUMMARY') {
      continue
    }

    if (hasAncestorInSet(candidate, content, kept)) {
      continue
    }

    kept.add(candidate)
    lines.push(candidate)
  }

  return { footer, lines, scroll }
}

function runAnimation(
  animations: Animation[],
  element: Element | null | undefined,
  keyframes: Keyframe[],
  options: KeyframeAnimationOptions
): Animation | null {
  if (!element || typeof element.animate !== 'function') {
    return null
  }

  const animation = element.animate(keyframes, options)
  animations.push(animation)

  return animation
}

function createSession(animations: Animation[], onCleanup?: () => void): SheetMotionSession {
  let canceled = false

  return {
    cancel: () => {
      if (canceled) {
        return
      }

      canceled = true
      onCleanup?.()

      for (const animation of animations) {
        animation.cancel()
      }
    },
    isActive: () => !canceled && animations.some(animation => animation.playState === 'running')
  }
}

function closeIconDrawn(state: CloseIconMotionState): boolean {
  return state.opacity >= 1 && state.strokeOffsets.every(offset => offset <= 0)
}

/** Animate the × from `from` to `to`, so every open and close picks it up exactly where it is. */
function animateCloseIcon(
  animations: Animation[],
  closeIcon: CloseIconElements,
  from: CloseIconMotionState,
  to: CloseIconMotionState,
  options: KeyframeAnimationOptions,
  strokeGapMs = 0
) {
  runAnimation(animations, closeIcon.svg, [{ opacity: from.opacity }, { opacity: to.opacity }], options)

  closeIcon.strokes.forEach((stroke, index) => {
    runAnimation(
      animations,
      stroke,
      [{ strokeDashoffset: from.strokeOffsets[index] }, { strokeDashoffset: to.strokeOffsets[index] }],
      { ...options, delay: (options.delay ?? 0) + index * strokeGapMs }
    )
  })
}

export interface StartSheetEnterOptions {
  closeIcon: CloseIconElements | null
  content: HTMLElement
  /** The panel's live state when the open interrupts an exit; null for a fresh open from off-screen. */
  from: SheetMotionState | null
  /** The ×'s live state when the open interrupts an exit. */
  fromClose: CloseIconMotionState | null
  overlay: HTMLElement | null
}

/** The panel, scrim and ×. The lines and wipe are `startSheetReveal`'s, so they survive an interruption. */
export function startSheetEnter({
  closeIcon,
  content,
  from,
  fromClose,
  overlay
}: StartSheetEnterOptions): SheetMotionSession {
  const animations: Animation[] = []

  const sheetFrom: Keyframe = from
    ? { opacity: from.opacity, transform: `translateX(${from.tx}px)` }
    : { opacity: 0, transform: 'translateX(100%)' }

  runAnimation(animations, content, [sheetFrom, { opacity: 1, transform: 'translateX(0)' }], {
    duration: SHEET_ENTER_MS,
    easing: SHEET_ENTER_EASE,
    fill: 'backwards'
  })

  runAnimation(animations, overlay, [{ opacity: from ? from.scrimOpacity : 0 }, { opacity: 1 }], {
    duration: SHEET_SCRIM_ENTER_MS,
    easing: 'ease-out',
    fill: 'backwards'
  })

  if (closeIcon?.svg) {
    if (!from) {
      const hidden: CloseIconMotionState = {
        opacity: 0,
        strokeOffsets: [SHEET_CLOSE_STROKE_LENGTH, SHEET_CLOSE_STROKE_LENGTH]
      }

      animateCloseIcon(
        animations,
        closeIcon,
        hidden,
        DRAWN_CLOSE_ICON,
        { delay: SHEET_CLOSE_ENTER_DELAY_MS, duration: SHEET_CLOSE_ENTER_MS, easing: 'ease-out', fill: 'backwards' },
        SHEET_CLOSE_ENTER_STROKE_GAP_MS
      )
    } else if (fromClose && !closeIconDrawn(fromClose)) {
      animateCloseIcon(animations, closeIcon, fromClose, DRAWN_CLOSE_ICON, {
        duration: SHEET_CLOSE_ENTER_MS,
        easing: 'ease-out'
      })
    }
  }

  return createSession(animations)
}

export function startSheetReveal(content: HTMLElement): SheetReveal {
  const animations: Animation[] = []
  const { footer, lines, scroll } = collectSheetRevealTargets(content)

  const animateLine = (element: HTMLElement, index: number, delay: number) => {
    element.style.setProperty('--sheet-reveal-index', String(index))
    element.style.setProperty('--sheet-reveal-delay', `${delay}ms`)
    runAnimation(
      animations,
      element,
      [
        { opacity: 0, transform: `translateX(${SHEET_LINE_OFFSET_PX}px)` },
        { opacity: 1, transform: 'translateX(0)' }
      ],
      {
        delay,
        duration: SHEET_LINE_DURATION_MS,
        easing: SHEET_ENTER_EASE,
        fill: 'backwards'
      }
    )
  }

  lines.forEach((line, index) => {
    animateLine(line, index, sheetLineDelayMs(index, lines.length))
  })

  if (footer) {
    const footerIndex = Math.max(0, lines.length - 1)
    animateLine(footer, footerIndex, sheetLineDelayMs(footerIndex, lines.length))
  }

  const clearWipe = () => {
    if (scroll) {
      delete scroll.dataset.sheetWiping
    }
  }

  if (scroll) {
    scroll.dataset.sheetWiping = 'true'
    const wipeAnimation = runAnimation(animations, scroll, [{ '--wipe': '0%' }, { '--wipe': '140%' }], {
      delay: SHEET_WIPE_DELAY_MS,
      duration: SHEET_WIPE_DURATION_MS,
      easing: SHEET_WIPE_EASE,
      fill: 'backwards'
    })

    if (wipeAnimation) {
      wipeAnimation.onfinish = clearWipe
      wipeAnimation.oncancel = clearWipe
    } else {
      clearWipe()
    }
  }

  const session = createSession(animations, clearWipe)
  // Only what was still running: play() on a finished animation would rewind it to hidden.
  let held: Animation[] = []

  return {
    cancel: () => {
      held = []
      session.cancel()
    },
    hold: () => {
      held = animations.filter(animation => animation.playState === 'running')

      for (const animation of held) {
        animation.pause()
      }
    },
    resume: () => {
      for (const animation of held) {
        animation.play()
      }

      held = []
    }
  }
}

export interface StartSheetExitOptions {
  closeIcon: CloseIconElements | null
  content: HTMLElement
  from: SheetMotionState
  fromClose: CloseIconMotionState | null
  onFinish: () => void
  overlay: HTMLElement | null
  viaCloseButton: boolean
}

export function startSheetExit({
  closeIcon,
  content,
  from,
  fromClose,
  onFinish,
  overlay,
  viaCloseButton
}: StartSheetExitOptions): SheetMotionSession {
  const animations: Animation[] = []
  let settled = false
  let canceled = false

  const finishOnce = () => {
    if (settled || canceled) {
      return
    }

    settled = true
    onFinish()
  }

  const lead = viaCloseButton ? SHEET_CLOSE_BUTTON_LEAD_MS : 0
  const closeFrom = fromClose ?? DRAWN_CLOSE_ICON

  if (closeIcon?.svg && viaCloseButton) {
    runAnimation(animations, closeIcon.svg, [{ opacity: closeFrom.opacity }, { opacity: 0 }], {
      duration: SHEET_CLOSE_EXIT_FADE_MS,
      easing: 'ease-in',
      fill: 'forwards'
    })

    closeIcon.strokes.forEach((stroke, index) => {
      runAnimation(
        animations,
        stroke,
        [{ strokeDashoffset: closeFrom.strokeOffsets[index] }, { strokeDashoffset: SHEET_CLOSE_STROKE_LENGTH }],
        {
          delay: index * SHEET_CLOSE_EXIT_STROKE_GAP_MS,
          duration: SHEET_CLOSE_EXIT_STROKE_MS,
          easing: 'ease-in',
          fill: 'both'
        }
      )
    })
  } else if (closeIcon?.svg && !closeIconDrawn(closeFrom)) {
    // Escape or the scrim mid-draw: keep the × as drawn so far instead of snapping it complete.
    animateCloseIcon(animations, closeIcon, closeFrom, closeFrom, { duration: SHEET_EXIT_MS, fill: 'forwards' })
  }

  const width = content.offsetWidth || content.getBoundingClientRect().width
  const exitTargetX = width > 0 ? `translateX(${width}px)` : 'translateX(100%)'

  const exitAnimation = runAnimation(
    animations,
    content,
    [
      { opacity: from.opacity, transform: `translateX(${from.tx}px)` },
      { opacity: 0, transform: exitTargetX }
    ],
    {
      delay: lead,
      duration: SHEET_EXIT_MS,
      easing: SHEET_EXIT_EASE,
      fill: 'both'
    }
  )

  runAnimation(animations, overlay, [{ opacity: from.scrimOpacity }, { opacity: 0 }], {
    delay: lead,
    duration: SHEET_SCRIM_EXIT_MS,
    easing: 'ease-in',
    fill: 'both'
  })

  if (exitAnimation) {
    exitAnimation.onfinish = finishOnce
    exitAnimation.oncancel = finishOnce
  } else {
    finishOnce()
  }

  return {
    cancel: () => {
      if (canceled) {
        return
      }

      canceled = true

      for (const animation of animations) {
        animation.cancel()
      }
    },
    isActive: () => !canceled && animations.some(animation => animation.playState === 'running')
  }
}
