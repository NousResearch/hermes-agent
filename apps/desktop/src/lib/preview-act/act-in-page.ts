/**
 * PREVIEW ACT ENGINE — the one function that performs an interaction inside a
 * page, so the agent can drive the in-app browser instead of only reading it.
 *
 * `elements` hands back an inventory of what can be interacted with, each under
 * a durable handle that says what it is — `btn-sign-in`, `inp-email` — and
 * parks the matching nodes on a holder. Every other verb resolves its target
 * from that holder. Once the agent has a baseline for a page, later looks
 * answer with a delta instead of the whole inventory (see `survey`).
 *
 * SELF-CONTAINMENT, and why the helpers arrive as an argument.
 *
 * The core is injected into the guest page as source, where module scope does
 * not exist: a single free identifier is a ReferenceError on every call, which
 * Electron reports only as "Script failed to execute". That much has always
 * been true. The subtler half is that the renderer build MINIFIES, so an
 * imported binding named here would be renamed to something the injected
 * prelude never declared — and it would break in packaged builds only, staying
 * green in dev and in tests. So the core names nothing it does not receive:
 * `kit` carries the naming, visibility, identity and aiming helpers, and
 * `actEngineSource` is what assembles them into one injectable string.
 *
 * `actInPage` below is the ordinary in-process entry point. It is NOT
 * stringified and is free to import.
 */

import { secretKit } from '../preview-secret'

import { aimKit } from './aim'
import type { AimKit } from './aim'
import { clickOnlyKit } from './click-only'
import { dropdownKit } from './dropdown'
import type { DropdownKit } from './dropdown'
import { identityKit } from './identity'
import type { IdentityKit } from './identity'
import { namingKit } from './naming'
import type { NamingKit } from './naming'
import { sightKit } from './sight'
import type { SightKit } from './sight'
import { spotsKit } from './spots'
import { targetsKit } from './targets'
import type { TargetsKit } from './targets'
import type {
  PreviewActAction,
  PreviewActBinding,
  PreviewActDelta,
  PreviewActHolder,
  PreviewActResult,
  PreviewElement,
  PreviewElementChange
} from './types'
import { visibilityKit } from './visibility'
import type { VisibilityKit } from './visibility'

export type {
  PreviewActAction,
  PreviewActBinding,
  PreviewActDelta,
  PreviewActHolder,
  PreviewActResult,
  PreviewElement,
  PreviewElementChange
} from './types'

/** Everything the core needs that it cannot define for itself. */
export interface ActKit {
  aim: AimKit
  dropdown: DropdownKit
  identity: IdentityKit
  naming: NamingKit
  sight: SightKit
  targets: TargetsKit
  visibility: VisibilityKit
}

/** Assemble the kits for one document. Used in-process; the guest page gets
 *  the same factories through `actEngineSource`. */
export function buildActKit(doc: Document): ActKit {
  const secrets = secretKit()
  const naming = namingKit(doc, secrets)
  const visibility = visibilityKit(doc, doc.defaultView, secrets, spotsKit)

  const dropdown = dropdownKit(doc, secrets)
  const targets = targetsKit(doc, secrets, visibility)

  return {
    aim: aimKit(doc, secrets, naming, visibility, targets),
    dropdown,
    identity: identityKit(naming),
    naming,
    sight: sightKit(doc, secrets, naming, visibility, dropdown, clickOnlyKit(naming, secrets, visibility), targets),
    targets,
    visibility
  }
}

/** Run one action against `doc`, resolving refs through `holder`. */
export function actInPage(doc: Document, holder: PreviewActHolder, action: PreviewActAction): PreviewActResult {
  return actInPageCore(doc, holder, action, buildActKit(doc))
}

/** The injectable core. Everything it touches is a parameter — see the
 *  self-containment note above. */
export function actInPageCore(
  doc: Document,
  holder: PreviewActHolder,
  action: PreviewActAction,
  kit: ActKit
): PreviewActResult {
  const { anchorOf, labelOf, stableOf } = kit.naming
  const { affinity, coin, shifted } = kit.identity
  const { bring, live, place, visible } = kit.visibility

  holder.live = live
  holder.place = place

  // Declared inside, not at module scope: this body is stringified and eval'd
  // in the guest page, where a module-level constant is simply not defined.
  const maxElements = 120
  // A page that keeps making and dropping controls must not grow this for ever.
  const maxGone = 200
  // How alike a remembered element and a fresh one have to be before the
  // handle moves across. Below it we mint a new handle instead: a re-render
  // costing the agent a re-read is a cheap mistake, and a handle silently
  // pointing at the wrong button is not.
  const rebindBar = 0.6
  const win = doc.defaultView
  const here = doc.location ? doc.location.href : ''

  // Passing 'smooth' explicitly OVERRIDES the user's OS-level reduce-motion
  // setting, so ask before animating over someone who opted out.
  const still = !!(win && win.matchMedia && win.matchMedia('(prefers-reduced-motion: reduce)').matches)
  const glide: ScrollBehavior = still ? 'auto' : 'smooth'

  /** Bring a remembered element up to date with how it reads now, and answer
   *  with what moved since the agent last heard about it. */
  const refresh = (bound: PreviewActBinding, entry: PreviewElement) => {
    const moved = shifted(bound, entry)

    bound.label = entry.label
    bound.name = entry.label || entry.value || ''
    bound.off = !!entry.disabled
    bound.options = kit.dropdown.keyOf(entry.options)
    bound.value = entry.value || ''

    return moved
  }

  /** Note which selectors this answer tells the agent, and which it was told
   *  for controls of `book` that are no longer among the `kept`. */
  const tell = (book: PreviewActBinding[], kept: PreviewActBinding[], entries: PreviewElement[]) => {
    const told = new Map(entries.map(entry => [entry.ref, entry.selector]))
    const current = Array.from(told.values())

    const left = book
      .filter(bound => bound.selector && bound.home && kept.indexOf(bound) === -1)
      .map(bound => ({ home: new WeakRef(bound.home!), selector: bound.selector! }))

    // One that now fits a twin as well is still what its control goes by.
    for (const bound of kept) {
      bound.selector = told.get(bound.ref) || bound.selector
    }

    holder.gone = (holder.gone || [])
      .concat(left)
      .filter(one => current.indexOf(one.selector) === -1)
      .slice(-maxGone)
  }

  /** Look at the page and say what is there — or, once there is something to
   *  compare against, only what moved.
   *
   *  Re-sending the whole inventory every action is what took a ten-step
   *  session from 45k to 85k tokens of context: the page barely changes between
   *  a scroll and a click, and the agent was being charged for a fresh copy of
   *  it each time. */
  const survey = (max: number): PreviewActResult => {
    // A navigation is a different page. Every handle on the old one is retired
    // rather than rebound onto whatever now sits in the same place.
    const fresh = holder.url !== here

    if (fresh) {
      holder.book = []
      holder.coined = {}
      holder.gone = []
    }

    const book = holder.book || (holder.book = [])
    const coined = holder.coined || (holder.coined = {})
    const seen = kit.sight.look(max)

    holder.nodes = seen.nodes
    holder.field = seen.field

    const claimed: Record<string, boolean> = {}
    const kept: PreviewActBinding[] = []
    const added: PreviewElement[] = []
    const changed: PreviewElementChange[] = []
    const rebound: string[] = []
    const known = new Map<Element, PreviewActBinding>()
    const waiting: number[] = []
    let same = 0

    for (const bound of book) {
      known.set(bound.el, bound)
    }

    // Pass one: the element object itself is still the one we remember. Free,
    // and it is what happens on a scroll, a hover, and most clicks.
    for (let i = 0; i < seen.elements.length; i++) {
      const entry = seen.elements[i]
      const bound = known.get(seen.nodes[i])

      if (!bound) {
        waiting.push(i)

        continue
      }

      const moved = refresh(bound, entry)

      entry.ref = bound.ref
      claimed[bound.ref] = true
      kept.push(bound)

      if (!moved) {
        same++

        continue
      }

      changed.push(moved)
    }

    // Pass two: whatever is left either replaced something (a framework threw
    // the node away and built a new one) or is genuinely new. The pool is only
    // the handles whose element is GONE, which is both the correct candidate
    // set and a small one.
    const pool = book.filter(bound => !claimed[bound.ref] && !live(bound.el))

    for (const i of waiting) {
      const entry = seen.elements[i]
      const el = seen.nodes[i]

      const now: PreviewActBinding = {
        el,
        home: el.getRootNode(),
        label: entry.label,
        name: entry.label || entry.value || '',
        off: !!entry.disabled,
        options: kit.dropdown.keyOf(entry.options),
        path: anchorOf(el),
        ref: '',
        role: entry.role,
        stable: stableOf(el),
        value: entry.value || ''
      }

      let best: PreviewActBinding | undefined
      let score = 0

      for (const bound of pool) {
        if (claimed[bound.ref]) {
          continue
        }

        const rung = affinity(bound, now)

        // Strictly better, so a tie goes to whichever candidate the page put
        // first and the same page twice re-binds the same way.
        if (rung >= rebindBar && rung > score) {
          best = bound
          score = rung
        }
      }

      if (best) {
        // Same handle, new node. Reported as one word rather than a removal
        // and an addition, because the agent's handle still works. Whatever
        // reads differently on the new node is reported as a change too, such
        // as the choices of a dropdown the page rebuilt.
        const moved = refresh(best, entry)

        if (moved) {
          changed.push(moved)
        }

        entry.ref = best.ref
        best.el = el
        best.path = now.path
        best.stable = now.stable
        claimed[best.ref] = true
        kept.push(best)
        rebound.push(best.ref)

        continue
      }

      now.ref = coin(coined, entry.role, now.name)
      entry.ref = now.ref
      claimed[now.ref] = true
      kept.push(now)
      added.push(entry)
    }

    // A handle nobody claimed is gone ONLY if its element really left. One that
    // is still on the page but fell past `max` keeps working and is simply not
    // mentioned — saying "removed" about something the agent can still click
    // would be worse than saying nothing.
    const removed: string[] = []

    for (const bound of book) {
      if (claimed[bound.ref]) {
        continue
      }

      if (live(bound.el) && visible(bound.el)) {
        kept.push(bound)

        continue
      }

      removed.push(bound.ref)
    }

    holder.book = kept
    holder.url = here

    // The delta has to actually be cheaper. When half the page is new there is
    // nothing to reuse, and a delta is then just the inventory with extra
    // framing around it.
    const churn = added.length + changed.length

    if (fresh || action.full || churn * 2 >= seen.elements.length) {
      tell(book, kept, seen.elements)

      return { elements: seen.elements, success: true }
    }

    tell(book, kept, added)

    const delta: PreviewActDelta = { same }

    if (added.length) {
      delta.added = added
    }

    if (changed.length) {
      delta.changed = changed
    }

    if (removed.length) {
      delta.removed = removed
    }

    if (rebound.length) {
      delta.rebound = rebound
    }

    return { delta, success: true }
  }

  /** Resolve the action's target: a handle from the book, else a selector. */
  const resolve = (): { el?: Element; error?: string } => {
    const ref = (action.ref || '').trim()

    if (ref) {
      if (holder.url !== here) {
        return {
          error:
            'The page navigated since the last snapshot, so ' + ref + ' no longer points anywhere. Call elements again.'
        }
      }

      const bound = (holder.book || []).filter(entry => entry.ref === ref)[0]

      if (!bound) {
        return { error: 'Unknown element ' + ref + '. Call elements to get current refs.' }
      }

      if (!live(bound.el)) {
        return { error: ref + ' has been removed from the page since the last snapshot. Call elements again.' }
      }

      return { el: bound.el }
    }

    const selector = (action.selector || '').trim()

    if (!selector) {
      return { error: 'Pass a ref from elements, or a CSS selector.' }
    }

    return kit.targets.pick(selector, holder)
  }

  const describe = (el: Element) => {
    const label = labelOf(el)

    return el.tagName.toLowerCase() + (label ? ' "' + label + '"' : '')
  }

  const answer = (result: PreviewActResult): PreviewActResult => ({
    ...result,
    title: doc.title || '',
    url: doc.location ? doc.location.href : ''
  })

  const fail = (error: string) => answer({ error, success: false })
  /** upload: read the payload, pick the file input, set native `files`, and fire
   *  input+change (a dropzone with no input inside gets `drop` instead). */
  const upload = (): PreviewActResult => {
    const f = action.file

    if (!f || !f.b64) {
      return fail('upload needs a file payload: pass path to drive_preview upload.')
    }

    let bin: string

    try {
      bin = atob(f.b64)
    } catch {
      return fail('upload: the file payload is not valid base64.')
    }

    const bytes = new Uint8Array(bin.length)

    for (let i = 0; i < bin.length; i++) {
      bytes[i] = bin.charCodeAt(i)
    }

    const file = new File([bytes], f.name || 'file', { type: f.type || 'application/octet-stream' })
    const dt = new DataTransfer()

    dt.items.add(file)

    const target = action.ref || action.selector ? resolve() : {}

    if (target.error) {
      return fail(target.error)
    }

    // An input[type=file] is the target itself; a row/dropzone selector finds the
    // input inside. Several inside (a page's autofill hook plus its real field)
    // means the LAST one — the form's own field. Bare: the first on the page.
    let input: HTMLInputElement | null = null

    if (target.el) {
      if (target.el.tagName === 'INPUT' && (target.el as HTMLInputElement).type === 'file') {
        input = target.el as HTMLInputElement
      } else {
        const inside = target.el.querySelectorAll('input[type=file]')

        if (inside.length) {
          input = inside[inside.length - 1] as HTMLInputElement
        }
      }
    } else {
      input = doc.querySelector('input[type=file]')
    }

    if (!input) {
      // A dropzone with no input inside still takes the file through `drop`.
      const zone = target.el as HTMLElement | undefined

      if (zone && typeof DragEvent === 'function') {
        zone.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: dt }))

        return answer({ acted: 'dropped ' + file.name + ' on ' + describe(zone), success: true })
      }

      return fail(target.el ? describe(target.el) + ' has no file input inside it.' : 'No input[type=file] on the page.')
    }

    // Assign native `files` (React's onChange reads event.target.files), then
    // input+change — what file widgets listen to. No OS picker ever opens.
    try {
      input.files = dt.files
    } catch {
      // jsdom's files setter wants a real FileList; the guest page never throws.
      Object.defineProperty(input, 'files', { configurable: true, value: dt.files })
    }

    input.dispatchEvent(new Event('input', { bubbles: true, composed: true }))
    input.dispatchEvent(new Event('change', { bubbles: true, composed: true }))

    return answer({ acted: 'attached ' + file.name + ' to ' + describe(input), success: true })
  }

  /** scroll: `ref`/`selector` scrolls that box, bare scrolls the page. */
  const scroll = (): PreviewActResult => {
    const target = action.ref || action.selector ? resolve() : {}

    if (target.error) {
      return fail(target.error)
    }

    const scroller = (target.el as HTMLElement | undefined) || null
    const page = Math.round((win ? win.innerHeight : 800) * 0.9)
    const by = action.to === 'top' ? -1e7 : action.to === 'bottom' ? 1e7 : (action.amount ?? page)

    if (scroller) {
      scroller.scrollBy({ behavior: glide, top: by })
    } else if (win) {
      win.scrollBy({ behavior: glide, top: by })
    }

    return answer({ acted: scroller ? 'scrolled ' + describe(scroller) : 'scrolled the page', success: true })
  }

  /** Where to point at `el`, for pointer events that read position: in its own
   *  document's viewport, as they are dispatched there. */
  const pointAt = (el: Element) => {
    const { own } = kit.aim.aimAt(el)

    return { clientX: own.x, clientY: own.y }
  }

  /** Press Enter in a control and submit the form it belongs to. */
  const submitFrom = (el: HTMLElement) => {
    // Synthetic KeyboardEvent — keyCode and which are read-only on
    // constructed events (always 0) unless set via defineProperty.
    // Many React input components (DeepSeek, ChatZhipu, Kimi) still
    // check keyCode === 13 for Enter; 0 means the event never reaches
    // the submit handler (#98048).
    const enter = {
      bubbles: true,
      cancelable: true,
      code: 'Enter',
      composed: true,
      key: 'Enter',
      keyCode: 13,
      which: 13
    } as KeyboardEventInit

    el.dispatchEvent(new KeyboardEvent('keydown', enter))
    el.dispatchEvent(new KeyboardEvent('keyup', enter))

    const form = (el as HTMLInputElement).form

    if (form) {
      if (form.requestSubmit) {
        form.requestSubmit()
      } else {
        form.submit()
      }
    }
  }

  if (action.kind === 'elements') {
    const looked = survey(Math.max(1, Math.min(action.max || maxElements, maxElements)))
    const empty = !looked.delta && !(looked.elements || []).length

    return answer({
      ...looked,
      note: kit.targets.missing(empty)
    })
  }

  if (action.kind === 'scroll') {
    return scroll()
  }

  if (action.kind === 'upload') {
    return upload()
  }

  const target = resolve()

  if (target.error || !target.el) {
    return fail(target.error || 'No target.')
  }

  const el = target.el as HTMLElement

  // Park the target where the watch overlay can find it, before anything can
  // fail — a ring around the thing that turned out to be disabled is exactly
  // the feedback someone watching wants.
  holder.aimed = el

  // 'locate' is the look-before-you-act half of an action: it brings the target
  // on screen and names it, so the overlay has something to draw while the real
  // verb is still a beat away.
  if (action.kind === 'locate') {
    bring(el)

    if (action.focus) {
      el.focus()
    }

    const spot = kit.aim.aimAt(el)
    const tag = el.tagName

    return answer({
      acted: 'looking at ' + describe(el),
      // Reported, not refused: a key press needs no pointer.
      blocked: spot.blocked,
      point: { x: spot.x, y: spot.y },
      success: true,
      tag,
      // Real typing starts with a select-all to clear the field. On anything
      // that is not a field that gesture selects the paragraph under it
      // instead, which is how the agent ended up highlighting whole pages.
      typable: tag === 'TEXTAREA' || tag === 'INPUT' || el.isContentEditable === true
    })
  }

  // Instant, unlike the `scroll` verb above. Getting a target on screen is
  // plumbing for the click that follows, not something anyone asked to watch —
  // and every millisecond of it is time the caller spends waiting for the page
  // to stop moving before it can aim real input at a fixed coordinate.
  bring(el)

  // Hovering a disabled control is allowed — a disabled button with a tooltip
  // explaining WHY is exactly the thing worth hovering.
  if (action.kind === 'hover') {
    // `composed`, as for real input: listeners above a shadow root hear it.
    const init = { bubbles: true, cancelable: true, composed: true, ...pointAt(el) }

    if (typeof PointerEvent === 'function') {
      el.dispatchEvent(new PointerEvent('pointerover', init))
      el.dispatchEvent(new PointerEvent('pointermove', init))
    }

    el.dispatchEvent(new MouseEvent('mouseover', init))
    el.dispatchEvent(new MouseEvent('mousemove', init))

    return answer({ acted: 'hovered over ' + describe(el), success: true })
  }

  if ((el as HTMLInputElement).disabled) {
    return fail(describe(el) + ' is disabled.')
  }

  if (action.kind === 'click') {
    const init = { bubbles: true, cancelable: true, composed: true, ...pointAt(el) }

    // Frameworks bind to the pointer/mouse pair as often as to click itself, so
    // replay the whole sequence; el.click() then runs the native activation
    // (following a link, toggling a checkbox, submitting a form) that a bare
    // synthetic MouseEvent would leave to chance.
    if (typeof PointerEvent === 'function') {
      el.dispatchEvent(new PointerEvent('pointerdown', init))
      el.dispatchEvent(new PointerEvent('pointerup', init))
    }

    el.dispatchEvent(new MouseEvent('mousedown', init))
    el.dispatchEvent(new MouseEvent('mouseup', init))
    el.click()

    return answer({ acted: 'clicked ' + describe(el), success: true })
  }

  if (action.kind === 'type') {
    const text = action.text ?? ''
    const name = describe(el)
    let acted = 'typed into ' + name

    const editable = el.isContentEditable || (el.getAttribute('contenteditable') ?? 'false') !== 'false'

    // Each branch focuses for itself: a dropdown first settles what may be said
    // about it, since the page can react to the focus.
    if (editable) {
      el.focus()

      // contenteditable rich-text editors (Lexical, ProseMirror, Draft —
      // used by DeepSeek, ChatZhipu, Kimi) ignore plain DOM writes because
      // their internal model never sees a `beforeinput`/`insertText`
      // composition.  Use document.execCommand('insertText') which fires the
      // real editing pipeline the frameworks subscribe to (#98048).
      // ExecCommand is still supported in Chromium webviews (Electron ≥ 33).
      try {
        el.ownerDocument.execCommand('insertText', false, text.replace(/\r\n?/g, '\n'))
      } catch {
        // Fallback: direct textContent write + explicit InputEvent for
        // environments where execCommand fails (about:blank, some sandboxed
        // pages).
        el.textContent = text
        const init = { data: text, inputType: 'insertText', bubbles: true, composed: true }
        el.dispatchEvent(new InputEvent('input', init))
      }
    } else if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') {
      el.focus()

      // Assign through the prototype's setter: React (and anything else that
      // tracks the DOM value) shadows `value` with its own accessor and ignores
      // an input event whose value it thinks it already wrote, so a plain
      // `el.value = …` types into a field that snaps back on the next render.
      const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype
      const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set

      if (setter) {
        setter.call(el, text)
      } else {
        ;(el as HTMLInputElement).value = text
      }
    } else if (el.tagName === 'SELECT') {
      const picked = kit.dropdown.choose(el, text)

      if ('error' in picked) {
        return fail(picked.error)
      }

      acted = 'chose ' + picked.chosen + ' in ' + name
    } else {
      el.focus()

      return fail(describe(el) + ' is not a text field.')
    }

    // A dropdown has already told the page, and only if the choice moved.
    if (el.tagName !== 'SELECT') {
      el.dispatchEvent(new InputEvent('input', { data: text, inputType: 'insertText', bubbles: true, composed: true }))
      el.dispatchEvent(new Event('change', { bubbles: true }))
    }

    if (action.submit) {
      submitFrom(el)
    }

    return answer({ acted: acted + (action.submit ? ' and submitted' : ''), success: true })
  }

  if (action.kind === 'press') {
    const key = action.key || ''

    if (!key) {
      return fail('Pass the key to press, e.g. "Enter" or "Escape".')
    }

    // A printable key on the page root is a shortcut, not text entry. Named
    // keys (Enter, Escape, arrows) stay allowed; the caller opts in for the
    // rest.
    const root = el.tagName === 'BODY' || el.tagName === 'HTML'

    if (key.length === 1 && root && action.allowShortcut !== true) {
      return fail(
        'Refused to press a printable key on ' +
          el.tagName +
          '. That would be a page shortcut; pass allowShortcut to opt in.'
      )
    }

    const code = key.length === 1 ? 'Key' + key.toUpperCase() : key
    const init = { bubbles: true, cancelable: true, code, composed: true, key }

    el.focus()
    el.dispatchEvent(new KeyboardEvent('keydown', init))
    el.dispatchEvent(new KeyboardEvent('keyup', init))

    return answer({ acted: 'pressed ' + key + ' on ' + describe(el), success: true })
  }

  return fail('Unknown action: ' + String(action.kind))
}

/** The engine as one injectable expression: `function (doc, holder, action)`.
 *
 *  The factories are stringified together so the core's `kit` is built
 *  inside the guest page, out of sources that travelled with it. This is the
 *  ONLY supported way to get the engine's source — taking `.toString()` of any
 *  one piece yields a function whose helpers are not defined, which fails at
 *  call time rather than at injection. */
export function actEngineSource(): string {
  return `(function (doc, holder, action) {
  var secrets = (${secretKit.toString()})();
  var naming = (${namingKit.toString()})(doc, secrets);
  var visibility = (${visibilityKit.toString()})(doc, doc.defaultView, secrets, ${spotsKit.toString()});
  var dropdown = (${dropdownKit.toString()})(doc, secrets);
  var clickOnly = (${clickOnlyKit.toString()})(naming, secrets, visibility);
  var targets = (${targetsKit.toString()})(doc, secrets, visibility);
  var kit = {
    aim: (${aimKit.toString()})(doc, secrets, naming, visibility, targets),
    dropdown: dropdown,
    naming: naming,
    identity: (${identityKit.toString()})(naming),
    sight: (${sightKit.toString()})(doc, secrets, naming, visibility, dropdown, clickOnly, targets),
    targets: targets,
    visibility: visibility
  };
  return (${actInPageCore.toString()})(doc, holder, action, kit);
})`
}
