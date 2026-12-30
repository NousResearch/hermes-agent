/**
 * Which fields of a Browser page are, or were, password boxes: what the agent
 * must not read even while the page shows them as plain text.
 *
 * "Show password" makes the box `type=text` or puts a text field in its place,
 * and a page can do that before the agent first looks at it. By then nothing in
 * the page tells that field from any other. The preload is there from the
 * start, so it takes note.
 *
 * The engine asks from the page's own world (`wasPasswordBox` in
 * src/lib/preview-secret.ts): a cancelable event on the field, cancelled when
 * the answer is yes. It goes no further than this listener, so the page's own
 * do not hear it. A page that asks learns only about fields it can read anyway.
 *
 * Cost: nothing here runs as a page grows. It hears of `type` changes only, and
 * looks for password boxes when the user presses or moves the focus.
 */

/** Mirrored in src/lib/preview-secret.ts: neither side can import the other. */
const PASSWORD_QUESTION = 'hermes-was-password'

/** Shorter contents are in other fields by chance: a one-digit code box and a quantity. */
const TELLING_LENGTH = 4
const MOST_HELD = 100

type Tree = Document | ShadowRoot

const isPasswordBox = (node: Node): node is HTMLInputElement =>
  (node as Element).localName === 'input' && (node as HTMLInputElement).type === 'password'

export function installGuestPasswords(top: Window): void {
  const boxes = new WeakSet<Node>()
  // Per parent, the password boxes in it by id or name: a framework that swaps
  // one for a text field puts that in the same place under the same name.
  const places = new WeakMap<Node, Map<string, WeakRef<Node>>>()
  // What password boxes held, for a text field that shows the same.
  const held = new Set<string>()
  const known = new WeakSet<Tree>()
  let trees: WeakRef<Tree>[] = []
  let fresh = false

  const note = (box: HTMLInputElement) => {
    const place = box.id || box.name
    boxes.add(box)

    if (box.parentNode && place) {
      places.set(box.parentNode, (places.get(box.parentNode) ?? new Map()).set(place, new WeakRef(box)))
    }

    if (box.value.length >= TELLING_LENGTH) {
      held.add(box.value)

      if (held.size > MOST_HELD) {
        held.delete(held.values().next().value!)
      }
    }
  }

  const onTypes = (records: MutationRecord[]) => {
    for (const { oldValue, target } of records) {
      if (oldValue?.toLowerCase() === 'password' && (target as Element).localName === 'input') {
        note(target as HTMLInputElement)
      }
    }
  }

  const observer = new MutationObserver(onTypes)

  const attend = (tree: Tree) => {
    if (!known.has(tree)) {
      known.add(tree)
      trees.push(new WeakRef(tree))
      observer.observe(tree, { attributeFilter: ['type'], attributeOldValue: true, subtree: true })
    }
  }

  /** The components in `tree`: a change inside one is not heard from outside. */
  const attendInside = (tree: Tree) => {
    attend(tree)

    for (const { shadowRoot } of tree.querySelectorAll('*')) {
      // A form answers with its control of that name.
      if (shadowRoot?.nodeType === 11) {
        attendInside(shadowRoot)
      }
    }
  }

  const look = () => {
    onTypes(observer.takeRecords())
    trees = trees.filter(tree => tree.deref())
    trees.forEach(tree => tree.deref()?.querySelectorAll<HTMLInputElement>('input[type="password" i]').forEach(note))
  }

  const tookPlace = ({ id, name, parentNode }: HTMLInputElement): boolean => {
    const box = places.get(parentNode!)?.get(id || name)

    return !!box && box.deref()?.parentNode !== parentNode
  }

  const isKnown = (field: HTMLInputElement): boolean => {
    if (!boxes.has(field) && !held.has(field.value) && !tookPlace(field)) {
      return false
    }

    // From here on, whatever is typed into it next.
    boxes.add(field)

    return true
  }

  const onUse = (event: Event) => {
    const path = event.composedPath() as Node[]
    const { key } = event as KeyboardEvent
    path.forEach(node => node.nodeType === 11 && attend(node as ShadowRoot))

    if (event.type === 'beforeinput') {
      isKnown(path[0] as HTMLInputElement)
    } else if (event.type === 'pointerdown') {
      attendInside((path[0].ownerDocument ?? path[0]) as Document)
      look()
    } else if (key?.length !== 1 || !isPasswordBox(path[0])) {
      // Not at each letter of a password: every beginning of it would be kept.
      look()
    }
  }

  const onQuestion = (event: Event) => {
    event.stopImmediatePropagation()

    // One inventory asks about every field, all in one go.
    if (!fresh) {
      fresh = true
      queueMicrotask(() => (fresh = false))
      look()
    }

    if (isKnown(event.composedPath()[0] as HTMLInputElement)) {
      event.preventDefault()
    }
  }

  // Electron runs no preload in a blank frame that the page fills itself, so the
  // page around it listens there, as for Ctrl+F (preview-guest-find.ts).
  const listenIn = (frame: unknown) => {
    const inner = (frame as HTMLIFrameElement | null)?.contentDocument?.defaultView

    if (inner) {
      listen(inner)
    }
  }

  // The window hears of its own load only, the document of everything in it.
  const onLoad = ({ currentTarget, target }: Event) =>
    target === (currentTarget as Window).document ? attendInside(target as Document) : listenIn(target)

  const onBlur = (event: FocusEvent) => listenIn((event.target as Window).document?.activeElement)

  // Adding the same function twice is a no-op, so this can run at any time.
  const listen = (view: Window) => {
    attend(view.document)
    view.addEventListener(PASSWORD_QUESTION, onQuestion, true)

    for (const type of ['beforeinput', 'focusin', 'focusout', 'keydown', 'pointerdown']) {
      view.addEventListener(type, onUse, true)
    }

    view.addEventListener('blur', onBlur)
    view.addEventListener('load', onLoad)
    view.document.addEventListener('load', onLoad, true)
  }

  listen(top)
}
