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
 * Cost: it hears of `type` changes, and looks for password boxes when the user
 * presses or moves the focus. Only while it knows of one does it hear of nodes
 * that come and go, and then it asks no more than whether that one is still
 * there. The rest is work for the moment it leaves.
 */

/** Mirrored in src/lib/preview-secret.ts: neither side can import the other. */
const PASSWORD_QUESTION = 'hermes-was-password'

/** Shorter contents are in other fields by chance: a one-digit code box and a quantity. */
const TELLING_LENGTH = 4
const MOST_HELD = 100

/** How long after a password box left a field can still be the one that takes
 *  over: a page may remove first and add a frame, or an animation, later. */
const TAKEOVER_MS = 2000
const PASSWORD_TOKEN = /(^|\s)(current-password|new-password|one-time-code)$/i

type Tree = Document | ShadowRoot
type Field = HTMLInputElement | HTMLTextAreaElement

/** The ordinary text fields there were before a password box left. */
interface Before {
  fields: WeakSet<Node>
  names: Set<string>
}

const isPasswordBox = (node: Node): node is HTMLInputElement =>
  (node as Element).localName === 'input' && (node as HTMLInputElement).type === 'password'

const isTextField = (field: Field) => /^(email|number|search|tel|text|textarea|url)$/.test(field.type)

/** Whether `field` is `box`, that left the page, drawn anew as plain text. */
function takesOver(field: Field, box: Field, before: Before): boolean {
  if ((box.id && field.id === box.id) || (box.name && field.name === box.name)) {
    return true
  }

  if (before.fields.has(field)) {
    return false
  }

  const purpose = box.getAttribute('autocomplete') ?? ''

  if (PASSWORD_TOKEN.test(purpose) && field.getAttribute('autocomplete') === purpose) {
    return true
  }

  // A form drawn anew brings its other fields too, and a short password may be
  // what one of them says. Those were there before, by the same name.
  return !!box.value && field.value === box.value && !before.names.has(field.id || field.name)
}

export function installGuestPasswords(top: Window): void {
  const boxes = new WeakSet<Node>()
  // What password boxes held, for a text field that shows the same.
  const held = new Set<string>()
  const known = new WeakSet<Tree>()
  let trees: WeakRef<Tree>[] = []
  // The boxes in the page, and those that left it a moment ago.
  let present: WeakRef<Field>[] = []
  const left = new Set<Field>()
  let before: Before = { fields: new WeakSet(), names: new Set() }
  let watching = false
  let fresh = false

  const fieldsIn = (selector: string): Field[] =>
    trees.flatMap(ref => {
      const tree = ref.deref()

      // Not in a component that the page took out and keeps.
      return tree?.isConnected ? [...tree.querySelectorAll<Field>(selector)] : []
    })

  /** From here on, whatever is typed into it next. */
  const mark = (field: Field) => {
    boxes.add(field)

    if (!present.some(ref => ref.deref() === field)) {
      present.push(new WeakRef(field))
    }
  }

  const note = (box: Field) => {
    mark(box)

    if (box.value.length >= TELLING_LENGTH) {
      held.add(box.value)

      if (held.size > MOST_HELD) {
        held.delete(held.values().next().value!)
      }
    }
  }

  const observer = new MutationObserver(records => onChanges(records))

  const observe = (tree: Tree) =>
    observer.observe(tree, { attributeFilter: ['type'], attributeOldValue: true, childList: watching, subtree: true })

  const attend = (tree: Tree) => {
    if (!known.has(tree)) {
      known.add(tree)
      trees.push(new WeakRef(tree))
      observe(tree)
    }
  }

  const watch = () => {
    if (watching !== (present.length > 0 || left.size > 0)) {
      watching = !watching
      trees.forEach(ref => {
        const tree = ref.deref()

        if (tree) {
          observe(tree)
        }
      })
    }
  }

  /** The components in `tree`: a change inside one is not heard from outside. */
  const attendInside = (tree: Tree) => {
    attend(tree)
    attendComponents(tree.querySelectorAll('*'))
  }

  const attendComponents = (elements: Iterable<Element>) => {
    for (const { shadowRoot } of elements) {
      // A form answers with its control of that name.
      if (shadowRoot?.nodeType === 11) {
        attendInside(shadowRoot)
      }
    }
  }

  const seeOff = () => {
    const gone = present.map(ref => ref.deref()).filter(box => box && !box.isConnected) as Field[]

    for (const box of gone) {
      note(box)
      left.add(box)
      setTimeout(() => {
        // Once more, for a value that the page set later than the field.
        findSuccessors()
        left.delete(box)
        watch()
      }, TAKEOVER_MS)
    }

    present = present.filter(ref => ref.deref()?.isConnected)
  }

  const findSuccessors = () => {
    if (!left.size) {
      return
    }

    for (const field of fieldsIn('input, textarea')) {
      if (left.has(field) || isPasswordBox(field)) {
        mark(field)
      } else if (!boxes.has(field) && isTextField(field) && [...left].some(box => takesOver(field, box, before))) {
        mark(field)
      }
    }
  }

  const onChanges = (records: MutationRecord[]) => {
    for (const { oldValue, target } of records) {
      if (oldValue?.toLowerCase() === 'password' && (target as Element).localName === 'input') {
        note(target as HTMLInputElement)
      }
    }

    seeOff()

    if (left.size) {
      for (const node of records.flatMap(({ addedNodes }) => [...addedNodes])) {
        if (node.nodeType === 1) {
          attendComponents([node as Element, ...(node as Element).querySelectorAll('*')])
        }
      }

      findSuccessors()
    }

    watch()
  }

  const look = () => {
    trees = trees.filter(tree => tree.deref())
    onChanges(observer.takeRecords())
    fieldsIn('input[type="password" i]').forEach(note)
    watch()

    if (watching && !left.size) {
      const fields = fieldsIn('input, textarea').filter(field => !boxes.has(field))
      before = { fields: new WeakSet(fields), names: new Set(fields.map(field => field.id || field.name)) }
      before.names.delete('')
    }
  }

  const isKnown = (field: Field): boolean => {
    if (!boxes.has(field) && !held.has(field.value)) {
      return false
    }

    mark(field)
    watch()

    return true
  }

  const onUse = (event: Event) => {
    const path = event.composedPath() as Node[]
    const { key } = event as KeyboardEvent
    path.forEach(node => node.nodeType === 11 && attend(node as ShadowRoot))

    if (event.type === 'beforeinput') {
      findSuccessors()
      isKnown(path[0] as Field)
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

    if (isKnown(event.composedPath()[0] as Field)) {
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
