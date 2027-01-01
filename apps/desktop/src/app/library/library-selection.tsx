import {
  createContext,
  type DragEvent as ReactDragEvent,
  type MouseEvent as ReactMouseEvent,
  type ReactNode,
  useCallback,
  useContext,
  useMemo,
  useRef,
  useState
} from 'react'
import { useNavigate } from 'react-router'

import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import type { IndexedChat } from '@/store/library-items'

import type { ArtifactRecord } from '../artifacts/artifact-utils'

import { chatOfItem, openItemChat } from './library-actions'
import {
  askAboutLibraryPicks,
  attachLibraryPicksToDraft,
  canAttachLibraryItem,
  continueWithLibraryPicks,
  type LibraryPick
} from './library-attach'
import { useLibraryCopy } from './library-copy'
import { endLibraryDrag, startLibraryDrag } from './library-drag'
import { useLibrarySelectionCopy } from './library-selection-copy'
import { downloadLibraryPicks } from './library-zip'

interface LibrarySelection {
  clear: () => void
  /** The selected items, each by `keyOf`. */
  ids: ReadonlySet<string>
  /** One item of one agent on one machine: a chat copied to another agent names the same file under the same id. */
  keyOf: (item: ArtifactRecord) => string
  picks: readonly LibraryPick[]
  toggle: (id: string, event: ReactMouseEvent<HTMLElement>) => void
}

const SelectionContext = createContext<LibrarySelection | null>(null)

/** The Library's selected items, held by the page so they outlive a search, page, tab or preview and
 *  a set can be picked across them; an item that leaves the index leaves the selection. */
export function useLibrarySelection(
  items: readonly ArtifactRecord[],
  chats: Record<string, IndexedChat>
): LibrarySelection {
  const [ids, setIds] = useState<ReadonlySet<string>>(() => new Set())
  const anchorRef = useRef<null | string>(null)

  const keyOf = useCallback(
    (item: ArtifactRecord) => `${chatOfItem(chats, item)?.connectionId ?? ''}\n${item.profile}\n${item.id}`,
    [chats]
  )

  const picks = useMemo(
    () => items.filter(item => ids.has(keyOf(item))).map(item => ({ chat: chatOfItem(chats, item), item })),
    [chats, ids, items, keyOf]
  )

  const clear = useCallback(() => {
    anchorRef.current = null
    setIds(new Set())
  }, [])

  // Shift+click extends from the last box clicked, in the order on screen.
  const toggle = useCallback((id: string, event: ReactMouseEvent<HTMLElement>) => {
    const page = event.currentTarget.closest('.library-page')

    const shown = [...(page?.querySelectorAll<HTMLElement>('[data-library-select]') ?? [])].map(
      box => box.dataset.librarySelect ?? ''
    )

    const from = event.shiftKey && anchorRef.current ? shown.indexOf(anchorRef.current) : -1
    const to = shown.indexOf(id)
    const range = from >= 0 && to >= 0 ? shown.slice(Math.min(from, to), Math.max(from, to) + 1) : [id]
    anchorRef.current = id

    setIds(current => {
      const next = new Set(current)
      const select = !current.has(id)
      range.forEach(entry => (select ? next.add(entry) : next.delete(entry)))

      return next
    })
  }, [])

  return useMemo(() => ({ clear, ids, keyOf, picks, toggle }), [clear, ids, keyOf, picks, toggle])
}

/** The list whose items can be selected, then what to do with the selected ones. */
export function LibrarySelectionScope(props: { children: ReactNode; selection: LibrarySelection }) {
  return (
    <SelectionContext.Provider value={props.selection}>
      {props.children}
      <LibrarySelectionBar />
    </SelectionContext.Provider>
  )
}

/** Makes a row or card draggable onto a visible chat: the whole selection when it is part of it,
 *  else just this item. */
export function useLibraryDrag(item: ArtifactRecord, chat: IndexedChat | undefined) {
  const selection = useContext(SelectionContext)

  return {
    'data-tree-focus-on-click': '',
    draggable: true,
    onDragEnd: endLibraryDrag,
    onDragStart: (event: ReactDragEvent<HTMLElement>) =>
      startLibraryDrag(
        event.dataTransfer,
        selection?.ids.has(selection.keyOf(item)) ? selection.picks : [{ chat, item }]
      )
  }
}

export function LibrarySelectBox({ item }: { item: ArtifactRecord }) {
  const selection = useContext(SelectionContext)
  const copy = useLibrarySelectionCopy()

  const key = selection?.keyOf(item) ?? ''

  return selection ? (
    <Checkbox
      aria-label={copy.select(item.label)}
      checked={selection.ids.has(key)}
      className="library-select"
      data-library-select={key}
      onClick={event => selection.toggle(key, event)}
    />
  ) : null
}

const chatKey = ({ item }: LibraryPick) => `${item.profile}\u0000${item.sessionId}`

/** What to do with the selected items; absent while nothing is selected. */
function LibrarySelectionBar() {
  const selection = useContext(SelectionContext)
  const copy = useLibrarySelectionCopy()
  const attachLabel = useLibraryCopy().attach.action
  const navigate = useNavigate()
  const [done, setDone] = useState<null | number>(null)
  const [adding, setAdding] = useState(false)
  const picks = selection?.picks ?? []

  if (!selection || picks.length === 0) {
    return null
  }

  const files = picks.filter(({ item }) => canAttachLibraryItem(item))
  const source = files[0]
  const oneChat = source && files.every(pick => chatKey(pick) === chatKey(source))

  const download = async () => {
    setDone(0)

    try {
      await downloadLibraryPicks(picks, setDone)
    } finally {
      setDone(null)
    }
  }

  // A selection that reached a draft is used up; a refused or declined one stays to be changed.
  const add = async (action: () => Promise<boolean>) => {
    setAdding(true)

    try {
      if (await action()) {
        selection.clear()
      }
    } finally {
      setAdding(false)
    }
  }

  const draftDisabled = adding || files.length === 0

  return (
    <div aria-label={copy.toolbar} className="library-selection-bar" role="toolbar">
      <span className="library-selection-count" role="status">
        {done !== null && picks.length > 1 ? copy.zipping(done, picks.length) : copy.selected(picks.length)}
      </span>
      <Button disabled={done !== null} onClick={() => void download()} size="sm" variant="secondary">
        {picks.length > 1 ? copy.downloadZip : copy.download}
      </Button>
      <Button
        disabled={draftDisabled}
        onClick={() => void add(() => attachLibraryPicksToDraft(files))}
        size="sm"
        variant="secondary"
      >
        {attachLabel}
      </Button>
      {source && oneChat && (
        <Button
          disabled={draftDisabled}
          onClick={() =>
            void add(() => continueWithLibraryPicks(files, () => openItemChat(source.item, source.chat, navigate)))
          }
          size="sm"
          variant="secondary"
        >
          {copy.continueChat}
        </Button>
      )}
      <Button disabled={draftDisabled} onClick={() => void add(() => askAboutLibraryPicks(files))} size="sm">
        {copy.ask}
      </Button>
      <Button onClick={selection.clear} size="sm" variant="ghost">
        {copy.clear}
      </Button>
      {files.length < picks.length && <p className="library-selection-note">{copy.filesOnly}</p>}
    </div>
  )
}
