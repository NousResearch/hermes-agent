import {
  closeSearchPanel,
  openSearchPanel,
  search,
  searchPanelOpen,
  selectNextOccurrence,
  setSearchQuery
} from '@codemirror/search'
import { EditorState, type Extension, Prec } from '@codemirror/state'
import { EditorView } from '@codemirror/view'
import {
  type KeyboardEvent as ReactKeyboardEvent,
  type ReactNode,
  type RefObject,
  useEffect,
  useLayoutEffect,
  useRef,
  useState
} from 'react'
import { createPortal } from 'react-dom'

import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { isImeComposing } from '@/lib/ime'
import { comboFromEvent, EDITOR_REPLACE_COMBO, IS_MAC } from '@/lib/keybinds/combo'
import { cn } from '@/lib/utils'
import { closeFindBar } from '@/store/find-in-page'

import {
  createMatchCounter,
  escapeForRegExp,
  type FindFields,
  type MatchCount,
  matchLabel,
  parseLineTarget,
  replaceMatch,
  replaceMatches,
  showNearestMatch,
  stepMatch,
  toSearchQuery
} from './code-editor-search'

type PanelKind = 'find' | 'line'

const NO_FIELDS: FindFields = { caseSensitive: false, regexp: false, replace: '', search: '', wholeWord: false }
const NO_MATCHES: MatchCount = { capped: false, count: 0, ordinal: 0 }
const MAX_PREFILL = 200

const PANEL_THEME = EditorView.theme({
  '.cm-panels.cm-panels-top': {
    // The text scrolls below the bar, never under it, so the host's own surface shows through.
    backgroundColor: 'transparent',
    borderBottom: '1px solid var(--ui-stroke-tertiary)',
    color: 'inherit'
  }
})

/** The selected text to search for: one line of it, or nothing. */
function selectedText({ doc, selection: { main } }: EditorState): string {
  const text = main.to - main.from <= MAX_PREFILL ? doc.sliceString(main.from, main.to) : ''

  return text.includes('\n') ? '' : text
}

/**
 * Find, replace, go to line and select-next inside one file editor. The page's own find bar searches
 * drawn text, and the editor draws only the lines on screen, so it can never find the rest of a file.
 * `extension` is read once, at mount; `panel` renders into the bar CodeMirror places above the text.
 */
export function useCodeEditorSearch(
  viewRef: RefObject<EditorView | null>,
  readOnly: boolean
): { extension: () => Extension; panel: ReactNode } {
  const { t } = useI18n()
  const [host, setHost] = useState<HTMLElement | null>(null)
  const [kind, setKind] = useState<PanelKind>('find')
  const [fields, setFields] = useState(NO_FIELDS)
  const [matches, setMatches] = useState(NO_MATCHES)
  const [replaceShown, setReplaceShown] = useState(false)
  const [focusRequest, setFocusRequest] = useState(0)
  const kindRef = useRef<PanelKind>('find')
  const fieldsRef = useRef(NO_FIELDS)

  const updateFields = (view: EditorView, next: FindFields) => {
    fieldsRef.current = next
    setFields(next)
    view.dispatch({ effects: setSearchQuery.of(toSearchQuery(next)) })
  }

  const open = (view: EditorView, next: PanelKind, withReplace = false) => {
    const wasOpen = searchPanelOpen(view.state)

    // One search at a time: the page's bar would answer Escape and ⌘G as well.
    closeFindBar()
    kindRef.current = next
    setKind(next)
    setReplaceShown(shown => withReplace || (wasOpen && shown))
    setFocusRequest(count => count + 1)

    if (!wasOpen) {
      openSearchPanel(view)
    }

    if (next === 'line') {
      // Same bar, no search: its matches would stay lit behind the prompt.
      view.dispatch({ effects: setSearchQuery.of(toSearchQuery(NO_FIELDS)) })

      return
    }

    const selected = view.hasFocus ? selectedText(view.state) : ''
    const { regexp } = fieldsRef.current

    updateFields(
      view,
      selected ? { ...fieldsRef.current, search: regexp ? escapeForRegExp(selected) : selected } : fieldsRef.current
    )
  }

  const step = (view: EditorView, direction: 1 | -1) => {
    const query = toSearchQuery(fieldsRef.current)

    if (query.valid) {
      stepMatch(view, query, direction)
    } else if (!searchPanelOpen(view.state)) {
      open(view, 'find')
    }
  }

  const stepWhileOpen = (view: EditorView, direction: 1 | -1) => {
    if (!searchPanelOpen(view.state) || kindRef.current !== 'find') {
      return false
    }

    step(view, direction)

    return true
  }

  const commands: Record<string, (view: EditorView) => unknown> = {
    'alt+g': view => open(view, 'line'),
    f3: view => step(view, 1),
    'mod+d': view => {
      selectNextOccurrence(view)
      view.focus()
    },
    'mod+f': view => open(view, 'find'),
    'mod+g': view => stepWhileOpen(view, 1),
    'mod+shift+g': view => stepWhileOpen(view, -1),
    'shift+f3': view => step(view, -1),
    [EDITOR_REPLACE_COMBO]: view => open(view, 'find', true)
  }

  /** The same keys from the text and from the panel, in the app's own chord names. */
  const runKey = (view: EditorView, event: KeyboardEvent): boolean => {
    const command = commands[comboFromEvent(event) ?? '']

    return command !== undefined && command(view) !== false
  }

  // The editor is built once per mount, so its listeners reach this render through a ref.
  const latest = useRef({ readOnly, runKey })
  latest.current = { readOnly, runKey }

  const extension = (): Extension => {
    const count = createMatchCounter()

    return [
      EditorState.allowMultipleSelections.of(true),
      EditorView.clickAddsSelectionRange.of(event => event.altKey || (IS_MAC ? event.metaKey : event.ctrlKey)),
      EditorView.editorAttributes.of({ 'data-code-editor': '' }),
      EditorState.phrases.of({ 'replaced $ matches': t.findInPage.replacedMatches }),
      Prec.highest(EditorView.domEventHandlers({ keydown: (event, view) => latest.current.runKey(view, event) })),
      search({
        createPanel: () => {
          const dom = document.createElement('div')

          return { destroy: () => setHost(null), dom, mount: () => setHost(dom), top: true }
        },
        top: true
      }),
      EditorView.updateListener.of(update => {
        const queried = update.transactions.some(tr => tr.effects.some(effect => effect.is(setSearchQuery)))

        if ((queried || update.docChanged || update.selectionSet) && searchPanelOpen(update.state)) {
          setMatches(count(update.state))
        }
      }),
      PANEL_THEME
    ]
  }

  // Ahead of a dialog or page around the editor, which closes on Escape from the document's capture
  // phase: the first Escape puts the panel away and nothing else.
  useEffect(() => {
    if (!host) {
      return undefined
    }

    const onKeyDown = (event: KeyboardEvent) => {
      const view = viewRef.current

      if (!view || !(event.target instanceof Node) || !view.dom.contains(event.target)) {
        return
      }

      if (comboFromEvent(event) === 'escape' && !isImeComposing(event) && !event.defaultPrevented) {
        event.preventDefault()
        event.stopPropagation()
        closeSearchPanel(view)
      }
    }

    window.addEventListener('keydown', onKeyDown, { capture: true })

    return () => window.removeEventListener('keydown', onKeyDown, { capture: true })
  }, [host, viewRef])

  const withView = (run: (view: EditorView) => void) => () => {
    if (viewRef.current) {
      run(viewRef.current)
    }
  }

  const onKeyDown = (event: ReactKeyboardEvent) => {
    const view = viewRef.current

    if (!view || isImeComposing(event)) {
      return
    }

    if (runKey(view, event.nativeEvent)) {
      event.preventDefault()
    } else if (comboFromEvent(event.nativeEvent) === 'mod+s') {
      // Save works from the find field as it does from the text.
      event.preventDefault()
      view.contentDOM.dispatchEvent(new KeyboardEvent('keydown', event.nativeEvent))
    }
  }

  const change = (patch: Partial<FindFields>) =>
    withView(view => {
      updateFields(view, { ...fieldsRef.current, ...patch })

      if (patch.replace === undefined) {
        showNearestMatch(view, toSearchQuery(fieldsRef.current))
      }
    })()

  const panel = host
    ? createPortal(
        <div
          data-code-editor-panel={kind}
          onKeyDown={onKeyDown}
          // Pressing a button leaves the caret in the field, so Enter keeps stepping.
          onMouseDown={event => (event.target as Element).closest('button') && event.preventDefault()}
          role="search"
        >
          {kind === 'line' ? (
            <LinePanel
              focusRequest={focusRequest}
              onClose={withView(closeSearchPanel)}
              onGo={text => {
                const view = viewRef.current
                const target = view && parseLineTarget(view.state.doc, text)

                if (!view || target === null) {
                  return false
                }

                closeSearchPanel(view)
                view.dispatch({
                  effects: EditorView.scrollIntoView(target, { y: 'center' }),
                  selection: { anchor: target }
                })
                view.focus()

                return true
              }}
            />
          ) : (
            <FindPanel
              fields={fields}
              focusRequest={focusRequest}
              matches={matches}
              onChange={change}
              onClose={withView(closeSearchPanel)}
              onReplace={withView(view => replaceMatch(view, toSearchQuery(fieldsRef.current)))}
              onReplaceAll={withView(view => {
                replaceMatches(view, toSearchQuery(fieldsRef.current))
                // The next undo belongs to the file, not to the field.
                view.focus()
              })}
              onReplaceShownChange={setReplaceShown}
              onStep={direction => withView(view => step(view, direction))()}
              readOnly={readOnly}
              replaceShown={replaceShown}
            />
          )}
        </div>,
        host
      )
    : null

  return { extension, panel }
}

const ROW = 'flex items-center gap-0.5 px-2 py-1.5'

const FIELD =
  'h-6 min-w-0 flex-1 rounded-[var(--portal-radius-control,0.25rem)] bg-transparent px-1 text-xs text-(--ui-text-primary) placeholder:text-(--ui-text-tertiary) focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-ring disabled:opacity-50 aria-invalid:text-destructive'

const BUTTON =
  'flex h-7 shrink-0 items-center justify-center rounded-[var(--portal-radius-control,0.25rem)] text-xs text-(--ui-text-secondary) hover:bg-(--ui-control-hover-background) focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-ring disabled:pointer-events-none disabled:opacity-50'

function PanelButton({
  children,
  className,
  expanded,
  label,
  onClick,
  pressed
}: {
  children: ReactNode
  className?: string
  expanded?: boolean
  label: string
  onClick: () => void
  pressed?: boolean
}) {
  return (
    <Tip label={label}>
      <button
        aria-expanded={expanded}
        aria-label={label}
        aria-pressed={pressed}
        className={cn(
          BUTTON,
          'w-7',
          pressed && 'bg-(--ui-control-active-background) text-(--ui-text-primary)',
          className
        )}
        onClick={onClick}
        type="button"
      >
        {children}
      </button>
    </Tip>
  )
}

function CloseButton({ onClose }: { onClose: () => void }) {
  const { t } = useI18n()

  return (
    <PanelButton label={t.common.close} onClick={onClose}>
      <svg height="12" viewBox="0 0 12 12" width="12">
        <path d="M1 1l10 10M11 1L1 11" stroke="currentColor" strokeWidth="1.5" />
      </svg>
    </PanelButton>
  )
}

/** Focus and select the field when the panel opens, and again when its key repeats. */
function useFieldFocus(focusRequest: number): RefObject<HTMLInputElement | null> {
  const ref = useRef<HTMLInputElement>(null)

  useLayoutEffect(() => {
    ref.current?.focus()
    ref.current?.select()
  }, [focusRequest])

  return ref
}

function FindPanel({
  fields,
  focusRequest,
  matches,
  onChange,
  onClose,
  onReplace,
  onReplaceAll,
  onReplaceShownChange,
  onStep,
  readOnly,
  replaceShown
}: {
  fields: FindFields
  focusRequest: number
  matches: MatchCount
  onChange: (patch: Partial<FindFields>) => void
  onClose: () => void
  onReplace: () => void
  onReplaceAll: () => void
  onReplaceShownChange: (shown: boolean) => void
  onStep: (direction: 1 | -1) => void
  readOnly: boolean
  replaceShown: boolean
}) {
  const { t } = useI18n()
  const copy = t.findInPage
  const fieldRef = useFieldFocus(focusRequest)
  const invalid = fields.search !== '' && !toSearchQuery(fields).valid

  const onEnter = (run: (event: ReactKeyboardEvent) => void) => (event: ReactKeyboardEvent) => {
    if (event.key === 'Enter' && !event.ctrlKey && !event.metaKey && !event.altKey && !isImeComposing(event)) {
      event.preventDefault()
      run(event)
    }
  }

  return (
    <>
      <div className={ROW}>
        <PanelButton
          className="w-5"
          expanded={replaceShown}
          label={copy.toggleReplace}
          onClick={() => onReplaceShownChange(!replaceShown)}
        >
          <Codicon name={replaceShown ? 'chevron-down' : 'chevron-right'} size="0.75rem" />
        </PanelButton>
        <input
          aria-invalid={invalid || undefined}
          aria-label={copy.find}
          autoComplete="off"
          className={FIELD}
          onChange={event => onChange({ search: event.target.value })}
          onKeyDown={onEnter(event => onStep(event.shiftKey ? -1 : 1))}
          placeholder={copy.find}
          ref={fieldRef}
          spellCheck={false}
          value={fields.search}
        />
        <span
          aria-live="polite"
          className="shrink-0 px-1 text-center text-[0.6875rem] text-(--ui-text-tertiary) tabular-nums"
          data-slot="code-editor-match-count"
        >
          {invalid ? copy.invalid : matchLabel(fields.search, matches)}
        </span>
        <PanelButton
          className="w-6"
          label={copy.matchCase}
          onClick={() => onChange({ caseSensitive: !fields.caseSensitive })}
          pressed={fields.caseSensitive}
        >
          <Codicon name="case-sensitive" size="0.875rem" />
        </PanelButton>
        <PanelButton
          className="w-6"
          label={copy.wholeWord}
          onClick={() => onChange({ wholeWord: !fields.wholeWord })}
          pressed={fields.wholeWord}
        >
          <Codicon name="whole-word" size="0.875rem" />
        </PanelButton>
        <PanelButton
          className="w-6"
          label={copy.regularExpression}
          onClick={() => onChange({ regexp: !fields.regexp })}
          pressed={fields.regexp}
        >
          <span className="font-mono">.*</span>
        </PanelButton>
        <PanelButton label={copy.previous} onClick={() => onStep(-1)}>
          <svg height="14" viewBox="0 0 16 16" width="14">
            <path d="M4 10l4-4 4 4" fill="none" stroke="currentColor" strokeWidth="1.5" />
          </svg>
        </PanelButton>
        <PanelButton label={copy.next} onClick={() => onStep(1)}>
          <svg height="14" viewBox="0 0 16 16" width="14">
            <path d="M4 6l4 4 4-4" fill="none" stroke="currentColor" strokeWidth="1.5" />
          </svg>
        </PanelButton>
        <CloseButton onClose={onClose} />
      </div>
      {replaceShown && (
        <div className={cn(ROW, 'pt-0 pl-[1.875rem]')}>
          <input
            aria-label={copy.replaceWith}
            autoComplete="off"
            className={FIELD}
            disabled={readOnly}
            onChange={event => onChange({ replace: event.target.value })}
            onKeyDown={onEnter(onReplace)}
            placeholder={copy.replaceWith}
            spellCheck={false}
            value={fields.replace}
          />
          <button
            className={cn(BUTTON, 'px-2')}
            disabled={readOnly || matches.count === 0}
            onClick={onReplace}
            type="button"
          >
            {t.common.replace}
          </button>
          <button
            className={cn(BUTTON, 'px-2')}
            disabled={readOnly || matches.count === 0}
            onClick={onReplaceAll}
            type="button"
          >
            {copy.replaceAll}
          </button>
        </div>
      )}
    </>
  )
}

function LinePanel({
  focusRequest,
  onClose,
  onGo
}: {
  focusRequest: number
  onClose: () => void
  /** False when the text is not a line. */
  onGo: (text: string) => boolean
}) {
  const { t } = useI18n()
  const fieldRef = useFieldFocus(focusRequest)
  const [invalid, setInvalid] = useState(false)

  return (
    <div className={ROW}>
      <input
        aria-invalid={invalid || undefined}
        aria-label={t.findInPage.goToLine}
        autoComplete="off"
        className={FIELD}
        onChange={() => setInvalid(false)}
        onKeyDown={event => {
          if (event.key === 'Enter' && !isImeComposing(event)) {
            event.preventDefault()
            setInvalid(!onGo(event.currentTarget.value))
          }
        }}
        placeholder={t.findInPage.goToLine}
        ref={fieldRef}
      />
      <CloseButton onClose={onClose} />
    </div>
  )
}
