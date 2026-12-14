import { defaultKeymap, history, historyKeymap, indentWithTab } from '@codemirror/commands'
import { javascript, javascriptLanguage } from '@codemirror/lang-javascript'
import { markdown, markdownLanguage } from '@codemirror/lang-markdown'
import { python, pythonLanguage } from '@codemirror/lang-python'
import { bracketMatching, indentOnInput, type Language } from '@codemirror/language'
import { Compartment, EditorState, Prec } from '@codemirror/state'
import { drawSelection, EditorView, keymap, lineNumbers } from '@codemirror/view'
import { readableOn } from '@hermes/shared/color'
import { githubEditorTheme } from '@hermes/shared/code-editor-theme'
import type { WorkflowHost } from '@hermes/shared/workflows/host'
import { useEffect, useRef, useState } from 'react'

import { useTheme } from '@/themes'

const darkInk = '#24292f'
const lightInk = '#e6edf3'
const fencedLanguages = new Map<string, Language>([
  ['python', pythonLanguage],
  ['py', pythonLanguage],
  ['javascript', javascriptLanguage],
  ['js', javascriptLanguage]
])
const layout = EditorView.theme({
  '&': { height: '100%', minWidth: '0', fontSize: '.875rem' },
  '.cm-scroller': {
    overflow: 'auto',
    fontFamily: 'var(--dt-font-mono, monospace)',
    lineHeight: '1.6'
  },
  '.cm-content, .cm-gutter': { paddingBlock: '.55rem' },
  '.cm-line': { paddingInline: '.65rem' },
  '.cm-lineNumbers .cm-gutterElement': {
    minWidth: '2.25rem',
    paddingInline: '.35rem .55rem',
    color: 'var(--ui-text-tertiary)'
  }
})

/** Use a Markdown grammar for prose and reuse the script grammars for fenced examples. */
function languageFor(filePath: string) {
  if (/\.(md|markdown)$/i.test(filePath)) {
    return markdown({
      base: markdownLanguage,
      codeLanguages: info => fencedLanguages.get(info.toLowerCase()) ?? null
    })
  }
  return filePath.endsWith('.js') ? javascript() : python()
}

/** Mount a code buffer that the workflow draft can reset by changing its React key. */
export const WorkflowCodeEditor: WorkflowHost['CodeEditor'] = ({
  ariaLabel,
  autoFocus,
  disabled = false,
  editorRef,
  filePath,
  framed = false,
  initialValue,
  onChange,
  onSave
}) => {
  const { theme } = useTheme()
  const dark = readableOn(theme.palette.background.hex, [lightInk, darkInk]) === lightInk
  const host = useRef<HTMLDivElement>(null)
  const editor = useRef<EditorView | null>(null)
  const callbacks = useRef({ onChange, onSave, disabled })
  const [initial] = useState(() => ({
    ariaLabel,
    autoFocus,
    filePath,
    framed,
    initialValue,
    dark,
    disabled,
    palette: new Compartment(),
    readOnly: new Compartment()
  }))

  useEffect(() => {
    callbacks.current = { onChange, onSave, disabled }
  }, [onChange, onSave, disabled])

  useEffect(() => {
    if (!host.current) return
    const view = new EditorView({
      parent: host.current,
      doc: initial.initialValue,
      extensions: [
        languageFor(initial.filePath),
        initial.palette.of(githubEditorTheme(initial.dark)),
        initial.readOnly.of(EditorState.readOnly.of(initial.disabled)),
        EditorView.contentAttributes.of({ 'aria-label': initial.ariaLabel, spellcheck: 'false' }),
        EditorState.tabSize.of(4),
        initial.framed ? EditorView.lineWrapping : lineNumbers(),
        history(),
        drawSelection(),
        bracketMatching(),
        indentOnInput(),
        layout,
        keymap.of([...defaultKeymap, ...historyKeymap, indentWithTab]),
        Prec.highest(
          keymap.of([
            {
              key: 'Mod-s',
              preventDefault: true,
              run: () => {
                if (!callbacks.current.disabled) callbacks.current.onSave?.()
                return true
              }
            }
          ])
        ),
        EditorView.updateListener.of(update => {
          if (update.docChanged) callbacks.current.onChange(update.state.doc.toString())
        })
      ]
    })
    editor.current = view
    if (editorRef) editorRef.current = view
    if (initial.autoFocus) view.focus()
    return () => {
      editor.current = null
      if (editorRef) editorRef.current = null
      view.destroy()
    }
  }, [initial, editorRef])

  useEffect(() => {
    editor.current?.dispatch({
      effects: [
        initial.palette.reconfigure(githubEditorTheme(dark)),
        initial.readOnly.reconfigure(EditorState.readOnly.of(disabled))
      ]
    })
  }, [initial, dark, disabled])

  return <div className="dashboard-workflow-code" ref={host} />
}
