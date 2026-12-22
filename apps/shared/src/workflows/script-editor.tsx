import type { EditorView } from '@codemirror/view'
import { useRef, useState } from 'react'

import { ExpandableEditor } from './expandable-editor'
import { formatScript } from './format-script'
import { useWorkflowHost } from './host'
import { SCRIPT_STARTERS, type ScriptLanguage, type StepConfig } from './model'

interface ScriptEditorProps {
  config: StepConfig
  change: (config: StepConfig) => void
  importScript: () => void
  save: () => void
  busy: boolean
  sourceRevision: number
}

const FILE_PATH: Record<ScriptLanguage, string> = { python: 'workflow.py', javascript: 'workflow.js' }

/** Edit inline code or open a saved file reference as a copy in the editor. */
export function ScriptEditor({ config, change, importScript, save, busy, sourceRevision }: ScriptEditorProps) {
  const { Button, CodeEditor, Select } = useWorkflowHost()
  const editor = useRef<EditorView | null>(null)
  const [formatting, setFormatting] = useState(false)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')
  if (config.file) {
    return (
      <div className="workflows-script-import">
        <div>
          Script file <code>{config.file}</code>
        </div>
        <Button disabled={busy} onClick={importScript} type="button">
          Open in editor
        </Button>
        <small>Edits are saved as a copy in this workflow.</small>
      </div>
    )
  }

  const language = config.language ?? 'python'
  const source = config.source ?? SCRIPT_STARTERS[language]

  /** Keep the existing editor, selection and undo stack. Never replace newer edits. */
  async function formatCode() {
    const view = editor.current
    if (!view || view.state.readOnly || formatting) {
      return
    }
    const doc = view.state.doc
    setFormatting(true)
    setMessage('')
    setError('')
    try {
      const formatted = await formatScript(language, doc.toString())
      if (view !== editor.current || view.state.readOnly) {
        return
      }
      if (view.state.doc !== doc) {
        setMessage('Code changed during formatting. Try again.')
        return
      }
      if (new TextEncoder().encode(formatted).length > 64 * 1024) {
        setError('Formatted code exceeds the 64 KiB script limit.')
        return
      }
      if (formatted === doc.toString()) {
        setMessage('Already formatted.')
        return
      }
      const cursor = view.state.selection.main.head
      view.dispatch({
        changes: { from: 0, to: doc.length, insert: formatted },
        selection: { anchor: Math.min(cursor, formatted.length) },
        userEvent: 'format'
      })
      view.focus()
    } catch (failure) {
      if (view === editor.current && view.state.doc === doc) {
        const detail = failure instanceof Error ? failure.message.split('\n')[0].slice(0, 160) : ''
        setError('Could not format code. ' + detail)
      }
    } finally {
      setFormatting(false)
    }
  }

  const languagePicker = (
    <div className="workflows-field">
      <span>Language</span>
      <Select
        change={value => {
          setError('')
          setMessage('')
          const next = value as ScriptLanguage
          change({
            ...config,
            language: next,
            source: source === SCRIPT_STARTERS[language] ? SCRIPT_STARTERS[next] : source
          })
        }}
        disabled={busy}
        label="Language"
        options={[
          { value: 'python', label: 'Python' },
          { value: 'javascript', label: 'JavaScript' }
        ]}
        value={language}
      />
    </div>
  )

  return (
    <ExpandableEditor
      action={
        <Button disabled={busy || formatting || !source.trim()} onClick={formatCode} type="button">
          {formatting ? 'Formatting…' : 'Format code'}
        </Button>
      }
      controls={languagePicker}
      footer={
        error ? (
          <small role="alert">{error}</small>
        ) : (
          <small role="status">{message || 'Read JSON from stdin and print one JSON value to stdout.'}</small>
        )
      }
      label="Script editor"
      title={`${config.title || 'Script editor'} · ${language === 'python' ? 'Python' : 'JavaScript'}`}
    >
      <CodeEditor
        ariaLabel="Script source"
        autoFocus={false}
        disabled={busy}
        editorRef={editor}
        filePath={FILE_PATH[language]}
        initialValue={source}
        key={`${language}:${sourceRevision}`}
        onChange={value => {
          setMessage('')
          setError('')
          change({ ...config, language, source: value })
        }}
        onSave={busy ? undefined : save}
      />
    </ExpandableEditor>
  )
}
