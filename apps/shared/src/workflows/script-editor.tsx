import { useRef, useState } from 'react'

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
  const dialog = useRef<HTMLDialogElement>(null)
  const toggle = useRef<HTMLButtonElement>(null)
  const [expanded, setExpanded] = useState(false)

  /** Move the same editor into or out of the browser's modal layer. */
  function setFullScreen(next: boolean) {
    const panel = dialog.current
    if (!panel) return
    panel.close()
    if (next) panel.showModal()
    else panel.show()
    setExpanded(next)
    toggle.current?.focus()
  }
  if (config.file) {
    return <div className="workflows-script-import">
      <div>Script file <code>{config.file}</code></div>
      <Button type="button" disabled={busy} onClick={importScript}>Open in editor</Button>
      <small>Edits are saved as a copy in this workflow.</small>
    </div>
  }

  const language = config.language ?? 'python'
  const source = config.source ?? SCRIPT_STARTERS[language]

  return <dialog open ref={dialog} className="workflows-script-editor" aria-label="Script editor"
    onCancel={event => { event.preventDefault(); setFullScreen(false) }}
    onKeyDown={event => {
      if (expanded && event.key === 'Escape') event.stopPropagation()
    }}>
    <div className="workflows-actions workflows-script-toolbar">
      {expanded ? <h2>{config.title || 'Script editor'} · {language === 'python' ? 'Python' : 'JavaScript'}</h2>
        : <div className="workflows-field"><span>Language</span>
        <Select label="Language" value={language} disabled={busy} change={value => {
          const next = value as ScriptLanguage
          change({ ...config, language: next, source: source === SCRIPT_STARTERS[language] ? SCRIPT_STARTERS[next] : source })
        }} options={[{ value: 'python', label: 'Python' }, { value: 'javascript', label: 'JavaScript' }]} />
      </div>}
      <Button ref={toggle} type="button" aria-label={expanded ? 'Exit full-screen script editor' : 'Full-screen script editor'}
        onClick={() => setFullScreen(!expanded)}>{expanded ? 'Exit full screen' : 'Full screen'}</Button>
    </div>
    <div className="workflows-code">
      <CodeEditor key={`${language}:${sourceRevision}`} ariaLabel="Script source" autoFocus={false}
        filePath={FILE_PATH[language]} initialValue={source}
        disabled={busy} onChange={value => change({ ...config, language, source: value })} onSave={busy ? undefined : save} />
    </div>
    <small>Read JSON from stdin and print one JSON value to stdout.</small>
  </dialog>
}
