import { ExpandableEditor } from './expandable-editor'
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
  if (config.file) {
    return <div className="workflows-script-import">
      <div>Script file <code>{config.file}</code></div>
      <Button type="button" disabled={busy} onClick={importScript}>Open in editor</Button>
      <small>Edits are saved as a copy in this workflow.</small>
    </div>
  }

  const language = config.language ?? 'python'
  const source = config.source ?? SCRIPT_STARTERS[language]

  const languagePicker = <div className="workflows-field"><span>Language</span>
    <Select label="Language" value={language} disabled={busy} change={value => {
      const next = value as ScriptLanguage
      change({ ...config, language: next, source: source === SCRIPT_STARTERS[language] ? SCRIPT_STARTERS[next] : source })
    }} options={[{ value: 'python', label: 'Python' }, { value: 'javascript', label: 'JavaScript' }]} />
  </div>

  return <ExpandableEditor label="Script editor" title={`${config.title || 'Script editor'} · ${language === 'python' ? 'Python' : 'JavaScript'}`}
    controls={languagePicker} footer={<small>Read JSON from stdin and print one JSON value to stdout.</small>}>
    <CodeEditor key={`${language}:${sourceRevision}`} ariaLabel="Script source" autoFocus={false}
      filePath={FILE_PATH[language]} initialValue={source}
      disabled={busy} onChange={value => change({ ...config, language, source: value })} onSave={busy ? undefined : save} />
  </ExpandableEditor>
}
