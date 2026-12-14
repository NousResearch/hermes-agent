import type { ModelOptionsResult } from '@hermes/shared'
import { useQuery } from '@tanstack/react-query'

import { ExpandableEditor } from './expandable-editor'
import { useWorkflowHost } from './host'
import type { StepConfig } from './model'

interface AgentSettingsProps {
  config: StepConfig
  change: (config: StepConfig) => void
  connection: string
  owner: string
  busy: boolean
  save: () => void
  sourceRevision: number
}

/** Fetch the model catalog for the target profile and apply a session-only selection. */
export function AgentSettings({ config, change, connection, owner, busy, save, sourceRevision }: AgentSettingsProps) {
  const { api, CodeEditor, Select } = useWorkflowHost()
  const target = config.profile || owner
  const profiles = useQuery<{ profiles: { name: string }[] }>({
    queryKey: ['workflows', connection, owner, 'agent-profiles'],
    queryFn: () => api('/api/profiles', owner),
    staleTime: 30_000
  })
  const catalog = useQuery<ModelOptionsResult>({
    queryKey: ['workflows', connection, target, 'agent-models'],
    queryFn: () => api('/api/model/options?explicit_only=1', target),
    staleTime: 60_000
  })
  const names = [...new Set([owner, target, ...(profiles.data?.profiles ?? []).map(profile => profile.name)])].sort()
  const current = config.model && config.provider ? JSON.stringify([config.provider, config.model]) : ''
  const groups = catalog.data?.providers ?? []
  const listed = groups.some(group => group.models?.some(model => JSON.stringify([group.slug, model]) === current))

  const modelOptions = [
    { value: '', label: 'Use profile default' },
    ...(current && !listed ? [{ value: current, label: `${config.model} · ${config.provider}` }] : []),
    ...groups.flatMap(group =>
      (group.models ?? []).map(model => ({
        value: JSON.stringify([group.slug, model]),
        label: `${model} · ${group.name}`
      }))
    )
  ]

  return (
    <>
      <div className="workflows-field">
        <span>Hermes profile</span>
        <Select
          change={profile => change({ ...config, profile, model: undefined, provider: undefined })}
          label="Hermes profile"
          options={names.map(name => ({ value: name, label: name }))}
          value={target}
        />
      </div>
      <div className="workflows-field">
        <span>Model</span>
        <Select
          change={value => {
            const [provider, model] = value ? (JSON.parse(value) as [string, string]) : []
            change({ ...config, model, provider })
          }}
          label="Model"
          options={modelOptions}
          value={current}
        />
      </div>
      {catalog.isPending && <small role="status">Loading models…</small>}
      {catalog.error && <p role="alert">{catalog.error.message}</p>}
      <ExpandableEditor controls={<span>Prompt</span>} label="Prompt editor" title={config.title || 'Prompt editor'}>
        <CodeEditor
          ariaLabel="Prompt"
          autoFocus={false}
          disabled={busy}
          filePath="prompt.md"
          framed
          initialValue={config.prompt ?? ''}
          key={sourceRevision}
          onChange={prompt => change({ ...config, prompt })}
          onSave={busy ? undefined : save}
        />
      </ExpandableEditor>
    </>
  )
}
