import { useQuery } from '@tanstack/react-query'
import { createContext, useContext, useMemo } from 'react'

import { useWorkflowHost } from './host'
import { KIND_LABEL, type Step } from './model'

/** The host sends data, never executable UI or plugin callbacks. */
export interface PluginBlock {
  block: string
  kind: 'plugin_trigger' | 'plugin_condition' | 'plugin_action'
  version: number
  title: string
  description: string
  fields: Record<string, string>
}

export type BlockFields = { id: string; trigger: boolean; fields: PluginBlock['fields'] }[]
export const PluginBlocks = createContext<PluginBlock[]>([])

/** A server without the extension API still supports ordinary workflow editing. */
export function useBlockCatalog(connection: string, profile: string): PluginBlock[] {
  const { request } = useWorkflowHost()

  const { data } = useQuery({
    queryKey: ['workflow-blocks', connection, profile],
    queryFn: async () => (await request<PluginBlock[]>('/blocks')) ?? [],
    retry: false
  })

  return Array.isArray(data) ? data.filter(b => b.block && b.kind && b.fields) : []
}

function resolve(blocks: PluginBlock[], step: Step) {
  return blocks.find(b => b.block === step.config.block && b.version === step.config.version && b.kind === step.kind)
}

/** Offer declared field names before there is a sample or any private run history. */
export function useBlockFields(steps: Step[]): BlockFields {
  const blocks = useContext(PluginBlocks)

  return useMemo(() => steps.flatMap(step => {
    const block = resolve(blocks, step)

    return block ? [{ id: step.id, trigger: step.kind === 'plugin_trigger', fields: block.fields }] : []
  }), [blocks, steps])
}

export function PluginPicker({ add, disabled }: { add: (block: PluginBlock) => void; disabled: boolean }) {
  const blocks = useContext(PluginBlocks)
  const { Select } = useWorkflowHost()

  if (!blocks.length) { return null }

  return <Select change={key => {
      const block = blocks.find(item => item.block === key)

      if (block) { add(block) }
    }}
    disabled={disabled} label="Add plugin block"
    options={blocks.map(b => ({ value: b.block, label: `${b.title} · ${KIND_LABEL[b.kind]} · ${b.block.split(':')[0]}` }))}
    placeholder="Plugins"
    value="" />
}

export function BlockInspector({ step }: { step: Step }) {
  const block = resolve(useContext(PluginBlocks), step)

  if (!block) {
    return <p role="alert">Unavailable block {step.config.block} v{step.config.version}. Enable a compatible plugin before running.</p>
  }

  return <>
    <code>{block.block} v{block.version}</code>
    <p>{block.description}</p>
    {block.kind === 'plugin_trigger' && <p>Save this workflow, then select it in the plugin.</p>}
    {Object.keys(block.fields).length > 0 && <details open>
      <summary>Output fields</summary>
      {Object.entries(block.fields).map(([name, type]) => <div key={name}>
        <code>{block.kind === 'plugin_trigger' ? 'payload' : `outputs.${step.id}`}.{name}</code> · {type}
      </div>)}
    </details>}
  </>
}
