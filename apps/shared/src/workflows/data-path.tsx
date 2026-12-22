import { useId } from 'react'

import { useWorkflowHost } from './host'

export type PathOptions = { paths: string[]; types: Map<string, string> }

/** Offer example paths while leaving expressions editable as plain text. */
export function DataPath({
  value,
  change,
  options,
  label = 'Data path'
}: {
  value: string
  change: (next: string) => void
  options: PathOptions
  label?: string
}) {
  const { Combobox: ComboboxInput } = useWorkflowHost()
  const field = useId()
  return (
    <div className="workflows-path-field">
      <label htmlFor={field}>{label}</label>
      <ComboboxInput
        browseOnFocus
        id={field}
        onChange={change}
        options={options.paths}
        placeholder="inputs.step-id.field"
        renderOption={path => (
          <span className="flex min-w-0 items-center gap-2">
            <code className="truncate" title={path}>
              {path}
            </code>
            <span className="shrink-0 text-(--ui-text-tertiary)">{options.types.get(path)}</span>
          </span>
        )}
        value={value}
      />
    </div>
  )
}
