import { useId } from 'react'

import type { CatalogModelKey } from '@/api/profiles'
import { Checkbox } from '@/components/ui/checkbox'

import { useMarketCopy } from './market-copy'

interface ModelKeyOptionProps {
  /** Absent on an older gateway, null when a new agent needs no key of its own. */
  modelKey: CatalogModelKey | null | undefined
  checked: boolean
  disabled: boolean
  onChange: (checked: boolean) => void
}

/** Whether the new copy can answer, and the one-time offer to copy the model's key to it. */
export function ModelKeyOption({ modelKey, checked, disabled, onChange }: ModelKeyOptionProps) {
  const copy = useMarketCopy()
  const id = useId()
  if (modelKey === null) {
    return null
  }
  if (!modelKey) {
    return <p className="market-quiet">{copy.mayNeedKey}</p>
  }
  return (
    <div className="market-model-key">
      {!checked && <p role="note">{copy.needsKey}</p>}
      <div>
        <Checkbox
          aria-describedby={`${id}-help`}
          checked={checked}
          disabled={disabled}
          id={id}
          onCheckedChange={value => onChange(value === true)}
        />
        <label htmlFor={id}>{copy.useKey}</label>
        <p className="market-quiet" id={`${id}-help`}>
          {copy.copiesKey(modelKey.name ?? copy.yourModelKey)}
        </p>
      </div>
    </div>
  )
}
