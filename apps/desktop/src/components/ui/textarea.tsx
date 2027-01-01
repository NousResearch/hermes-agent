import * as React from 'react'

import { cn } from '@/lib/utils'

import { type ControlVariantProps, controlVariants } from './control'
import { useFieldLabel } from './field-label'

function Textarea({ className, size, ...props }: React.ComponentProps<'textarea'> & ControlVariantProps) {
  const labelledBy = useFieldLabel(props)

  return (
    <textarea
      // Off by default for every consumer — these are code/config/prompt fields,
      // not prose. Callers can re-enable per-instance by passing the prop.
      autoCapitalize="off"
      autoComplete="off"
      autoCorrect="off"
      className={cn(controlVariants({ size }), 'min-h-16', className)}
      data-field-size={size ?? 'default'}
      data-slot="textarea"
      spellCheck={false}
      {...props}
      aria-labelledby={labelledBy}
    />
  )
}

export { Textarea }
