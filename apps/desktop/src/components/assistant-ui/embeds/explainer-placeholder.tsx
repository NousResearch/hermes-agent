'use client'

import { WIDGET_SHELL_CLASS } from '@/components/chat/widget-shell'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'

/**
 * What an ```explainer fence shows until it parses into a spec: while the
 * message streams, while the renderer chunk loads, and when the final fence
 * is malformed. It never prints the fence body, because only the parsed spec
 * is credential-masked; a raw (or partial) fence can carry a sample password
 * or token in clear.
 */
export function ExplainerPlaceholder({ code, streaming }: { code: string; streaming?: boolean }) {
  const { t } = useI18n()
  const copy = t.artifactCard
  const lines = code ? code.split('\n').length : 0

  return (
    <span
      className={cn(WIDGET_SHELL_CLASS, 'not-prose my-1.5 flex w-full max-w-md items-center gap-2.5')}
      data-slot="aui_explainer-placeholder"
      data-state={streaming ? 'streaming' : 'pending'}
    >
      <Codicon className="shrink-0 text-muted-foreground" name="type-hierarchy-sub" />
      <span
        className={cn(
          'min-w-0 flex-1 truncate text-[length:var(--conversation-text-font-size)] font-medium text-foreground',
          streaming && 'shimmer text-foreground/55'
        )}
      >
        {streaming ? copy.generating(lines) : copy.kind.explainer}
      </span>
    </span>
  )
}
