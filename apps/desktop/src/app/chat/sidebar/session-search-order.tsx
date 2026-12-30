import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'

interface SessionSearchOrderProps {
  query: string
  newest: boolean
  onChange: (value: boolean) => void
}

export function SessionSearchOrder({ query, newest, onChange }: SessionSearchOrderProps) {
  const { t } = useI18n()
  const label = t.catalog

  if (!query.trim()) {
    return null
  }

  return (
    <Tip label={newest ? label.relevance : label.newest}>
      <Button
        aria-label={label.newest}
        aria-pressed={newest}
        onClick={() => onChange(!newest)}
        size="icon"
        variant="ghost"
      >
        <Codicon aria-hidden name={newest ? 'clock' : 'sort-precedence'} size="0.875rem" />
      </Button>
    </Tip>
  )
}
