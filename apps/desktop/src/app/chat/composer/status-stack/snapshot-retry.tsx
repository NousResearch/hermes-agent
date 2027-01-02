import { useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'

interface RetryProps {
  retry: () => void
  since: number
}

export function SnapshotRetry({ retry, since }: RetryProps) {
  const { t } = useI18n()
  const [now, setNow] = useState(() => Date.now())

  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 5000)
    return () => window.clearInterval(timer)
  }, [])

  return (
    <div className="flex items-center justify-between gap-3 px-3 py-1 text-xs text-muted-foreground">
      <span>{t.statusStack.rosterDelayed(Math.max(0, Math.floor((now - since) / 1000)))}</span>
      <Button className="shrink-0" onClick={retry} size="inline" variant="textStrong">
        {t.common.refresh}
      </Button>
    </div>
  )
}
