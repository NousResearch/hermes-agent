import { useEffect, useState } from 'react'

import { useI18n } from '@/i18n'

export function SnapshotRetry({ retry, since }: { retry: () => void; since: number }) {
  const { t } = useI18n()
  const [now, setNow] = useState(() => Date.now())

  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 5000)
    return () => window.clearInterval(timer)
  }, [])

  return (
    <div className="flex items-center justify-between gap-3 px-3 py-1 text-xs text-muted-foreground">
      <span>{t.statusStack.rosterDelayed(Math.max(0, Math.floor((now - since) / 1000)))}</span>
      <button className="shrink-0 underline underline-offset-2 hover:text-foreground" onClick={retry} type="button">
        {t.common.refresh}
      </button>
    </div>
  )
}
