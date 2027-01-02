import { useStore } from '@nanostores/react'

import { Button } from '@/components/ui/button'
import { Loader } from '@/components/ui/loader'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { ExternalLink, Monitor } from '@/lib/icons'
import { $localAgentPending, runLocalAgent } from '@/store/local-agent'
import { isMainWindow, reloadWithoutLaunchRoute } from '@/store/windows'

import { LocalAgentCard } from './local-agent-card'
import { useLocalAgent } from './use-local-agent'

async function startLocalAgent(): Promise<void> {
  const state = await runLocalAgent('start')

  // Electron reconnects only the main window.
  if (state?.status === 'ready' && !state.error && !isMainWindow()) {
    reloadWithoutLaunchRoute()
  }
}

interface LocalAgentWelcomeButtonProps {
  offered: boolean
  onChoose: () => void
  onDownload: () => void
}

export function LocalAgentWelcomeButton({ offered, onChoose, onDownload }: LocalAgentWelcomeButtonProps) {
  const { t } = useI18n()

  const button = (
    <Button
      className="gap-2 whitespace-normal"
      onClick={offered ? onChoose : onDownload}
      size="touch"
      variant="secondary"
    >
      <Monitor className="size-4" />
      {t.install.runLocally}
      {!offered && <ExternalLink />}
    </Button>
  )

  return offered ? button : <Tip label={t.install.fullDesktopDownload}>{button}</Tip>
}

export function LocalAgentWelcome({ onBack }: { onBack: () => void }) {
  const { t } = useI18n()
  const state = useLocalAgent()
  const starting = useStore($localAgentPending) === 'start'
  const start = () => void startLocalAgent()

  const back = (
    <Button disabled={starting} onClick={onBack} size="lg" variant="ghost">
      {t.common.back}
    </Button>
  )

  if (!state) {
    return (
      <div className="grid gap-5">
        <p className="text-lg font-medium" role="status">
          {t.install.runLocally}
        </p>
        <Loader className="mx-auto grid size-6 text-(--ui-text-tertiary)" />
        <div>{back}</div>
      </div>
    )
  }

  return (
    <LocalAgentCard
      back={back}
      onDone={job => {
        if (job === 'install') {
          start()
        }
      }}
      onOpen={start}
      surface="welcome"
    />
  )
}
