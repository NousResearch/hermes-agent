import { useI18n } from '@/i18n'
import { isBrowserHostedDesktop } from '@/lib/platform'

const THREAD = 'codex://threads/'
const MARKER = '#codex-thread/'
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i

// Carry only a thread ID through Markdown. Never allow a custom scheme on anchors.
export function codexThreadMarkdownHref(url: string) {
  if (!url.startsWith(THREAD)) {
    return null
  }

  const id = url.slice(THREAD.length)

  return UUID.test(id) && isBrowserHostedDesktop() ? MARKER + id : null
}

export function codexThreadFromMarkdownHref(href?: string) {
  if (!href?.startsWith(MARKER)) {
    return null
  }

  // A fragment can also be authored directly. Validate again at the handoff boundary.
  const id = href.slice(MARKER.length)

  return UUID.test(id) && isBrowserHostedDesktop() ? id : null
}

export function CodexThreadLink({ children, id }: { children: string; id: string }) {
  const { t } = useI18n()
  const target = THREAD + id

  return (
    <button
      className="cursor-pointer text-primary underline underline-offset-2"
      onClick={() => {
        if (window.confirm(`${t.artifactCard.open} Codex?\n\n${target}`)) {
          window.open(target, '_self', 'noopener,noreferrer')
        }
      }}
      title={target}
      type="button"
    >
      {children}
    </button>
  )
}
