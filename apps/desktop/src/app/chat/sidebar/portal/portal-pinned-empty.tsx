import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'

const copy = {
  en: ['Pin your go-to chats.', 'Drop a chat here to pin it.']
} satisfies { en: [string, string] }

export const pinnedEmptyCopy = redesignCopy('pinnedEmpty', copy)

/** What an empty Pinned shows while a session drag is in flight (HADESK-132): the section stands
 *  down at rest, so this hint comes out with its drop target and goes away with it. */
export function PortalPinnedEmpty() {
  const { locale } = useI18n()
  const [title, hint] = pinnedEmptyCopy(locale)

  return (
    <div className="portal-pinned-empty" data-slot="pinned-empty">
      <span aria-hidden className="portal-pinned-empty-icon"><Codicon name="pinned" size={16} /></span>
      <div><p>{title}</p><p className="text-(--ui-text-tertiary)">{hint}</p></div>
    </div>
  )
}
