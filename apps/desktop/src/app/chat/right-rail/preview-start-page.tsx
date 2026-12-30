import { PanelEmpty } from '@/app/overlays/panel'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { RowButton } from '@/components/ui/row-button'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { clearRecentPages, removeRecentPage, useRecentPages } from '@/store/browser-recents'
import { usePortalShell } from '@/store/shell-variant'

import { recentPageText } from './preview-address-field'

const MAX_SHOWN = 20

/** The empty Browser page: the latest pages the user visited, or how to begin. */
export function PreviewStartPage({ onOpen, profile }: { onOpen: (url: string) => void; profile: string }) {
  const { t } = useI18n()
  const copy = t.preview.web
  const recent = useRecentPages(profile)
  const portal = usePortalShell()

  if (!portal || recent.length === 0) {
    return (
      <div className="absolute inset-0 grid bg-background">
        <PanelEmpty description={copy.blankPageBody} icon="globe" />
      </div>
    )
  }

  return (
    <div className="absolute inset-0 overflow-y-auto bg-background px-3 py-4" data-slot="browser-recent-pages">
      <div className="mx-auto max-w-xl">
        <div className="flex items-center justify-between gap-2 pb-1 pl-2">
          <h2 className="text-sm font-medium text-foreground">{copy.recentPages}</h2>
          <Button onClick={() => clearRecentPages(profile)} size="xs" type="button" variant="ghost">
            {copy.clearRecentPages}
          </Button>
        </div>
        <ul>
          {recent.slice(0, MAX_SHOWN).map(page => {
            const { detail, title } = recentPageText(page)

            return (
              <li className="row-hover flex items-center gap-1 rounded-md pr-1" key={page.url}>
                <RowButton
                  className="min-w-0 flex-1 rounded-md px-2 py-1.5 text-left"
                  onClick={() => onOpen(page.url)}
                >
                  <span className="block truncate text-xs text-foreground">{title}</span>
                  {detail ? <span className="block truncate text-[0.6875rem] text-(--ui-text-tertiary)">{detail}</span> : null}
                </RowButton>
                <Tip label={copy.removeRecentPage(title)}>
                  <Button
                    aria-label={copy.removeRecentPage(title)}
                    data-slot="browser-recent-remove"
                    onClick={() => removeRecentPage(profile, page.url)}
                    size="icon-xs"
                    type="button"
                    variant="ghost"
                  >
                    <Codicon name="close" size="0.75rem" />
                  </Button>
                </Tip>
              </li>
            )
          })}
        </ul>
      </div>
    </div>
  )
}
