import './connections.css'

import { useRef, useState } from 'react'
import { useNavigate } from 'react-router'

import { Button } from '@/components/ui/button'
import { Sheet, SheetContent } from '@/components/ui/sheet'
import type { ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { useRootAttribute } from '@/lib/root-attribute'
import { formatDate } from '@/lib/time'
import { cn } from '@/lib/utils'
import type { OAuthProvider } from '@/types/hermes'

import { SETTINGS_ROUTE } from '../../../routes'
import {
  disconnectProviderApp,
  providerAccountLabel,
  providerCanDisconnect,
  startProviderAppSignIn
} from '../data/provider-apps'
import type { ConnectorCardModel } from '../types'

import {
  CARD,
  CARD_BODY,
  CARD_TITLE,
  DisconnectModal,
  HeaderMenu,
  SheetBanner,
  type SheetBannerState,
  SheetHeader,
  SignInCard
} from './connection-sheet-parts'
import { useConnectionsCopy } from './connections-copy'

export interface ProviderConnectionSheetProps {
  card: ConnectorCardModel
  onClose: () => void
  onExitComplete?: () => void
  open?: boolean
  profile: ProfileScope
  provider: OAuthProvider | undefined
}

/**
 * The drawer of a model provider's app (ChatGPT): the same drawer every app opens, holding the account
 * and what it adds, which is models in the model picker rather than tools. Connect and Disconnect are the
 * Providers page's own sign-in and sign-out for that provider.
 */
export function ProviderConnectionSheet({
  card,
  onClose,
  onExitComplete,
  open = true,
  profile,
  provider
}: ProviderConnectionSheetProps) {
  const copy = useConnectionsCopy()
  const { locale } = useI18n()
  const navigate = useNavigate()
  const connectedAt = card.ways.hosted?.connectedAt
  useRootAttribute('data-connection-sheet', true)
  const sheet = useRef<HTMLDivElement | null>(null)
  const connected = card.ways.hosted?.connected === true
  const [banner, setBanner] = useState<SheetBannerState | null>(null)
  const [busy, setBusy] = useState(false)
  const [disconnectOpen, setDisconnectOpen] = useState(false)

  // The sign-in runs in the app's sign-in window; the drawer steps aside for it.
  const signIn = () => {
    onClose()
    startProviderAppSignIn(card, profile)
  }

  const closeDisconnect = () => {
    setDisconnectOpen(false)
    sheet.current?.focus()
  }

  const disconnect = async () => {
    setBanner(null)
    setDisconnectOpen(false)
    setBusy(true)

    try {
      if (await disconnectProviderApp(card, profile).catch(() => false)) {
        onClose()

        return
      }

      setBanner({ kind: 'error', retry: () => void disconnect(), text: copy.sheet.disconnectFailed(card.name) })
    } finally {
      setBusy(false)
    }
  }

  // An inherited, CLI-owned or env-key login is not this page's to clear: the menu keeps only Reconnect.
  const canDisconnect = providerCanDisconnect(provider)
  const menu = connected ? (
    <HeaderMenu
      canReconnect
      disabled={busy}
      kind={canDisconnect ? 'hosted' : 'local'}
      onDisconnect={() => setDisconnectOpen(true)}
      onReconnect={signIn}
    />
  ) : null

  return (
    <Sheet onOpenChange={next => !next && onClose()} open={open}>
      <SheetContent
        aria-describedby={undefined}
        aria-label={card.name}
        className="conn-sheet gap-0 p-0 outline-none sm:max-w-none"
        data-page-surface=""
        data-slot="connection-sheet"
        onEscapeKeyDown={event => {
          if (disconnectOpen) {
            event.preventDefault()
            closeDisconnect()
          }
        }}
        onExitComplete={onExitComplete}
        ref={sheet}
        showCloseButton={false}
        side="right"
      >
        <div aria-hidden={disconnectOpen || undefined} className="flex min-h-0 flex-1 flex-col" inert={disconnectOpen}>
          <SheetHeader card={card} connected={connected} menu={menu} onClose={onClose} />

          <div className="conn-sheet-body min-h-0 flex-1 overflow-y-auto px-6 pb-6" data-sheet-scroll="">
            {banner ? <SheetBanner banner={banner} busy={busy} onDismiss={() => setBanner(null)} /> : null}

            <div className="grid grid-cols-[minmax(0,1fr)] gap-3" data-sheet-reveal="children">
              {connected ? (
                <>
                  <section className={cn(CARD, 'grid gap-2')} data-slot="provider-account">
                    <h3 className={CARD_TITLE}>{copy.sheet.account}</h3>
                    <p className="truncate text-[length:var(--portal-type-body-size)] text-(--portal-text-primary)">
                      {providerAccountLabel(provider) ?? copy.provider.account(card.name)}
                    </p>
                    {connectedAt ? (
                      <p className="text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)">
                        {copy.sheet.connectedOn(formatDate(new Date(connectedAt), locale))}
                      </p>
                    ) : null}
                  </section>
                  <section className={cn(CARD, 'grid gap-3')} data-slot="provider-models">
                    <div>
                      <h3 className={CARD_TITLE}>{copy.provider.models}</h3>
                      <p className={CARD_BODY}>{copy.provider.modelsBody(card.name)}</p>
                    </div>
                    <Button
                      className="justify-self-start"
                      onClick={() => void navigate(`${SETTINGS_ROUTE}?tab=config:model`)}
                      variant="outline"
                    >
                      {copy.provider.chooseMainModel}
                    </Button>
                  </section>
                </>
              ) : (
                <SignInCard appName={card.name} busy={busy} cta={copy.card.connect} noSignIn={false} onConnect={signIn} />
              )}
            </div>
          </div>
        </div>

        {disconnectOpen ? (
          <DisconnectModal
            appName={card.name}
            body={copy.provider.disconnectBody(card.name)}
            busy={busy}
            onCancel={closeDisconnect}
            onConfirm={() => void disconnect()}
          />
        ) : null}
      </SheetContent>
    </Sheet>
  )
}
