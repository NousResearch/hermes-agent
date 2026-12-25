import { CatalogInstallCard } from '@/components/assistant-ui/catalog-install-tool'
import { ConnectorDirectoryCard } from '@/components/assistant-ui/connector-directory-card'
import { ConnectorOffer } from '@/components/assistant-ui/connector-tool'
import { McpSetupOffer } from '@/components/assistant-ui/mcp-setup-tool'
import type { ChatCard } from '@/store/cards'
import { connectOffer, continueConnect, isCatalogOffer } from '@/store/connect-card'

/** One call asks for one kind of thing: a list to browse, catalog installs, MCP servers or hosted apps. */
export function ConnectBody({ card }: { card: ChatCard }) {
  const offer = connectOffer(card)

  if (!offer) {
    return null
  }

  if (offer.data.display) {
    return <ConnectorDirectoryCard onContinue={() => continueConnect(offer)} suggested={offer.data.display.suggested} />
  }

  if (isCatalogOffer(offer)) {
    return <CatalogInstallCard offer={offer} />
  }

  return offer.targets.some(target => target.kind === 'mcp') ? (
    <McpSetupOffer offer={offer} />
  ) : (
    <ConnectorOffer offer={offer} />
  )
}
