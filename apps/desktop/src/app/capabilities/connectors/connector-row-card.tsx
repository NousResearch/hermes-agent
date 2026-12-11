import { Button } from '@/components/ui/button'
import { ConnectorLogo } from '@/components/ui/connector-logo'
import { Switch } from '@/components/ui/switch'
import { useI18n } from '@/i18n'
import { isTurkishUiLocale } from '@/i18n/runtime'
import type { Translations } from '@/i18n/types'
import { connectorIconUrl } from '@/lib/connector-tools'
import { cn } from '@/lib/utils'

import { CatalogMark } from './catalog-mark'
import { connectorKindWord, showsCatalogMark } from './connector-kind'
import type { ConnectorCardModel, ConnectorFact, ConnectorState } from './types'

const STATE_DOT = {
  available: 'bg-(--ui-text-quaternary)',
  broken: 'bg-(--ui-red)',
  connected: 'bg-(--ui-green)',
  connecting: 'bg-(--ui-yellow)',
  expired: 'bg-(--ui-orange)',
  off: 'bg-(--ui-text-quaternary)',
  unknown: 'bg-(--ui-text-quaternary)'
} satisfies Record<ConnectorState, string>

const REASON_TONE = {
  available: '',
  broken: 'text-(--ui-red)',
  connected: '',
  connecting: 'text-(--ui-text-secondary)',
  expired: 'text-(--ui-orange)',
  off: '',
  unknown: ''
} satisfies Record<ConnectorState, string>

function factText(copy: Translations['connectorsPage']['card'], fact: ConnectorFact): string {
  switch (fact.key) {
    case 'tools':
      return copy.fact.tools(fact.count)

    case 'toolsOff':
      return copy.fact.toolsOff(fact.count)

    case 'toolsOn':
      return copy.fact.toolsOn(fact.count)

    default:
      return copy.fact.toolsSomeOn(fact.count, fact.on ?? 0)
  }
}

export interface ConnectorRowCardProps {
  busy?: boolean
  card: ConnectorCardModel
  onOpen: () => void
  onPrefetch?: () => void
  onServerToggle?: (next: boolean) => void
  onVerb?: () => void
  selected?: boolean
}

export function ConnectorRowCard({
  busy = false,
  card,
  onOpen,
  onPrefetch,
  onServerToggle,
  onVerb,
  selected = false
}: ConnectorRowCardProps) {
  const { t } = useI18n()
  const copy = t.connectorsPage.card
  const local = card.residency === 'local'
  const unset = card.state === 'available'

  const stateLabel = local && card.fact ? factText(copy, card.fact) : copy.state[card.stateWord]

  const reason = card.reason ? (card.reason.text ?? copy.reason[card.reason.key]) : undefined

  return (
    <div
      className={cn(
        'relative flex items-center gap-3 rounded-lg border p-3 transition-colors duration-500 hover:transition-none',
        selected
          ? 'border-(--theme-primary) bg-(--ui-row-active-background)'
          : 'border-(--ui-stroke-quaternary) bg-(--ui-bg-elevated) hover:bg-(--chrome-action-hover)'
      )}
      data-connector={card.slug}
      data-slot="connector-row-card"
      onFocus={onPrefetch}
      onPointerEnter={onPrefetch}
    >
      <ConnectorLogo
        className="size-9 shrink-0 rounded-[9px]"
        connector={{ iconUrl: local ? undefined : connectorIconUrl(card.slug), name: card.slug, title: card.name }}
      />

      <div className="grid min-w-0 flex-1 gap-0.5">
        <div className="flex min-w-0 flex-wrap items-center gap-x-1.5 gap-y-0.5">
          <button
            className="min-w-0 truncate text-[0.8125rem] font-semibold text-(--ui-text-primary) outline-none after:absolute after:inset-0 after:rounded-lg focus-visible:after:outline-hidden focus-visible:after:ring-[0.1875rem] focus-visible:after:ring-ring/50"
            onClick={onOpen}
            type="button"
          >
            {card.name}
            <span className="sr-only">{` — ${copy.open(card.name)}`}</span>
          </button>

          <span className="shrink-0 text-[0.6875rem] text-(--ui-text-tertiary)">{connectorKindWord(card, copy)}</span>

          {showsCatalogMark(card) ? <CatalogMark /> : null}

          <AccountSummary card={card} />
        </div>

        <SecondLine card={card} reason={reason} />
      </div>

      <CardLane
        busy={busy}
        card={card}
        onServerToggle={local && card.plugin === undefined ? onServerToggle : undefined}
        onVerb={onVerb}
        stateLabel={stateLabel}
        withDot={!unset}
      />
    </div>
  )
}

function CardLane({
  busy,
  card,
  onServerToggle,
  onVerb,
  stateLabel,
  withDot
}: {
  busy: boolean
  card: ConnectorCardModel
  onServerToggle?: (next: boolean) => void
  onVerb?: () => void
  stateLabel: string
  withDot: boolean
}) {
  const { t } = useI18n()
  const copy = t.connectorsPage.card
  const server = card.ways.local
  const fact = card.residency === 'hosted' && card.fact ? factText(copy, card.fact) : null

  return (
    <div className="relative z-10 flex w-[7.75rem] shrink-0 flex-col items-end gap-1">
      <span className="flex items-center gap-1.5 text-[0.6875rem] text-(--ui-text-secondary)">
        {withDot ? (
          <span aria-hidden className={cn('size-[5px] shrink-0 rounded-full', STATE_DOT[card.state])} />
        ) : null}
        <span className="truncate">{stateLabel}</span>
      </span>

      {server && onServerToggle ? (
        <Switch
          aria-label={server.serverEnabled ? copy.turnServerOff(card.name) : copy.turnServerOn(card.name)}
          checked={server.serverEnabled ?? false}
          onCheckedChange={onServerToggle}
          size="xs"
        />
      ) : null}

      {card.verb && onVerb ? (
        <Button
          disabled={busy}
          loading={busy}
          onClick={onVerb}
          size="xs"
          variant={card.state === 'available' ? 'outline' : 'secondary'}
        >
          {copy.verb[card.verb]}
        </Button>
      ) : null}

      {card.verb === undefined && fact !== null ? (
        <span className="truncate text-[0.6875rem] text-(--ui-text-tertiary)">{fact}</span>
      ) : null}
    </div>
  )
}

/** The connected account's name, or how many accounts the app has when there are several. */
function AccountSummary({ card }: { card: ConnectorCardModel }) {
  const { t } = useI18n()
  const accounts = card.ways.hosted?.accounts ?? []
  const summary = accounts.length > 1 ? t.connectorsPage.accounts.count(accounts.length) : accounts[0]?.alias

  return summary ? (
    <span
      className="min-w-0 truncate text-[0.6875rem] text-(--ui-text-secondary)"
      data-slot="connector-account-summary"
    >
      {summary}
    </span>
  ) : null
}

/** Connector/platform catalog descriptions arrive in English from the
 *  backend catalog; show Turkish when the UI language is Turkish. */
const TR_CATALOG_DESCRIPTIONS: Record<string, string> = {
  'Chat with Hermes over ntfy push topics (ntfy.sh or self-hosted).':
    'Hermes ile ntfy anlık bildirim konuları üzerinden sohbet edin (ntfy.sh ya da kendi sunucunuz).',
  'Connect Hermes to Discord DMs, channels, and threads.':
    'Hermes’i Discord özel mesajlarına, kanallarına ve başlıklarına bağlayın.',
  'Connect Hermes to Google Chat via Cloud Pub/Sub.': 'Hermes’i Cloud Pub/Sub üzerinden Google Chat’e bağlayın.',
  'Connect Hermes to Mattermost channels and direct messages.':
    'Hermes’i Mattermost kanallarına ve özel mesajlarına bağlayın.',
  'Connect Hermes to Microsoft Teams chats via the Bot Framework.':
    'Hermes’i Bot Framework üzerinden Microsoft Teams sohbetlerine bağlayın.',
  'Connect through a signal-cli REST bridge.': 'signal-cli REST köprüsü üzerinden bağlanın.',
  'Expose Hermes as an OpenAI-compatible HTTP API for tools like Open WebUI.':
    'Hermes’i Open WebUI gibi araçlar için OpenAI uyumlu bir HTTP API’si olarak sunun.',
  'Generic relay adapter fronted by the Hermes Relay connector.':
    'Hermes Relay bağlayıcısının ön yüzünde yer alan genel aktarma bağdaştırıcısı.',
  'Investigate issues, events, and releases': 'Sorunları, olayları ve sürümleri araştırın',
  'Investigate monitors, incidents, and logs': 'Monitörleri, olayları ve günlükleri araştırın',
  'Join a Raft workspace as an external agent.': 'Bir Raft çalışma alanına dış ajan olarak katılın.',
  'Manage Postgres projects and branches, and run SQL': 'Postgres projelerini ve dallarını yönetin, SQL çalıştırın',
  'Manage projects, databases, and functions': 'Projeleri, veritabanlarını ve işlevleri yönetin',
  'Manage projects, services, and deployments': 'Projeleri, hizmetleri ve dağıtımları yönetin',
  'Manage projects and deployments, and read logs': 'Projeleri ve dağıtımları yönetin, günlükleri okuyun',
  'Manage SQLite databases and groups': 'SQLite veritabanlarını ve gruplarını yönetin',
  'Manage zones, DNS, Workers, and storage': 'Bölgeleri, DNS’yi, Workers’ı ve depolamayı yönetin',
  'No extra packages needed (stdlib only)': 'Ek paket gerekmez (yalnızca standart kitaplık)',
  'Receive events from GitHub, GitLab, and other webhook sources.':
    'GitHub, GitLab ve diğer webhook kaynaklarından olay alın.',
  'Receive Microsoft Graph change notifications (Teams meetings, Outlook, …).':
    'Microsoft Graph değişiklik bildirimlerini alın (Teams toplantıları, Outlook, …).',
  'Relay messages between an IRC channel (or DMs) and Hermes.':
    'İletileri bir IRC kanalı (ya da özel mesajlar) ile Hermes arasında aktarın.',
  'Run Hermes from Telegram DMs, groups, and topics.':
    'Hermes’i Telegram özel mesajlarından, gruplarından ve konularından çalıştırın.',
  'Search, read, and edit pages and databases': 'Sayfalarda arama yapın, okuyun ve düzenleyin',
  'Send and manage transactional email': 'İşlemsel e-postaları gönderin ve yönetin',
  'Send and receive text messages via Twilio.': 'Twilio üzerinden kısa mesaj gönderin ve alın.',
  'Talk to Hermes over SimpleX Chat via a local simplex-chat daemon.':
    'Hermes’le yerel bir simplex-chat arka plan süreci üzerinden SimpleX Chat’te konuşun.',
  'Talk to Hermes through an IMAP/SMTP mailbox.': 'Hermes’le IMAP/SMTP posta kutusu üzerinden konuşun.',
  'Use Hermes from LINE via the LINE Messaging API webhook.':
    'Hermes’i LINE Messaging API webhook’u üzerinden LINE’da kullanın.',
  'Use Hermes from Slack via Socket Mode. Add allowed Slack member IDs so connected bots can respond.':
    'Hermes’i Slack’te Socket Mode ile kullanın. Bağlı botların yanıt verebilmesi için izin verilen Slack üye kimliklerini ekleyin.',
  'Use Hermes in Matrix rooms and direct messages.': 'Hermes’i Matrix odalarında ve özel mesajlarda kullanın.',
  'Use Hermes through iMessage via a BlueBubbles server.':
    'Hermes’i BlueBubbles sunucusu üzerinden iMessage ile kullanın.',
  "Use Hermes through iMessage via Photon's managed Spectrum platform.":
    'Hermes’i iMessage üzerinden, Photon’un yönettiği Spectrum platformuyla kullanın.',
  'Use Hermes through the bundled WhatsApp bridge with QR-based auth.':
    'Hermes’i birlikte gelen WhatsApp köprüsüyle, QR koduna dayalı doğrulama kullanarak kullanın.',
  "Use Hermes via Meta's hosted WhatsApp Cloud API (no local bridge).":
    'Hermes’i Meta’nın barındırılan WhatsApp Cloud API’si üzerinden kullanın (yerel köprü gerekmez).',
  "Read and edit bases, tables, and records": "Bazları, tabloları ve kayıtları okuyup düzenleyin",
  "Find contacts and manage outreach": "Kişileri bulun ve iletişim çalışmalarını yönetin",
  "Read and manage tasks and projects": "Görevleri ve projeleri okuyup yönetin",
  "Read and manage candidates, jobs, and interviews": "Adayları, iş ilanlarını ve görüşmeleri okuyup yönetin",
  "Find, read, and manage files and folders": "Dosyaları ve klasörleri bulun, okuyun ve yönetin",
  "Read bookings and manage scheduling links": "Rezervasyonları okuyun ve planlama bağlantılarını yönetin",
  "Find, create, and edit designs": "Tasarımları bulun, oluşturun ve düzenleyin",
  "Query ClickHouse Cloud data": "ClickHouse Cloud verilerini sorgulayın",
  "Search, read, and write wiki pages": "Wiki sayfalarını arayın, okuyun ve yazın",
  "Manage people, campaigns, and broadcasts": "Kişileri, kampanyaları ve yayınları yönetin",
  "Investigate metrics, logs, incidents, and dashboards": "Metrikleri, günlükleri, olayları ve panoları inceleyin",
  "Post and moderate in a server as a bot": "Bir sunucuda bot olarak gönderi paylaşın ve moderasyon yapın",
  "Read, search, draft, and send email": "E-postaları okuyun, arayın, taslak oluşturun ve gönderin",
  "Read your schedule and create or change events": "Programınızı okuyun; etkinlik oluşturun veya değiştirin",
  "Read, write, and edit documents": "Belgeleri okuyun, yazın ve düzenleyin",
  "Find, read, and organise files": "Dosyaları bulun, okuyun ve düzenleyin",
  "Create, read, and edit presentations": "Sunumları oluşturun, okuyun ve düzenleyin",
  "Read and manage to-do lists": "Yapılacaklar listelerini okuyup yönetin",
  "Search meeting notes and transcripts": "Toplantı notlarını ve dökümlerini arayın",
  "Read conversations, contacts, and help articles": "Görüşmeleri, kişileri ve yardım makalelerini okuyun",
  "Search, create, and update issues": "Sorunları arayın, oluşturun ve güncelleyin",
  "Search, create, and update issues and projects": "Sorunları ve projeleri arayın, oluşturun ve güncelleyin",
  "Run questions and read dashboards": "Sorguları çalıştırın ve panoları okuyun",
  "Search and read product documentation": "Ürün belgelerini arayıp okuyun",
  "Create, send, and track documents": "Belgeleri oluşturun, gönderin ve takip edin",
  "Look up people and company records": "Kişileri ve şirket kayıtlarını sorgulayın",
  "Read and answer customer support threads": "Müşteri destek görüşmelerini okuyup yanıtlayın",
  "Query product analytics and feature flags": "Ürün analizlerini ve özellik bayraklarını sorgulayın",
  "Research keywords, domains, and competitors": "Anahtar kelimeleri, alan adlarını ve rakipleri araştırın",
  "Send email and manage lists and templates": "E-posta gönderin; listeleri ve şablonları yönetin",
  "Manage products, orders, and customers": "Ürünleri, siparişleri ve müşterileri yönetin",
  "Read and post messages, and search channels": "Mesajları okuyup gönderin ve kanalları arayın",
  "Read and manage customers, products, and payments": "Müşterileri, ürünleri ve ödemeleri okuyup yönetin",
  "Connect Hermes to a QQ Bot from the QQ Open Platform.": "Hermes'i QQ Open Platform üzerinden bir QQ Bot'a bağlayın.",
  "Connect a personal WeChat account through Tencent's iLink Bot API.": "Tencent'in iLink Bot API'si üzerinden kişisel bir WeChat hesabını bağlayın.",
  "Feishu / Lark messaging platform (DMs, groups and topics over the official lark-oapi SDK in WebSocket or webhook mode, QR scan-to-create onboarding, native images, files, audio and video, interactive approval and clarify cards, DM pairing and group @mention policies, drive document-comment replies, meeting invites, cron home-channel delivery) plus the feishu_doc / feishu_drive toolsets (feishu_doc_read, feishu_drive_list_comments, feishu_drive_list_comment_replies, feishu_drive_reply_comment, feishu_drive_add_comment).": "Feishu / Lark mesajlaşma platformu (resmî lark-oapi SDK'sı ile WebSocket veya webhook kipinde özel mesajlar, gruplar ve konular, QR koduyla tarayarak oluşturma akışı, yerel görseller, dosyalar, ses ve video, etkileşimli onay ve açıklama kartları, özel mesaj eşleştirme ve grup @bahsetme kuralları, sürücü belge yorumu yanıtları, toplantı davetleri, zamanlanmış görev ana kanal teslimi) ve feishu_doc / feishu_drive araç takımları (feishu_doc_read, feishu_drive_list_comments, feishu_drive_list_comment_replies, feishu_drive_reply_comment, feishu_drive_add_comment).",
  "messages, media, documents and comment threads travel between Feishu / Lark's servers (open.feishu.cn or open.larksuite.com) and your Hermes gateway using your own app ID and app secret.": "mesajlar, medya, belgeler ve yorum dizileri, kendi uygulama kimliğiniz ve uygulama sırrınız kullanılarak Feishu / Lark sunucuları (open.feishu.cn veya open.larksuite.com) ile Hermes ağ geçidiniz arasında gidip gelir.",
  "Home Assistant gateway platform (state-change events in, persistent notifications and cron notify delivery out) plus the homeassistant toolset (ha_list_entities, ha_get_state, ha_list_services, ha_call_service).": "Home Assistant ağ geçidi platformu (gelen durum değişikliği olayları, giden kalıcı bildirimler ve zamanlanmış görev bildirim teslimi) ve homeassistant araç takımı (ha_list_entities, ha_get_state, ha_list_services, ha_call_service).",
  "Talk to Hermes from a Stream voice ring.": "Hermes ile bir Stream sesli halkası üzerinden görüşün.",
  "opens an HTTP listener on 127.0.0.1 only (port 8655); you choose how it is reached from the internet (Tailscale Funnel, a Cloudflare named tunnel, a reverse proxy) and the plugin starts no tunnel itself; every request must carry Stream's HMAC-SHA256 signature, checked against a signing secret stored through Hermes as STREAM_WEBHOOK_SECRET; the platform is trusted_inbound, so signed requests skip user allowlists and pairing, and spoken text is never read as a gateway command; with the default STREAM_FILTER=instruction every utterance you say to your ring is sent to your configured model, which decides whether it was meant for Hermes (prefix or mention filters it on your machine first); talks to Stream only through your own Stream MCP connection in Hermes, after you add it to the plugin's mcp_allowlist: it lists folders, creates or updates the Hermes folder, saves notes there, and reads your last few interactions to see what Stream answered; during setup it posts one empty request to the public address you give it and checks local ports 20241-20245 for a Cloudflare quick tunnel so it can warn you; keeps your webhook address and last-request times in stream_session.json and a log of the ring conversation (about 1 MB) in logs/stream-ring.jsonl under the Hermes home; one Python dependency (aiohttp>=3.10,<4); no shell commands, child processes, telemetry or self-update.": "yalnızca 127.0.0.1 üzerinde bir HTTP dinleyicisi açar (bağlantı noktası 8655); internetten nasıl erişileceğini siz seçersiniz (Tailscale Funnel, bir Cloudflare tüneli, bir ters vekil) ve eklenti kendi başına tünel başlatmaz; her istek, STREAM_WEBHOOK_SECRET olarak Hermes üzerinden saklanan bir imzalama sırrıyla denetlenen Stream'in HMAC-SHA256 imzasını taşımalıdır; platform trusted_inbound olduğundan imzalı istekler kullanıcı izin listelerini ve eşleştirmeyi atlar ve konuşulan metin asla ağ geçidi komutu olarak okunmaz; varsayılan STREAM_FILTER=instruction ile halkanıza söylediğiniz her söz, Hermes'e yönelik olup olmadığına yapılandırılmış modeliniz karar vermek üzere modele gönderilir (önek ya da bahsetme filtreleri önce makinenizde eler); Stream ile yalnızca Hermes'teki kendi Stream MCP bağlantınız üzerinden, eklentinin mcp_allowlist'ine ekledikten sonra görüşür: klasörleri listeler, Hermes klasörünü oluşturur ya da günceller, oraya notlar kaydeder ve Stream'in ne yanıt verdiğini görmek için son etkileşimlerinizi okur; kurulum sırasında verdiğiniz genel adrese bir boş istek gönderir ve sizi uyarabilmek için Cloudflare hızlı tüneli amacıyla 20241-20245 arası yerel bağlantı noktalarını denetler; webhook adresinizi ve son istek zamanlarınızı stream_session.json içinde, halka görüşmesinin günlüğünü (yaklaşık 1 MB) Hermes ana dizini altındaki logs/stream-ring.jsonl içinde saklar; bir Python bağımlılığı (aiohttp>=3.10,<4); kabuk komutu, alt süreç, telemetri ya da kendini güncelleme yoktur.",
  "X Chat gateway platform: talk to Hermes in X's end-to-end encrypted DMs.": "X Chat ağ geçidi platformu: Hermes ile X'in uçtan uca şifreli özel mesajlarında görüşün.",
  "Weixin (personal WeChat) messaging platform over Tencent's iLink Bot API: QR login in `hermes gateway setup`, DMs with pairing or allowlists, native images, video, voice and documents through the encrypted CDN, and cron home-channel delivery (deliver=weixin).": "Weixin (kişisel WeChat) mesajlaşma platformu, Tencent'in iLink Bot API'si üzerinden: `hermes gateway setup` içinde QR ile giriş, eşleştirme ya da izin listeleriyle özel mesajlar, şifreli CDN üzerinden yerel görseller, video, ses ve belgeler ve zamanlanmış görev ana kanal teslimi (deliver=weixin).",
  "messages and media travel between Tencent's iLink servers (ilinkai.weixin.qq.com, novac2c.cdn.weixin.qq.com) and your Hermes gateway using the bot token from your own QR login, which is saved in your profile's .env and weixin/accounts/.": "mesajlar ve medya, kendi QR girişinizden gelen bot belirteci kullanılarak Tencent'in iLink sunucuları (ilinkai.weixin.qq.com, novac2c.cdn.weixin.qq.com) ile Hermes ağ geçidiniz arasında gidip gelir; belirteç profilinizin .env dosyasında ve weixin/accounts/ içinde saklanır.",
}

export function catalogDescription(description: string): string {
  if (!isTurkishUiLocale()) {
    return description
  }

  const text = description.trim()

  if (text.startsWith('Requires the buzz CLI binary')) {
    return 'buzz CLI ikili dosyası gerekir (https://github.com/block/buzz); PATH’te ya da BUZZ_CLI_PATH konumunda bulunmalıdır'
  }

  const mapped = TR_CATALOG_DESCRIPTIONS[text]

  if (mapped) {
    return mapped
  }

  // The portal catalog's formulaic blurbs ("Use X through Hermes") share one shape.
  const throughHermes = text.match(/^Use (.+) through Hermes$/)

  return throughHermes ? `Hermes üzerinden ${throughHermes[1]} kullanın` : text
}

function SecondLine({ card, reason }: { card: ConnectorCardModel; reason?: string }) {
  if (reason) {
    return <p className={cn('truncate text-[0.72rem]', REASON_TONE[card.state])}>{reason}</p>
  }

  return card.description ? (
    <p className="line-clamp-2 text-[0.72rem] leading-snug text-(--ui-text-secondary)">{catalogDescription(card.description)}</p>
  ) : null
}
