import type { MessagingEnvVarInfo, MessagingPlatformInfo, PairingUser } from '@/hermes'
import type { Translations } from '@/i18n'
import { getRuntimeI18nLocale, isTurkishUiLocale } from '@/i18n/runtime'

const FIELD_COPY: Record<string, { advanced?: boolean }> = {
  TELEGRAM_PROXY: { advanced: true },
  DISCORD_REPLY_TO_MODE: { advanced: true },
  DISCORD_ALLOW_ALL_USERS: { advanced: true },
  DISCORD_HOME_CHANNEL: { advanced: true },
  DISCORD_HOME_CHANNEL_NAME: { advanced: true },
  BLUEBUBBLES_ALLOW_ALL_USERS: { advanced: true },
  MATTERMOST_ALLOW_ALL_USERS: { advanced: true },
  MATTERMOST_HOME_CHANNEL: { advanced: true },
  QQ_ALLOW_ALL_USERS: { advanced: true },
  QQBOT_HOME_CHANNEL: { advanced: true },
  QQBOT_HOME_CHANNEL_NAME: { advanced: true },
  WHATSAPP_ENABLED: { advanced: true },
  WHATSAPP_MODE: { advanced: true }
}

const FIELD_COPY_TR: Record<string, { label: string; help: string }> = {
  WHATSAPP_CLOUD_PHONE_NUMBER_ID: { label: "WhatsApp Cloud telefon numarası kimliği", help: "Meta Uygulama Panosu'ndaki WhatsApp telefon numarası kimliği (WhatsApp → API Kurulumu)" },
  WHATSAPP_CLOUD_ACCESS_TOKEN: { label: "WhatsApp Cloud erişim jetonu", help: "Kalıcı Sistem Kullanıcısı erişim jetonu" },
  WHATSAPP_CLOUD_APP_SECRET: { label: "WhatsApp Cloud uygulama gizli anahtarı", help: "Uygulama gizli anahtarı — X-Hub-Signature-256 webhook doğrulaması için HMAC anahtarı" },
  WHATSAPP_CLOUD_VERIFY_TOKEN: { label: "WhatsApp Cloud doğrulama jetonu", help: "Webhook doğrulama el sıkışması için paylaşılan gizli anahtar (hub.verify_token)" },
  WHATSAPP_CLOUD_APP_ID: { label: "WhatsApp Cloud uygulama kimliği", help: "Meta uygulama kimliği (isteğe bağlı)" },
  WHATSAPP_CLOUD_WABA_ID: { label: "WhatsApp Business Account kimliği", help: "WhatsApp Business Account kimliği; ayarlıysa gelen webhook'lar bununla eşleşmelidir" },
  WHATSAPP_CLOUD_WEBHOOK_HOST: { label: "Webhook ana bilgisayarı", help: "Webhook bağlama adresi (ayarlı değilse çift yığınlı tüm arabirimler)" },
  WHATSAPP_CLOUD_WEBHOOK_PORT: { label: "Webhook bağlantı noktası", help: "Webhook bağlama bağlantı noktası (varsayılan: 8090)" },
  WHATSAPP_CLOUD_WEBHOOK_PATH: { label: "Webhook yolu", help: "Webhook yolu (varsayılan: /whatsapp/webhook)" },
  WHATSAPP_CLOUD_API_VERSION: { label: "Graph API sürümü", help: "Graph API sürümü (varsayılan: v20.0)" },
  WHATSAPP_CLOUD_ALLOWED_USERS: { label: "İzin verilen telefon numaraları (virgülle ayrılmış)", help: "Botla görüşmesine izin verilen, virgülle ayrılmış WhatsApp telefon numaraları" },
  WHATSAPP_CLOUD_ALLOW_ALL_USERS: { label: "Tüm kullanıcılara izin verilsin mi? (true/false)", help: "Herhangi bir WhatsApp kullanıcısının botu tetiklemesine izin verin (yalnızca geliştirme)" },
  WHATSAPP_CLOUD_DM_POLICY: { label: "DM politikası", help: "DM politikası: open | allowlist | disabled (ayarlı değilse WHATSAPP_DM_POLICY kullanılır)" },
  WHATSAPP_CLOUD_HOME_CHANNEL: { label: "Ana kanal telefon numarası", help: "Zamanlanmış görev ve bildirim teslimi için varsayılan telefon numarası" },
  A2A_AGENT_NAME: { label: "A2A ajan adı", help: "Bu ajanın Agent Card'ında duyurulan adı (varsayılan: ana bilgisayar adından türetilir)." },
  A2A_ALLOW_ALL_USERS: { label: "Tüm A2A eşlerine izin verilsin mi? (true/false)", help: "Kimliği doğrulanmış herhangi bir A2A eşinin ajana erişmesine izin verin (yalnızca geliştirme)." },
  A2A_BEARER_TOKEN: { label: "A2A paylaşılan bearer jetonu (yalnızca yerel için boş bırakın)", help: "Gelen A2A çağrıları için paylaşılan bearer jetonu (kimlik çağıranın IP adresine döner). Hiçbir türde jeton yoksa yalnızca 127.0.0.1'e bağlanır (uzaktan erişim yok)." },
  A2A_HOME_CHANNEL: { label: "A2A ana kanalı (ya da boş)", help: "deliver=a2a için zamanlanmış görev ve bildirim teslim hedefi olarak kullanılan görev/bağlam kimliği." },
  A2A_HOST: { label: "A2A bağlama ana bilgisayarı (varsayılan 127.0.0.1)", help: "Gelen bağlama ana bilgisayarı. Varsayılan 127.0.0.1; yalnızca bir bearer jetonu ayarlıysa VE burada izin verirseniz 0.0.0.0 olur." },
  A2A_PEER_TOKENS: { label: "A2A eş başına jetonlar (ad:jeton, virgülle ayrılmış; ya da boş)", help: "Eş başına bearer jetonları ('alice:tok1,bob:tok2'). Her uzak ajan kendi kimlik bilgisini alır; eşleşen ad, hız sınırı, güven ve denetim için kullanılan doğrulanmış kimliktir." },
  A2A_PORT: { label: "A2A bağlantı noktası (varsayılan 9900)", help: "Gelen A2A sunucu bağlantı noktası (varsayılan 9900)." },
  A2A_PUSH_SECRET: { label: "A2A anlık bildirim imzalama gizli anahtarı (ya da boş)", help: "Anlık bildirimleri imzalamak için HMAC gizli anahtarı (varsayılan: paylaşılan bearer jetonu)." },
  BLUEBUBBLES_ALLOWED_USERS: { label: "İzin verilen iMessage adresleri (virgülle ayrılmış)", help: "Botla görüşmesine izin verilen, virgülle ayrılmış iMessage adresleri (telefon/eposta)" },
  BLUEBUBBLES_HOME_CHANNEL: { label: "Ana kanal adresi", help: "Zamanlanmış görev ve bildirim teslimi için varsayılan iMessage adresi / sohbet GUID'i" },
  BLUEBUBBLES_HOME_CHANNEL_NAME: { label: "Ana kanal adı", help: "Ana kanalın görünen adı" },
  BLUEBUBBLES_MENTION_PATTERNS: { label: "Bahsetme kalıpları", help: "Grup uyandırma sözcüğü düzenli ifadeleri (JSON listesi ya da virgül/satırla ayrılmış); varsayılan Hermes uyandırma sözcükleri" },
  BLUEBUBBLES_PASSWORD: { label: "BlueBubbles sunucu parolası", help: "BlueBubbles sunucu parolası (BlueBubbles Server → Ayarlar → API)" },
  BLUEBUBBLES_REQUIRE_MENTION: { label: "Gruplarda bahsetme zorunlu olsun mu? (true/false)", help: "Grup sohbetlerinde uyandırma sözcüğü gerekli (varsayılan false)" },
  BLUEBUBBLES_SEND_READ_RECEIPTS: { label: "Okundu bilgisi gönderilsin mi? (true/false)", help: "Gelen mesajları otomatik okundu işaretle (varsayılan true; Private API yardımcısına gerek var)" },
  BLUEBUBBLES_SERVER_URL: { label: "BlueBubbles sunucu adresi", help: "BlueBubbles sunucu adresi (ör. http://192.168.1.10:1234)" },
  BLUEBUBBLES_WEBHOOK_HOST: { label: "Webhook ana bilgisayarı", help: "Webhook dinleyicisi bağlama ana bilgisayarı (varsayılan 127.0.0.1)" },
  BLUEBUBBLES_WEBHOOK_PATH: { label: "Webhook yolu", help: "Webhook dinleyici yolu (varsayılan /bluebubbles-webhook)" },
  BLUEBUBBLES_WEBHOOK_PORT: { label: "Webhook bağlantı noktası", help: "Webhook dinleyici bağlantı noktası (varsayılan 8645)" },
  BUZZ_ALLOWED_USERS: { label: "İzin verilen kullanıcılar (virgülle ayrılmış)", help: "Ajanla görüşmesine izin verilen, virgülle ayrılmış npub'lar ya da onaltılık genel anahtarlar" },
  BUZZ_ALLOW_ALL_USERS: { label: "Tüm kullanıcılara izin verilsin mi? (true/false)", help: "Topluluk üyesinin ajanla görüşmesine izin verin (true/false)" },
  BUZZ_AUTH_TAG: { label: "NIP-OA kimlik doğrulama etiketi JSON (ya da boş)", help: "NIP-42 WebSocket kimlik doğrulaması için isteğe bağlı NIP-OA sahip onayı etiketi JSON" },
  BUZZ_CHANNELS: { label: "Kanal UUID'leri (virgülle ayrılmış)", help: "İzlenecek, virgülle ayrılmış kanal UUID'leri (varsayılan: katılınan tüm kanallar)" },
  BUZZ_CLI_PATH: { label: "buzz CLI yolu (ya da boş)", help: "buzz CLI ikili dosyasının yolu (varsayılan: PATH'teki 'buzz', sonra ~/bin/buzz)" },
  BUZZ_CREDENTIALS_FILE: { label: "Kimlik bilgileri dosyası yolu (ya da boş)", help: "nsec'i tutan JSON kimlik bilgileri dosyası (BUZZ_PRIVATE_KEY ayarlı değilse yedek)" },
  BUZZ_HOME_CHANNEL: { label: "Ana kanal UUID (ya da boş)", help: "Zamanlanmış görev ve bildirim teslimi için kanal UUID'si (varsayılan: izlenen ilk kanal)" },
  BUZZ_POLL_INTERVAL: { label: "Yoklama aralığı (saniye)", help: "Gelen yoklama taramaları arasındaki saniye (varsayılan: 4)" },
  BUZZ_PRIVATE_KEY: { label: "Nostr özel anahtarı (nsec ya da onaltılık)", help: "Ajanın Buzz kimliği için Nostr özel anahtarı (nsec ya da onaltılık) — tek Buzz gizli anahtarı" },
  BUZZ_RELAY_URL: { label: "Buzz aktarıcı adresi", help: "Buzz topluluk aktarıcısının temel adresi (ör. https://mycommunity.communities.buzz.xyz)" },
  BUZZ_REPLY_IN_THREAD: { label: "Dizide yanıt verilsin mi? (true/false)", help: "Yanıtları tetikleyen mesajın altında diziye gönderin (true/false, varsayılan: true); false kanal zaman çizelgesine düz gönderir" },
  BUZZ_TRANSPORT: { label: "Aktarım (auto/websocket/poll)", help: "Gelen aktarımı: auto (WebSocket, yoksa yoklama yedeği; varsayılan), websocket ya da poll" },
  DINGTALK_CLIENT_ID: { label: "İstemci kimliği", help: "DingTalk istemci kimliği (Uygulama anahtarı)" },
  DINGTALK_CLIENT_SECRET: { label: "İstemci gizli anahtarı", help: "DingTalk istemci gizli anahtarı (Uygulama gizli anahtarı)" },
  EMAIL_ADDRESS: { label: "E-posta adresi", help: "E-posta hesabı adresi" },
  EMAIL_ALLOWED_USERS: { label: "İzin verilen kullanıcılar (virgülle ayrılmış)", help: "Botla görüşmesine izin verilen, virgülle ayrılmış e-posta adresleri" },
  EMAIL_AUTHSERV_ID: { label: "Alan MTA kimlik doğrulama hizmeti kimliği", help: "Posta sunucunuzun en üstteki Authentication-Results başlığındaki tam kimlik doğrulama hizmeti kimliği, ör. mx.google.com (EMAIL_TRUST_FROM_HEADER=true değilse gerekli)" },
  EMAIL_HOME_ADDRESS: { label: "Ana adres", help: "Zamanlanmış görev ve bildirim teslimi için varsayılan adres" },
  EMAIL_IMAP_HOST: { label: "IMAP ana bilgisayarı", help: "Gelen yoklama için IMAP ana bilgisayarı (ör. imap.gmail.com)" },
  EMAIL_PASSWORD: { label: "E-posta parolası", help: "E-posta hesabı parolası / uygulama parolası" },
  EMAIL_SMTP_HOST: { label: "SMTP ana bilgisayarı", help: "SMTP ana bilgisayarı (ör. smtp.gmail.com)" },
  EMAIL_SMTP_PORT: { label: "SMTP bağlantı noktası", help: "SMTP bağlantı noktası (varsayılan 587)" },
  GOOGLE_CHAT_ALLOWED_USERS: { label: "İzin verilen kullanıcı e-postaları (virgülle ayrılmış)", help: "Botla etkileşmesine izin verilen, virgülle ayrılmış kullanıcı e-postaları." },
  GOOGLE_CHAT_HOME_CHANNEL: { label: "Ana alan kimliği (ya da boş)", help: "Zamanlanmış görev ve bildirim teslimi için varsayılan alan (ör. spaces/AAAA...)." },
  GOOGLE_CHAT_HTTP_EVENTS_AUDIENCE: { label: "HTTP olay jetonu hedef kitlesi", help: "Google tarafından imzalanmış HTTP olay bearer jetonları için beklenen hedef kitle. Varsayılanı GOOGLE_CHAT_HTTP_EVENTS_URL." },
  GOOGLE_CHAT_HTTP_EVENTS_SERVICE_ACCOUNT_EMAIL: { label: "HTTP olay hizmet hesabı e-postası", help: "HTTP olay bearer jetonları için beklenen Google hizmet hesabı e-postası." },
  GOOGLE_CHAT_HTTP_EVENTS_URL: { label: "HTTP olay geri çağrı adresi", help: "Sohbet mesaj olayları için kimliği doğrulanmış HTTP uç noktası." },
  GOOGLE_CHAT_PROJECT_ID: { label: "GCP proje kimliği", help: "İsteğe bağlı Pub/Sub gelen kipi için GCP proje kimliği. GOOGLE_CLOUD_PROJECT'e döner." },
  GOOGLE_CHAT_SERVICE_ACCOUNT_JSON: { label: "SA JSON yolu (ADC için ya da boş)", help: "Hizmet Hesabı JSON anahtarının yolu (ya da satır içi JSON). Cloud Run / GCE'de Uygulama Varsayılan Kimlik Bilgilerini kullanmak için boş bırakın. GOOGLE_APPLICATION_CREDENTIALS'a döner." },
  GOOGLE_CHAT_SUBSCRIPTION_NAME: { label: "Pub/Sub abonelik adı", help: "Çekme kipli gelen olaylar için isteğe bağlı Pub/Sub abonelik yolu." },
  HERMES_SIMPLEX_TEXT_BATCH_DELAY: { label: "Metin toplu gönderim bekleme süresi (saniye, varsayılan 0.8)", help: "Hızlı gelen metin mesajlarını tek MessageEvent'te birleştirmek için sakin dönem saniyesi (varsayılan: 0.8) — Telegram'ın metin toplamasıyla aynı kalıp." },
  IRC_ALLOWED_USERS: { label: "İzin verilen takma adlar (virgülle ayrılmış)", help: "Botla görüşmesine izin verilen, virgülle ayrılmış IRC takma adları" },
  IRC_ALLOW_ALL_USERS: { label: "Tüm kullanıcılara izin verilsin mi? (true/false)", help: "Kanaldaki herkesin botla görüşmesine izin verin (yalnızca geliştirme)" },
  IRC_CHANNEL: { label: "IRC kanalı", help: "Katılınacak kanal (ör. #hermes — birden çok kanal için virgülle ayırın)" },
  IRC_HOME_CHANNEL: { label: "Ana kanal (ya da boş)", help: "Zamanlanmış görev ve bildirim teslimi için kanal (varsayılan: IRC_CHANNEL)" },
  IRC_NICKNAME: { label: "Bot takma adı", help: "IRC'de bot takma adı (varsayılan: hermes-bot)" },
  IRC_NICKSERV_PASSWORD: { label: "NickServ parolası (isteğe bağlı)", help: "Bağlantıda otomatik IDENTIFY için NickServ parolası (isteğe bağlı)" },
  IRC_PORT: { label: "IRC bağlantı noktası", help: "IRC sunucu bağlantı noktası (varsayılan: TLS ile 6697, olmadan 6667)" },
  IRC_SERVER: { label: "IRC sunucusu", help: "IRC sunucu ana bilgisayar adı (ör. irc.libera.chat)" },
  IRC_SERVER_PASSWORD: { label: "Sunucu parolası (isteğe bağlı)", help: "IRC PASS komutu için sunucu parolası (isteğe bağlı)" },
  IRC_USE_TLS: { label: "TLS kullanılsın mı? (true/false)", help: "IRC bağlantısında TLS kullanın (etkinleştirmek için 1/true/yes, varsayılan: 6697 bağlantı noktasında true)" },
  LINE_ALLOWED_GROUPS: { label: "İzin verilen grup kimlikleri (virgülle ayrılmış)", help: "Botun yanıt vereceği, virgülle ayrılmış LINE grup kimlikleri (C önekli)" },
  LINE_ALLOWED_ROOMS: { label: "İzin verilen oda kimlikleri (virgülle ayrılmış)", help: "Botun yanıt vereceği, virgülle ayrılmış LINE oda kimlikleri (R önekli)" },
  LINE_ALLOWED_USERS: { label: "İzin verilen kullanıcı kimlikleri (virgülle ayrılmış)", help: "Bota özel mesaj göndermesine izin verilen, virgülle ayrılmış LINE kullanıcı kimlikleri (U önekli)" },
  LINE_ALLOW_ALL_USERS: { label: "Tüm kullanıcılara izin verilsin mi? (true/false)", help: "Herhangi bir LINE kullanıcısının botla görüşmesine izin verin (yalnızca geliştirme — izin listesini devre dışı bırakır)" },
  LINE_CHANNEL_ACCESS_TOKEN: { label: "LINE kanal erişim jetonu", help: "LINE kanal uzun ömürlü erişim jetonu (LINE Geliştirici Konsolu > Mesajlaşma API'si > Kanal erişim jetonu)" },
  LINE_CHANNEL_SECRET: { label: "LINE kanal gizli anahtarı", help: "LINE kanal gizli anahtarı (HMAC-SHA256 webhook imza doğrulaması için kullanılır)" },
  LINE_HOME_CHANNEL: { label: "Ana kanal kimliği (ya da boş)", help: "Zamanlanmış görev ve bildirim teslimi için varsayılan kullanıcı/grup/oda kimliği" },
  LINE_HOST: { label: "Webhook ana bilgisayarı", help: "Webhook bağlama ana bilgisayarı (varsayılan: ayarlı değil → çift yığınlı, IPv4+IPv6 tüm arabirimler)" },
  LINE_PORT: { label: "Webhook bağlantı noktası", help: "Webhook dinleme bağlantı noktası (varsayılan: 8646)" },
  LINE_PUBLIC_URL: { label: "Genel HTTPS temel adresi", help: "LINE'a görsel/ses/video sunmak için genel HTTPS temel adresi (ör. https://my-tunnel.example.com). Bağlama adresi doğrudan erişilebilir değilken medya gönderimi için gerekli." },
  LINE_SLOW_RESPONSE_THRESHOLD: { label: "Yavaş yanıt eşiği (saniye)", help: "Yavaş LLM geri gönderi düğmesinin tetiklenmesinden önceki saniye (varsayılan: 45; devre dışı bırakmak ve her zaman Push yedeği kullanmak için 0)" },
  MATRIX_ALLOW_ALL_USERS: { label: "Tüm kullanıcılara izin verilsin mi? (true/false)", help: "Herhangi bir Matrix kullanıcısının botu tetiklemesine izin verin (yalnızca geliştirme)" },
  MATRIX_HOME_CHANNEL: { label: "Ana oda kimliği", help: "Zamanlanmış görev ve bildirim teslimi için varsayılan oda kimliği" },
  MATRIX_HOME_CHANNEL_NAME: { label: "Ana oda görünen adı", help: "Matrix ana odasının görünen adı" },
  MATRIX_PASSWORD: { label: "Matrix parolası", help: "Matrix hesabı parolası (MATRIX_ACCESS_TOKEN'a alternatif)" },
  MATTERMOST_ALLOWED_CHANNELS: { label: "İzin verilen kanal kimlikleri (virgülle ayrılmış)", help: "Ayarlıysa bot yalnızca bu kanallarda yanıt verir (izin listesi)." },
  MATTERMOST_FREE_RESPONSE_CHANNELS: { label: "Serbest yanıt kanal kimlikleri (virgülle ayrılmış)", help: "@bahsetmenin gerekli olmadığı, virgülle ayrılmış kanal kimlikleri." },
  MATTERMOST_REPLY_MODE: { label: "Yanıt kipi (thread|off)", help: "Yanıtların gönderilme biçimi: 'thread' (iç içe) ya da 'off' (düz). Varsayılan: off." },
  MATTERMOST_REQUIRE_MENTION: { label: "@bahsetme gerekli olsun mu? (true/false)", help: "Kanallarda @bot bahsetmesi gerekli (varsayılan true). Her yerde serbest yanıt için false yapın." },
  NTFY_ALLOWED_USERS: { label: "İzin verilen konu adları (virgülle ayrılmış)", help: "İzin verilen, virgülle ayrılmış konu adları (izin listesi)" },
  NTFY_ALLOW_ALL_USERS: { label: "Tüm konulara izin verilsin mi? (true/false)", help: "Herhangi bir konunun botla görüşmesine izin verin (yalnızca geliştirme — izin listesini devre dışı bırakır)" },
  NTFY_HOME_CHANNEL: { label: "Ana kanal konusu (ya da boş)", help: "Zamanlanmış görev ve bildirim teslimi için varsayılan konu" },
  NTFY_HOME_CHANNEL_NAME: { label: "Ana kanal görünen adı (ya da boş)", help: "Ana kanalın insan tarafından okunabilir etiketi (varsayılan: konu adı)" },
  NTFY_MARKDOWN: { label: "Markdown biçimlendirmesi etkin olsun mu? (true/false)", help: "Yanıtları X-Markdown: true başlığıyla gönderin (true/false, varsayılan: false)" },
  NTFY_PUBLISH_TOPIC: { label: "ntfy yayınlama konusu (ya da boş)", help: "Yanıtların yayınlanacağı konu (varsayılanı NTFY_TOPIC)" },
  NTFY_SERVER_URL: { label: "ntfy sunucu adresi", help: "ntfy sunucu adresi (varsayılan: https://ntfy.sh)" },
  NTFY_TOKEN: { label: "ntfy kimlik doğrulama jetonu (ya da boş)", help: "Bearer jetonu ya da Temel kimlik doğrulama için 'kullanıcı:parola' (isteğe bağlı)" },
  NTFY_TOPIC: { label: "ntfy abonelik konusu", help: "Abone olunacak konu adı (ör. hermes-in)" },
  PHOTON_ALLOWED_USERS: { label: "İzin verilen kullanıcılar (virgülle ayrılmış)", help: "Botla görüşmesine izin verilen, virgülle ayrılmış E.164 telefon numaraları" },
  PHOTON_ALLOW_ALL_USERS: { label: "Tüm kullanıcılara izin verilsin mi? (true/false)", help: "Herhangi bir göndericinin botu tetiklemesine izin verin (yalnızca geliştirme — izin listesini devre dışı bırakır)" },
  PHOTON_DASHBOARD_HOST: { label: "Pano ana bilgisayarı", help: "Photon Dashboard API ana bilgisayarı (varsayılan https://app.photon.codes)" },
  PHOTON_HOME_CHANNEL: { label: "Ana Photon hedefi", help: "Zamanlanmış görev ve bildirim teslimi için varsayılan Photon hedefi: Spectrum alan kimliği, DM GUID'i ya da çıplak E.164 telefon numarası" },
  PHOTON_HOME_CHANNEL_NAME: { label: "Ana kanal görünen adı", help: "Ana kanalın insan tarafından okunabilir etiketi" },
  PHOTON_MARKDOWN: { label: "Yanıtlar markdown olarak işlensin mi? (true/false)", help: "Ajan yanıtlarını markdown olarak gönderin — iMessage bunu yerel işler, diğer Spectrum platformları düz metne düşürür (true/false, varsayılan true)" },
  PHOTON_MENTION_PATTERNS: { label: "Grup bahsetme kalıpları", help: "Grup sohbetleri için bahsetme uyandırma sözcüğü düzenli ifadeleri (JSON listesi ya da virgül/satırla ayrılmış; varsayılan Hermes uyandırma sözcükleri)" },
  PHOTON_NODE_BIN: { label: "Node çalıştırılabilir yolu", help: "Node ikili dosyasının yolu (varsayılan: PM'nin sabitlenmiş Node'u, sonra PATH)" },
  PHOTON_PROJECT_ID: { label: "Photon Spectrum proje kimliği", help: "Spectrum proje kimliği (projenin spectrumProjectId değeri; `hermes photon setup` ile ayarlanır)" },
  PHOTON_PROJECT_SECRET: { label: "Photon proje gizli anahtarı", help: "Spectrum proje kimliğiyle eşleşen proje gizli anahtarı (`hermes photon setup` ile ayarlanır)" },
  PHOTON_REACTIONS: { label: "Tepki dokunmaları etkin olsun mu? (true/false)", help: "Mesajlara işlem durumu olarak 👀/👍/👎 dokunması gönderin ve bot mesajlarındaki dokunmaları ajana yönlendirin (true/false, varsayılan false)" },
  PHOTON_READ_RECEIPTS: { label: "Okundu bilgisi gönderilsin mi? (true/false)", help: "Hermes'e iletildikten sonra gelen iMessage'ları okundu işaretleyin (true/false, varsayılan true)" },
  PHOTON_REQUIRE_MENTION: { label: "Grup sohbetlerinde bahsetme gerekli olsun mu?", help: "Grup sohbeti mesajlarını, bir bahsetme uyandırma sözcüğüyle eşleşmedikçe yok sayın (true/false, varsayılan false)" },
  PHOTON_SIDECAR_AUTOSTART: { label: "Yan araba otomatik başlasın mı?", help: "Bağlantıda Node yan arabasını başlatın (true/false, varsayılan true)" },
  PHOTON_SIDECAR_PORT: { label: "Yan araba denetim bağlantı noktası", help: "Node yan araba denetimi ve gelen kanal için geri döngü bağlantı noktası (varsayılan 8789)" },
  PHOTON_SIDECAR_TOKEN: { label: "Yan araba jetonu", help: "Geri döngü yan araba kanalı için paylaşılan gizli anahtar (varsayılan: başlatma başına rastgele)" },
  PHOTON_SPECTRUM_HOST: { label: "Spectrum API ana bilgisayarı", help: "Photon Spectrum API ana bilgisayarı (varsayılan https://spectrum.photon.codes)" },
  PHOTON_TELEMETRY: { label: "Spectrum telemetrisi etkin olsun mu? (true/false)", help: "Yan arabada Spectrum SDK telemetrisini etkinleştirin (true/false, varsayılan false; `hermes photon telemetry on|off` ile değiştirin)" },
  QQ_APP_ID: { label: "QQ Uygulama kimliği", help: "QQ Open Platform'dan QQ Bot Uygulama kimliği (q.qq.com)" },
  QQ_CLIENT_SECRET: { label: "QQ İstemci gizli anahtarı", help: "QQ Open Platform'dan QQ Bot İstemci gizli anahtarı" },
  RAFT_PROFILE: { label: "Raft ajan profili", help: "Raft ajan profil takma adı — ayarlandığında bağdaştırıcıyı otomatik etkinleştirir" },
  SIGNAL_ALLOW_ALL_USERS: { label: "Tüm kullanıcılara izin verilsin mi? (true/false)", help: "Herhangi bir Signal kullanıcısının botla görüşmesine izin verin (yalnızca geliştirme)" },
  SIGNAL_GROUP_ALLOWED_USERS: { label: "İzin verilen grup kimlikleri", help: "Botla görüşmesine izin verilen, virgülle ayrılmış grup kimlikleri (tüm gruplar için *)" },
  SIGNAL_HOME_CHANNEL: { label: "Ana kanal", help: "Zamanlanmış görev ve bildirim teslimi için varsayılan sohbet (telefon numarası ya da group:<id>)" },
  SIGNAL_HOME_CHANNEL_NAME: { label: "Ana kanal adı", help: "Signal ana kanalının görünen adı" },
  SIGNAL_IGNORE_STORIES: { label: "Hikâyeler yok sayılsın mı? (true/false)", help: "Signal hikâyelerini yok sayın (true/false, varsayılan: true)" },
  SIGNAL_REQUIRE_MENTION: { label: "Gruplarda bahsetme gerekli olsun mu? (true/false)", help: "Yalnızca botdan bahseden grup mesajlarını yanıtlayın (true/false, varsayılan: false)" },
  SIMPLEX_ALLOWED_USERS: { label: "İzin verilen kişi kimlikleri (virgülle ayrılmış)", help: "Botla görüşmesine izin verilen, virgülle ayrılmış SimpleX kişi kimlikleri" },
  SIMPLEX_ALLOW_ALL_USERS: { label: "Tüm kişilere izin verilsin mi? (true/false)", help: "Herhangi bir kişinin botla görüşmesine izin verin (yalnızca geliştirme — izin listesini devre dışı bırakır)" },
  SIMPLEX_AUTO_ACCEPT: { label: "Kişi istekleri otomatik kabul edilsin mi? (true/false)", help: "Gelen kişi isteklerini otomatik kabul edin (varsayılan: true)" },
  SIMPLEX_GROUP_ALLOWED: { label: "İzin verilen grup kimlikleri (virgülle ayrılmış ya da herhangi biri için '*')", help: "Botun katılacağı, virgülle ayrılmış SimpleX grup kimlikleri ya da herhangi bir gruba izin için '*'. Boş bırakırsanız grup mesajları tümüyle yok sayılır (daha güvenli varsayılan — bir gruptaki bot her üyenin trafiğini işler)." },
  SIMPLEX_HOME_CHANNEL: { label: "Ana kanal kişi/grup kimliği (ya da boş)", help: "Zamanlanmış görev ve bildirim teslimi için varsayılan kişi/grup kimliği" },
  SIMPLEX_HOME_CHANNEL_NAME: { label: "Ana kanal görünen adı (ya da boş)", help: "Ana kanalın insan tarafından okunabilir etiketi (varsayılan: kimlik)" },
  SIMPLEX_WS_URL: { label: "SimpleX deamon WebSocket adresi", help: "simplex-chat deamonunun WebSocket adresi (ör. ws://127.0.0.1:5225)" },
  SLACK_ALLOW_ALL_USERS: { label: "Tüm kullanıcılara izin verilsin mi? (true/false)", help: "Herhangi bir Slack kullanıcısının botu tetiklemesine izin verin (yalnızca geliştirme)" },
  SLACK_HOME_CHANNEL: { label: "Ana kanal kimliği", help: "Zamanlanmış görev ve bildirim teslimi için varsayılan kanal kimliği (C ile başlar)" },
  SLACK_HOME_CHANNEL_NAME: { label: "Ana kanal görünen adı", help: "Slack ana kanalının görünen adı" },
  SLACK_THREAD_REQUIRE_MENTION: { label: "Slack dizilerinde bahsetme gerekli olsun mu? (true/false)", help: "Üst düzey serbest yanıt kanallarını korurken Slack dizi yanıtları için açık @bahsetme gerekli" },
  SMS_ALLOWED_USERS: { label: "İzin verilen kullanıcılar (virgülle ayrılmış)", help: "Botla görüşmesine izin verilen, virgülle ayrılmış telefon numaraları" },
  SMS_HOME_CHANNEL: { label: "Ana numara", help: "Zamanlanmış görev ve bildirim teslimi için varsayılan telefon numarası" },
  TEAMS_ALLOWED_USERS: { label: "İzin verilen kullanıcılar (virgülle ayrılmış)", help: "Botla görüşmesine izin verilen, virgülle ayrılmış Teams kullanıcı kimlikleri / UPN'ler" },
  TEAMS_ALLOW_ALL_USERS: { label: "Tüm kullanıcılara izin verilsin mi? (true/false)", help: "Herhangi bir Teams kullanıcısının botu tetiklemesine izin verin (yalnızca geliştirme)" },
  TEAMS_CLIENT_ID: { label: "Teams / Azure AD istemci kimliği", help: "Azure AD uygulama (Bot Framework) istemci kimliği" },
  TEAMS_CLIENT_SECRET: { label: "Teams / Azure AD istemci gizli anahtarı", help: "Azure AD uygulama istemci gizli anahtarı" },
  TEAMS_GRAPH_ACCESS_TOKEN: { label: "Graph erişim jetonu (ya da boş)", help: "graph kipinde toplantı özeti teslimi için Microsoft Graph erişim jetonu" },
  TEAMS_HOME_CHANNEL: { label: "Ana kanal (ya da boş)", help: "Zamanlanmış görev ve bildirim teslimi için varsayılan sohbet/kanal kimliği" },
  TEAMS_HOME_CHANNEL_NAME: { label: "Ana kanal görünen adı", help: "Teams ana kanalının görünen adı" },
  TEAMS_HOST: { label: "Webhook ana bilgisayarı", help: "Webhook bağlama ana bilgisayarı (varsayılan: ayarlı değil → çift yığınlı, IPv4+IPv6 tüm arabirimler)" },
  TEAMS_INCOMING_WEBHOOK_URL: { label: "Gelen webhook adresi (ya da boş)", help: "webhook kipinde toplantı özeti teslimi için gelen webhook adresi (adresin kendisi kimlik bilgisidir)" },
  TEAMS_PORT: { label: "Webhook bağlantı noktası", help: "Webhook dinleme bağlantı noktası (Bot Framework varsayılanı: 3978)" },
  TEAMS_REQUIRE_MENTION: { label: "Kanallarda ve grup sohbetlerinde @bahsetme gerekli olsun mu? (true/false)", help: "Yalnızca botdan @bahseden ya da bota yanıt veren kanal/grup sohbeti mesajlarını yanıtlayın (varsayılan false; uygulama RSC mesaj okuma onayı aldıktan sonra gerekli)" },
  TEAMS_TENANT_ID: { label: "Teams / Azure AD kiracı kimliği", help: "Bot uygulamasını barındıran Azure AD kiracı kimliği" },
  TELEGRAM_ALLOW_ALL_USERS: { label: "Tüm kullanıcılara izin verilsin mi? (true/false)", help: "Herhangi bir Telegram kullanıcısının botu tetiklemesine izin verin (yalnızca geliştirme)" },
  TELEGRAM_HOME_CHANNEL: { label: "Ana kanal kimliği", help: "Zamanlanmış görev ve bildirim teslimi için varsayılan sohbet kimliği" },
  TELEGRAM_HOME_CHANNEL_NAME: { label: "Ana kanal görünen adı", help: "Telegram ana kanalının görünen adı" },
  TELEGRAM_WEBHOOK_SECRET: { label: "Webhook gizli anahtarı", help: "Telegram'ın her webhook güncellemesiyle gönderdiği gizli jeton (TELEGRAM_WEBHOOK_URL ile gerekli)" },
  TWILIO_ACCOUNT_SID: { label: "Twilio Hesap SID'si", help: "Twilio Hesap SID'si" },
  TWILIO_AUTH_TOKEN: { label: "Twilio Kimlik Doğrulama Jetonu", help: "Twilio Kimlik Doğrulama Jetonu" },
  TWILIO_PHONE_NUMBER: { label: "Twilio telefon numarası", help: "Twilio telefon numarası (SMS gönderebilen, E.164 biçiminde)" },
  WHATSAPP_ALLOW_ALL_USERS: { label: "Tüm kullanıcılara izin verilsin mi? (true/false)", help: "Herhangi bir WhatsApp kullanıcısının botu tetiklemesine izin verin (yalnızca geliştirme)" },
  WHATSAPP_DM_POLICY: { label: "WhatsApp DM politikası", help: "WhatsApp özel mesajlarının nasıl yetkilendirildiği" },
  WHATSAPP_HOME_CHANNEL: { label: "Ana kanal kimliği", help: "Zamanlanmış görev ve bildirim teslimi için varsayılan sohbet kimliği" },
  WHATSAPP_HOME_CHANNEL_NAME: { label: "Ana kanal görünen adı", help: "WhatsApp ana kanalının görünen adı" },
  DISCORD_BOT_TOKEN: { label: "Discord bot jetonu", help: "Geliştirici Portalı'ndaki Discord bot jetonu" },
  DISCORD_ALLOWED_USERS: { label: "İzin verilen Discord kullanıcı kimlikleri (virgülle ayrılmış)", help: "Botu kullanmasına izin verilen, virgülle ayrılmış Discord kullanıcı kimlikleri" },
  TELEGRAM_BOT_TOKEN: { label: "Telegram bot jetonu", help: "@BotFather ile oluşturulan tam Telegram bot jetonu (sayısal bot kimliği, iki nokta ve gizli anahtar)" },
  TELEGRAM_ALLOWED_USERS: { label: "İzin verilen kullanıcılar (virgülle ayrılmış)", help: "Hemen izin verilen, virgülle ayrılmış sayısal Telegram kullanıcı kimlikleri (isteğe bağlı; boş bırakırsanız yeni kullanıcılar DM eşleştirmesiyle onaylanır)" },
  SLACK_BOT_TOKEN: { label: "Slack bot jetonu", help: "Slack bot jetonu (xoxb-). Uygulamanızı kurduktan sonra OAuth ve İzinler'den alın. Gerekli kapsamlar: chat:write, app_mentions:read, channels:history, groups:history" },
  SLACK_APP_TOKEN: { label: "Slack uygulama düzeyi jetonu", help: "Socket Mode için Slack uygulama düzeyi jetonu (xapp-). Temel Bilgiler → Uygulama Düzeyi Jetonları'ndan alın. Ayrıca Olay Abonelikleri'nin message.im ve message.channels içerdiğinden emin olun." },
  SLACK_ALLOWED_USERS: { label: "İzin verilen kullanıcılar (virgülle ayrılmış)", help: "Hermes'i kullanmasına izin verilen, virgülle ayrılmış Slack üye kimlikleri, ör. U01ABCDEF. Bu olmadan Slack bağlanabilir ama mesajları varsayılan olarak reddeder." },
  MATTERMOST_TOKEN: { label: "Mattermost bot jetonu", help: "Mattermost bot jetonu ya da kişisel erişim jetonu" },
  MATTERMOST_URL: { label: "Mattermost sunucu adresi", help: "Mattermost sunucu adresi (ör. https://mm.example.com)" },
  MATTERMOST_ALLOWED_USERS: { label: "İzin verilen Mattermost kullanıcı kimlikleri (virgülle ayrılmış)", help: "Botu kullanmasına izin verilen, virgülle ayrılmış Mattermost kullanıcı kimlikleri" },
  MATRIX_ACCESS_TOKEN: { label: "Matrix erişim jetonu", help: "Matrix erişim jetonu (parola oturum açmasına yeğlenir)" },
  MATRIX_ALLOWED_USERS: { label: "İzin verilen Matrix kullanıcı kimlikleri (virgülle ayrılmış)", help: "Botu kullanmasına izin verilen, virgülle ayrılmış Matrix kullanıcı kimlikleri (@kullanıcı:sunucu biçiminde)" },
  MATRIX_HOMESERVER: { label: "Matrix ana sunucu adresi", help: "Matrix ana sunucu adresi (ör. https://matrix.example.org)" },
  MATRIX_USER_ID: { label: "Matrix kullanıcı kimliği (@kullanıcı:sunucu)", help: "Matrix kullanıcı kimliği (ör. @hermes:example.org)" },
  MATRIX_REQUIRE_MENTION: { label: "@bahsetme gerekli olsun mu? (true/false)", help: "Matrix odalarında @bahsetme gerekli (varsayılan: true). Tüm mesajlara yanıt vermek için false yapın." },
  MATRIX_FREE_RESPONSE_ROOMS: { label: "Serbest yanıt oda kimlikleri (virgülle ayrılmış)", help: "Botun @bahsetmesiz yanıt verdiği, virgülle ayrılmış Matrix oda kimlikleri" },
  MATRIX_AUTO_THREAD: { label: "Odalarda otomatik dizi oluşturulsun mu? (true/false)", help: "Matrix odalarındaki mesajlar için otomatik dizi oluşturun (varsayılan: true)" },
  MATRIX_DM_AUTO_THREAD: { label: "Özel mesajlarda otomatik dizi oluşturulsun mu? (true/false)", help: "Matrix özel mesajları için otomatik dizi oluşturun (varsayılan: false)" },
  MATRIX_DEVICE_ID: { label: "Matrix cihaz kimliği (yeniden başlatmalarda aynı kalır)", help: "E2EE kalıcılığı için yeniden başlatmalarda aynı kalan Matrix cihaz kimliği (ör. HERMES_BOT)" },
  MATRIX_RECOVERY_KEY: { label: "Matrix kurtarma anahtarı", help: "Cihaz anahtarı döndürmesinden sonra çapraz imzalama doğrulaması için Matrix kurtarma anahtarı (Element: Ayarlar → Güvenlik → Kurtarma Anahtarı)" },
  SIGNAL_HTTP_URL: { label: "signal-cli HTTP adresi", help: "signal-cli HTTP deamon adresi (ör. http://127.0.0.1:8080)" },
  SIGNAL_ACCOUNT: { label: "Signal hesap numarası", help: "E.164 biçiminde Signal hesap telefon numarası (ör. +15551234567)" },
  SIGNAL_ALLOWED_USERS: { label: "İzin verilen kullanıcılar (virgülle ayrılmış)", help: "Bota özel mesaj göndermesine izin verilen, virgülle ayrılmış telefon numaraları ya da UUID'ler" },
  WHATSAPP_ALLOWED_USERS: { label: "İzin verilen kullanıcılar (virgülle ayrılmış)", help: "Botla görüşmesine izin verilen, virgülle ayrılmış WhatsApp kullanıcı kimlikleri" },
  API_SERVER_ENABLED: { label: "API sunucusu etkin olsun mu? (true/false)", help: "OpenAI uyumlu API sunucusunu etkinleştirin (true/false). Open WebUI, LobeChat vb. ön uçların bağlanmasına izin verir." },
  API_SERVER_KEY: { label: "API sunucusu anahtarı", help: "API sunucusu kimlik doğrulaması için bearer jetonu. API sunucusu etkinken gerekli; anahtar yoksa sunucu başlamaz." },
  API_SERVER_PORT: { label: "API sunucusu bağlantı noktası", help: "API sunucusu bağlantı noktası (varsayılan: 8642)." },
  API_SERVER_HOST: { label: "API sunucusu ana bilgisayarı", help: "API sunucusu ana bilgisayarı/bağlama adresi (varsayılan: 127.0.0.1). API_SERVER_KEY geri döngü bağlamalarında bile gereklidir." },
  API_SERVER_MODEL_NAME: { label: "API sunucusu model adı", help: "/v1/models'de duyurulan model adı. Varsayılan: profil adı (ya da 'hermes-agent'). Çok kullanıcılı OpenWebUI kurulumlarında yararlıdır." },
  GATEWAY_ALLOW_ALL_USERS: { label: "Tüm kullanıcılara izin verilsin mi? (true/false)", help: "Tüm kullanıcıların mesajlaşma botlarıyla etkileşmesine izin verin (true/false). Varsayılan: false." },
  GATEWAY_PROXY_URL: { label: "Uzak Hermes API sunucusu adresi", help: "Mesajları iletmek için uzak bir Hermes API sunucusunun adresi (vekil kip). Ayarlıysa ağ geçidi yalnızca platform G/Ç'sini işler; tüm ajan işi uzak sunucuya devredilir." },
  GATEWAY_PROXY_KEY: { label: "Uzak API sunucusu kimlik doğrulama anahtarı", help: "Uzak Hermes API sunucusuyla kimlik doğrulamak için bearer jetonu (vekil kip). Uzak ana bilgisayardaki API_SERVER_KEY ile eşleşmelidir." },
  WEBHOOK_ENABLED: { label: "Webhook'lar etkin olsun mu? (true/false)", help: "GitHub, GitLab vb. kaynaklardan olay almak için webhook platformu bağdaştırıcısını etkinleştirin." },
  WEBHOOK_PORT: { label: "Webhook bağlantı noktası", help: "Webhook HTTP sunucusu bağlantı noktası (varsayılan: 8644)." },
  WEBHOOK_SECRET: { label: "Webhook gizli anahtarı", help: "Webhook imza doğrulaması için genel HMAC gizli anahtarı (config.yaml'da rota başına değiştirilebilir)." },
  HERMES_MOBILE_PUSH_RELAY_URL: { label: "Aktarıcı adresi", help: "Anlık bildirim aktarıcısı bildirimlerinin ve cihaz uyandırma isteklerinin gönderildiği temel adres" },
  HERMES_MOBILE_PUSH_INSTALL_KEY: { label: "Kurulum anahtarı", help: "Bu Hermes kurulumunu cihazlarınızla eşleştiren kurulum anahtarı (mobil uygulamadan oluşturulur)" },
  QQ_ALLOWED_USERS: { label: "İzin verilen QQ kullanıcıları", help: "Botu kullanmasına izin verilen, virgülle ayrılmış QQ kullanıcı OpenID'leri" },
  QQ_GROUP_ALLOWED_USERS: { label: "İzin verilen QQ grupları", help: "Botla etkileşmesine izin verilen, virgülle ayrılmış QQ grup OpenID'leri" },
  QQBOT_HOME_CHANNEL_THREAD_ID: { label: "QQ ana kanal dizi kimliği", help: "Hedef bir dizi olduğunda QQ ana kanalı için dizi kimliği" },
  QQ_MARKDOWN_SUPPORT: { label: "QQ markdown desteği", help: "Bot izinliyken QQ mesajlarını markdown olarak gönderin (true/false)" },
  QQ_SANDBOX: { label: "QQ korumalı alan kipi", help: "Geliştirme testi için QQ korumalı alan kipini etkinleştirin (true/false)" },
  QQ_PORTAL_HOST: { label: "QQ Open Platform portal ana bilgisayarı", help: "QQ Open Platform portal ana bilgisayarı (varsayılan q.qq.com)" },
  QQ_STT_API_KEY: { label: "QQ ses yazısı API anahtarı", help: "QQ ses yazısı yedeği için API anahtarı" },
  QQ_STT_BASE_URL: { label: "QQ ses yazısı temel adresi", help: "QQ ses yazısı sağlayıcısının temel adresi" },
  QQ_STT_MODEL: { label: "QQ ses yazısı modeli", help: "QQ ses yazısı sağlayıcısının model adı" },
  WEIXIN_ACCOUNT_ID: { label: "iLink Bot hesap kimliği", help: "hermes gateway setup ile QR oturum açmasıyla alınan iLink Bot hesap kimliği" },
  WEIXIN_TOKEN: { label: "iLink Bot jetonu", help: "hermes gateway setup ile QR oturum açmasıyla alınan iLink Bot jetonu" },
  WEIXIN_BASE_URL: { label: "iLink API temel adresi", help: "QR oturum açmasıyla kaydedilen iLink API temel adresi (varsayılan: https://ilinkai.weixin.qq.com)" },
  WEIXIN_CDN_BASE_URL: { label: "iLink CDN temel adresi", help: "iLink medya CDN temel adresi (varsayılan: https://novac2c.cdn.weixin.qq.com/c2c)" },
  WEIXIN_DM_POLICY: { label: "DM politikası (pairing|open|allowlist|disabled)", help: "Özel mesaj politikası: pairing, open, allowlist ya da disabled (varsayılan: pairing)" },
  WEIXIN_GROUP_POLICY: { label: "Grup politikası (disabled|open|allowlist)", help: "Grup sohbeti politikası: disabled, open ya da allowlist (varsayılan: disabled)" },
  WEIXIN_ALLOWED_USERS: { label: "İzin verilen kullanıcılar (virgülle ayrılmış)", help: "Bota özel mesaj göndermesine izin verilen, virgülle ayrılmış Weixin kullanıcı kimlikleri" },
  WEIXIN_GROUP_ALLOWED_USERS: { label: "İzin verilen grup sohbeti kimlikleri (virgülle ayrılmış)", help: "WEIXIN_GROUP_POLICY=allowlist iken izin verilen, virgülle ayrılmış grup sohbeti kimlikleri" },
  WEIXIN_ALLOW_ALL_USERS: { label: "Tüm kullanıcılara izin verilsin mi? (true/false)", help: "Herhangi bir Weixin kullanıcısının botu tetiklemesine izin verin" },
  WEIXIN_HOME_CHANNEL: { label: "Ana kanal kimliği", help: "Zamanlanmış görev ve bildirim teslimi için varsayılan sohbet kimliği" },
  WEIXIN_HOME_CHANNEL_NAME: { label: "Ana kanal görünen adı", help: "Weixin ana kanalının görünen adı" },
  WEIXIN_SPLIT_MULTILINE_MESSAGES: { label: "Çok satırlı mesajlar bölünsün mü? (true/false)", help: "Çok satırlı yanıtın her satırını ayrı mesaj olarak gönderin (varsayılan: false)" },
}

export function fieldCopy(field: MessagingEnvVarInfo, m: Translations['messaging']) {
  const copy = FIELD_COPY[field.key] || {}
  const localized = m.fieldCopy[field.key] || {}
  const turkish = isTurkishUiLocale() ? FIELD_COPY_TR[field.key] : undefined

  return {
    label: turkish?.label || localized.label || field.prompt || field.key,
    help: turkish?.help || localized.help || field.description,
    placeholder: turkish?.label || localized.placeholder || field.prompt,
    advanced: Boolean(copy.advanced || field.advanced)
  }
}


/** Stable row identity: a user id is only unique within its platform. */
export const pairingKey = (user: PairingUser) => `${user.platform}:${user.user_id}`

export const pairingLabel = (user: PairingUser) => user.user_name || user.user_id


const PLATFORM_INTRO: Record<string, string> = {
  telegram:
    'In Telegram, talk to @BotFather, run /newbot, and copy the token it gives you. Then grab your numeric user ID from @userinfobot.',
  discord:
    'Open the Discord Developer Portal, create an application, add a Bot, then copy its token. Invite the bot to your server with the right scopes.',
  slack:
    'Create a Slack app, enable Socket Mode, install it to your workspace, then copy the bot token and app-level token.',
  mattermost:
    'On your Mattermost server, create a bot account or personal access token, then paste the server URL and token here.',
  matrix: 'Sign in to your homeserver with the bot account, then copy the access token, user ID, and homeserver URL.',
  signal:
    'Run a signal-cli REST bridge somewhere reachable, then point Hermes at the URL and the registered phone number.',
  whatsapp:
    'Start the WhatsApp bridge that ships with Hermes, scan the QR code on first run, then enable the platform.',
  bluebubbles:
    'Run BlueBubbles Server on a Mac with iMessage, expose its API, then point Hermes at the URL with the server password.',
  homeassistant:
    'In Home Assistant, open your profile and create a long-lived access token. Paste it here along with your HA URL.',
  email:
    'Use a dedicated mailbox. For Gmail/Workspace, create an app password and use imap.gmail.com / smtp.gmail.com.',
  sms: 'Get your Twilio Account SID and Auth Token from the Twilio console, plus a phone number that can send SMS.',
  dingtalk: 'Create a DingTalk app in the developer console, then copy the Client ID (App key) and Client Secret here.',
  feishu:
    'Create a Feishu / Lark app, configure the bot capability, and copy the App ID, App secret, and event encryption keys.',
  wecom:
    'Add a group robot in WeCom and copy its webhook key as WECOM_BOT_ID. Send-only — use the WeCom (app) option for two-way.',
  wecom_callback:
    'Set up a WeCom self-built app, expose its callback URL, and provide the corp ID, secret, agent ID, and AES key.',
  weixin:
    "Run `hermes gateway setup`, select Weixin, then scan and confirm the QR code with a personal WeChat account. Hermes connects through Tencent's iLink Bot API and saves the credentials.",
  qqbot: 'Register an app on the QQ Open Platform (q.qq.com) and copy the App ID and Client Secret.',
  api_server:
    'Expose Hermes as an OpenAI-compatible API. Set an auth key, then point Open WebUI / LobeChat / etc. at the host:port.',
  webhook:
    'Run an HTTP server that other tools (GitHub, GitLab, custom apps) can POST to. Use the secret to verify signatures.'
}

const PLATFORM_INTRO_TR: Record<string, string> = {
  telegram:
    'Telegram’da @BotFather ile görüşün, /newbot deyin ve verdiği jetonu kopyalayın. Sayısal kullanıcı kimliğinizi @userinfobot’tan alın.',
  discord:
    'Discord Geliştirici Portalı’nı açın, bir uygulama oluşturun, bir Bot ekleyin ve jetonunu kopyalayın. Botu doğru izinlerle sunucunuza davet edin.',
  slack:
    'Bir Slack uygulaması oluşturun, Socket Mode’u etkinleştirin, çalışma alanınıza kurun, sonra bot jetonunu ve uygulama düzeyi jetonu kopyalayın.',
  mattermost:
    'Mattermost sunucunuzda bir bot hesabı veya kişisel erişim jetonu oluşturun, sonra sunucu adresini ve jetonu buraya yapıştırın.',
  matrix:
    'Ana sunucunuzda bot hesabıyla oturum açın, sonra erişim jetonunu, kullanıcı kimliğini ve ana sunucu adresini kopyalayın.',
  signal:
    'Erişilebilir bir yerde signal-cli REST köprüsü çalıştırın, sonra Hermes’i adrese ve kayıtlı telefon numarasına yönlendirin.',
  whatsapp:
    'Hermes ile gelen WhatsApp köprüsünü başlatın, ilk çalıştırmada QR kodunu okutun, sonra platformu etkinleştirin.',
  bluebubbles:
    'iMessage’lı bir Mac’te BlueBubbles Server çalıştırın, API’sini dışa açın, sonra Hermes’i adrese ve sunucu parolasına yönlendirin.',
  homeassistant:
    'Home Assistant’ta profilinizi açın ve uzun ömürlü bir erişim jetonu oluşturun. Onu HA adresinizle birlikte buraya yapıştırın.',
  email:
    'Özel bir posta kutusu kullanın. Gmail/Workspace için uygulama parolası oluşturun ve imap.gmail.com / smtp.gmail.com kullanın.',
  sms: 'Twilio Hesap SID’nizi ve Kimlik Doğrulama Jetonunuzu Twilio konsolundan alın; ayrıca SMS gönderebilen bir telefon numarası gerekir.',
  dingtalk:
    'Geliştirici konsolunda bir DingTalk uygulaması oluşturun, sonra İstemci Kimliğini (Uygulama anahtarı) ve İstemci Gizli Anahtarını buraya kopyalayın.',
  feishu:
    'Bir Feishu / Lark uygulaması oluşturun, bot özelliğini yapılandırın ve Uygulama Kimliğini, Uygulama gizli anahtarını ve olay şifreleme anahtarlarını kopyalayın.',
  wecom:
    'WeCom’da bir grup robotu ekleyin ve web kanca anahtarını WECOM_BOT_ID olarak kopyalayın. Yalnızca gönderim için — iki yönlü iletişim için WeCom (uygulama) seçeneğini kullanın.',
  wecom_callback:
    'WeCom’da kendi oluşturduğunuz bir uygulamayı kurun, geri çağrı adresini dışa açın ve şirket kimliği, gizli anahtar, ajan kimliği ve AES anahtarını verin.',
  weixin:
    '`hermes gateway setup` deyin, Weixin’i seçin, sonra kişisel bir WeChat hesabıyla QR kodunu okutup onaylayın. Hermes, Tencent’in iLink Bot API’si üzerinden bağlanır ve kimlik bilgilerini kaydeder.',
  qqbot:
    'QQ Açık Platformu’nda (q.qq.com) bir uygulama kaydedin ve Uygulama Kimliğini ve İstemci Gizli Anahtarını kopyalayın.',
  api_server:
    'Hermes’i OpenAI uyumlu bir API olarak dışa açın. Bir kimlik doğrulama anahtarı belirleyin, sonra Open WebUI / LobeChat vb. sunucu:bağlantı noktasına yönlendirin.',
  webhook:
    'Başka araçların (GitHub, GitLab, özel uygulamalar) POST isteği gönderebileceği bir HTTP sunucusu çalıştırın. İmzaları doğrulamak için gizli anahtarı kullanın.',
  photon: "iMessage üzerinden Hermes ile konuşun; bağlantı Photon’un yönettiği Spectrum platformuyla sağlanır.",
  irc: "IRC kanalı (ya da özel mesajlar) ile Hermes arasında mesajları iletin.",
  line: "LINE üzerinden Hermes ile konuşun; bağlantı LINE Messaging API webhook’uyla sağlanır.",
  teams: "Hermes’i Bot Framework üzerinden Microsoft Teams sohbetlerine bağlayın.",
  simplex: "Hermes ile yerel bir simplex-chat deamonu üzerinden SimpleX Chat’te konuşun.",
  raft: "Bir Raft çalışma alanına dış ajan olarak katılın.",
  google_chat: "Hermes’i Cloud Pub/Sub üzerinden Google Chat’e bağlayın.",
  ntfy: "Hermes ile ntfy anlık bildirim konuları üzerinden sohbet edin (ntfy.sh ya da kendi sunucunuz).",
  whatsapp_cloud: "Hermes’i, Meta’nın barındırdığı WhatsApp Cloud API’si üzerinden kullanın (yerel köprü gerekmez).",
  buzz: "Hermes’i bir Buzz topluluk aktarıcısına bağlayın.",
  a2a: "Hermes’i A2A (ajanlar arası) protokolüyle diğer ajanlara açın ve onlardan görev alın.",
  push: "Mobil uygulamaya anlık bildirimler gönderin: biten turlar, onaylar, sorular, zamanlanmış görev ve webhook teslimleri ile ağ geçidi yeniden başlatmaları aktarılır."
}

export const introCopy = (platform: MessagingPlatformInfo, m: Translations['messaging']) =>
  m.platformIntro[platform.id] ||
  (getRuntimeI18nLocale() === 'tr' ? PLATFORM_INTRO_TR[platform.id] : undefined) ||
  PLATFORM_INTRO[platform.id] ||
  platform.description

