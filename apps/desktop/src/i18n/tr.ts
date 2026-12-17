import { defineLocale, type TranslationOverrides } from './define-locale'

export const trOverrides: TranslationOverrides = {
  connectorsPage: {
    title: 'Konnektörler',
    searchPlaceholder: (count: number) => `${count} uygulama aramak`,
    filterCategory: 'Kategori',
    categoryAll: 'Tüm kategoriler',
    uncategorised: 'Kategorisiz',
    residencyLocal: 'Bu cihazda',
    segment: {
      all: 'Tümü',
      available: 'Mevcut',
      connected: 'Bağlı',
      off: 'Kapalı'
    },
    group: {
      connected: 'Bağlı',
      connectedNote: 'Kesik bağlantılar önce.',
      available: 'Mevcut',
      off: 'Kapalı',
      offNote: 'Oturumlar korunur.'
    },
    card: {
      kindManaged: 'Yönetilen',
      kindCustom: 'MCP · Özel',
      kindPlugin: (plugin: string) => `MCP · Eklenti ${plugin}`,
      inCatalog: 'Hermes kataloğunda',
      open: (name: string) => `${name} aç`,
      turnServerOn: (name: string) => `${name} aç`,
      turnServerOff: (name: string) => `${name} kapat`,
      state: {
        accessExpired: 'Erişim süresi doldu',
        available: 'Mevcut',
        connected: 'Bağlı',
        connecting: 'Bağlanıyor…',
        connectionUnknown: 'Durum bilinmiyor',
        couldNotConnect: 'Bağlanamadı',
        offByYourOrganisation: 'Kuruluşunuzun tarafından kapalı',
        offForYou: 'Sizin için kapalı',
        serverConnecting: 'Bağlanıyor…',
        serverError: 'Hata',
        serverNeedsAuth: 'Kimlik doğrulama gerekli',
        serverOff: 'Kapalı',
        serverOn: 'Açık',
        serverOnUnused: 'Açık, kullanılmıyor'
      },
      fact: {
        tools: (count: number) => `${count} araç`,
        toolsOff: (count: number) => `${count} araç kapalı`,
        toolsOn: (count: number) => `${count} araç açık`,
        toolsSomeOn: (total: number, on: number) => `${total} araç, ${on} açık`
      },
      verb: {
        authenticate: 'Kimlik doğrula',
        connect: 'Bağlan',
        openLogs: 'Logları aç',
        reconnect: 'Yeniden bağlan',
        stopWaiting: 'Beklemeyi bırak',
        tryAgain: 'Tekrar dene',
        turnBackOn: 'Tekrar aç'
      },
      reason: {
        finishSignIn: 'İstemci oturumunuzu tamamlamak için tarayıcıda devam edin.',
        reconnect: 'Bu uygulamayı çalıştırmak için yeniden bağlanın.',
        serverError: 'Sunucu bağlantıyı reddetti.',
        serverNeedsAuth: 'Bu sunucunun yanıt vermesi için oturum açın.'
      }
    },
    page: {
      loading: 'Kataloğu ve bu bilgisayardaki sunucuları okuyor',
      emptyTitle: 'Bu alanda henüz uygulama yok. Başlamak için bilgisayarda bir sunucu ekleyin.',
      noMatchTitle: 'Eşleşen uygulama yok',
      noMatchBody: 'Burada eşleşen yok. Sunucunuzu eklemek için Hermes\'e kendi MCP sunucunuzu verin.',
      clearSearch: 'Aramayı temizle',
      hostedFailedTitle: 'Barındırılan uygulamalara ulaşılamadı.',
      hostedFailedBody: 'Bu bilgisayardaki sunucular etkilenmedi ve hâlâ çalışıyor. Hiçbir şey kapalı olmadı.',
      retry: 'Tekrar dene',
      matchesElsewhere: (count: number) => `${count} uygulama başka gruplarda da eşleşiyor.`,
      showAllMatches: 'Tüm eşleşmeleri göster',
      segmentNoMatch: (segment: string) => `${segment} içinde eşleşme olmadığı için tüm eşleşmeler gösteriliyor.`,
      freeTierNote: 'Bağlantılar oturum açana kadar bu bilgisayarda kalır.',
      signInLine: 'Yönetilen uygulamaları kullanmak için Nous oturum açın.',
      signIn: 'Oturum aç',
      managedUnavailable: 'Bu hesaplan için yönetilen uygulamalar henüz kullanılamaz.',
      writeFailed: 'Bu değişiklik kaydedilmedi.',
      refreshFailed: 'Araç listesi yenilenmedi.',
      disconnectNoAccount: 'Burada ayırmak için Hermes\'e ait bir hesap yok. Sayfayı yenileyip tekrar deneyin.',
      disconnectRefused:
        'Nous bu aşamada oturumunuzu kaldıramadı. Uygulamayı anahtara dönüp kapatın, veya daha sonra tekrar deneyin.'
    },
    add: {
      action: 'Kendi ekleyin',
      title: 'Özel MCP\'ye bağlan',
      hint: 'Bu cihazda mcp.json\'a yeni bir giriş',
      pasteLabel: 'Komut veya yongayı yapıştır',
      pastePlaceholder: 'npx -y @modelcontextprotocol/server-filesystem /path/to/dir',
      pasteNoMatch: 'Burada okunan bir sunucu yok. Aşağıdaki alanları doldurun.',
      name: 'Ad',
      nameTaken: 'Bu ad zaten kullanılıyor.',
      type: 'Tür',
      typeStdio: 'STDIO',
      typeHttp: 'Streamable HTTP',
      command: 'Başlatma komutu',
      args: 'Argümanlar',
      addArg: '+ Argüman ekle',
      envVars: 'Ortam değişkenleri',
      addEnvVar: '+ Ortam değişkeni ekle',
      passthrough: 'Ortam değişkeni passthrough',
      addPassthrough: '+ Değişken ekle',
      cwd: 'Çalışma dizini',
      url: 'URL',
      headers: 'Başlıklar',
      addHeader: '+ Başlık ekle',
      auth: 'Kimlik doğrulama',
      authNone: 'Yok',
      authOauth: 'OAuth',
      authBearer: 'Bearer jetonu',
      keyPlaceholder: 'KEY',
      valuePlaceholder: 'değer',
      removeRow: 'Bu satırı kaldır',
      editJson: 'mcp.json\'u düzenle',
      saveFailed: 'Bu sunucu kaydedilmedi.'
    },
    dialog: {
      disconnect: 'Bağlantıyı kes',
      disconnectTitle: (name: string) => `${name} bağlantısını kesin?`,
      disconnectBody: 'Hermes bu hesabın olarak hareket etmeyi durdurur. Her zaman tekrar bağlanabilirsiniz.',
      menuRefreshTools: 'Araçları yenile',
      moreActions: 'Diğer eylemler',
    },
  },
  gatewayDevices: 'Kayıtlı bağlantılar',
  gatewayManagedUpdatesEmpty: 'Güncellemelerini buradan yönetmek için Kayıtlı bağlantılar\'a bir SSH bağlantısı ekleyin.',
}

export const tr = defineLocale(trOverrides)
