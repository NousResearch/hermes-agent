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
      connectedNote: 'Kesik bağlantıları önce.',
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
      matchesElsewhere: (count: number) => `${count} uygulama başka gruplarda da eşleşiyor.',
      showAllMatches: 'Tüm eşleşmeleri göster',
      segmentNoMatch: (segment: string) => `${segment} içinde eşleşme olmadığı için tüm eşleşmeler gösteriliyor.`,
      freeTierNote: 'Bağlantılar oturum açana kadar bu bilgisayarda kalır.',
      signInLine: 'Yönetilen uygulamaları kullanmak için Nous oturum açın.',
      signIn: 'Oturum aç',
      managedUnavailable: 'Bu hesaplan için yönetilen uygulamalar henüz kullanılamaz.',
      writeFailed: 'Bu değişiklik kaydedilmedi.',
      refreshFailed: 'Araç listesi yenilenmedi.',
      disconnectNoAccount: 'Burada ayırmak için Hermes\'e ait bir hesap yok. Sayfayı yenileyip tekrar deneyin.',
      disconnectRefused: 'Nous bu aşamada oturumunuzu kaldıramadı. Uygulamayı anahtara dönüp kapatın, veya daha sonra tekrar deneyin.'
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
      moreActions: 'Diğer eylemler'
    },
  },
  gatewayDevices: 'Kayıtlı bağlantılar',
  gatewayManagedUpdatesEmpty: 'Güncellemelerini buradan yönetmek için Kayıtlı bağlantılar\'a bir SSH bağlantısı ekleyin.',

  // Messaging section - critical UI strings
  messaging: {
    title: 'Mesajlaşma',
    detail: 'Telegram, Slack, Discord ve daha fazlasını ayarlayın',
    artifacts: {
      title: 'Artıkatlar',
      detail: 'Oluşturulan çıktıları tarayın'
    },
    sectionEntries: {
      sessions: {
        title: 'Sessions panel',
        detail: 'Sessions aralayın, pinleyin ve yönetin'
      },
      system: {
        title: 'Sistem panel',
        detail: 'Gateway durumu, loglar ve tanılama'
      },
      usage: {
        title: 'Kullanım panel',
        detail: 'Token, maliyet ve yetenek aktivitesi'
      }
    },
    providerNavigate: 'Gezin',
    providerSessions: 'Sessions',
    refresh: 'Yenile',
    refreshing: 'Yenileniyor...',
    noResults: 'Eşleşen sonuç bulunamadı.',
    pinSession: 'Sessiği pinle',
    unpinSession: 'Pin iptali',
    exportSession: 'Sessiği dışa aktar',
    deleteSession: 'Sessiği sil',
    noSessions: 'Henüz session yok',
    gatewayRunning: 'Mesajlaşma gateway\'ı çalışıyor',
    gatewayStopped: 'Mesajlash gateway\'ı durdu',
    hermesActiveSessions: (version: string, count: number) => `Hermes ${version} · Aktif session ${count}`,
    restartGateway: 'Gatewayı yeniden başlat',
    openBrowser: 'Tarayıcıyı aç',
    toggleBrowser: 'Tarayıcıyı aç/Kapat',
    gatewayRestartFailed: 'Gateway yeniden başlatma hatası',
    sharedGatewayRestartTitle: 'Paylaşılan gateway yeniden başlat',
    sharedGatewayRestartDescription: 'Tüm oturumlar kapatılıp yeniden başlatılacak',
    sharedGatewayRestartConfirm: 'Tüm oturumları kapatıp yeniden başlatmak istediğinizden emin misiniz?',
    sections: {
      setUp: 'Ayarlayın',
      notSetUp: 'Ayarlanmadı',
      manage: 'Yönet'
    },
    filter: 'Filtrele',
    filterShow: 'Göster',
    clearSearch: 'Aramayı temizle',
    waitingChip: (count: number) => `${count} bekliyor`,
    turnOn: (name: string) => `${name`ı`} aç`,
    noChanges: 'Kaydedilecek değişiklik yok',
    emptyTitle: 'Mesajlaşma platformu bulunamadı',
    emptyQuery: (query: string) => `“${query}” eşleşmeyen platform yok`,
    emptyBody: 'Başka bir ara ara veya filtrele deneyin.',
    catalog: {
      sectionTitle: 'Yüklenebilir',
      badges: {
        official: 'Resmi',
        verified: 'Onaylı'
      },
      notInstalled: 'Yüklenmedi',
      intro: (name: string) => `${name` bir Hermes eklentisi.`} Yükleyerek devre dışı bırakın, ardından burada kimlik bilgilerini girin.`,
      disclosure: 'Açıklama:',
      install: 'Yükle',
      installing: 'Yükleniyor...'
    },
    searchAria: 'Sessions ara',
    searchPlaceholder: 'Sessions ara…',
    noMatch: (query: string) => `“${query}” eşleşen session yok`,
    results: 'Sonuçlar',
    pinned: 'Pinli',
    resizePinned: 'Pin boyutunu değiştir (sıfırlamak için çift tıkla)',
    hidePinnedDetails: 'Pinli profili ve gateway\'ı gizle',
    showPinnedDetails: 'Pinli profili ve gateway\'ı göster',
    sessions: 'Session',
    terminal: 'Terminal',
    files: 'Dosyalar',
    review: 'Gözden geçir',
    logs: 'Loglar',
    cronJobs: 'Cron görevleri',
    groupAriaGrouped: 'Tek liste olarak sessions göster',
    messaging: {
      title: 'Hermes\'in masa başında olmama vakti',
      text: 'Telegram, Discord, Slack ve daha fazlası — aynı agent, aynı memory'
    },
    artifacts: {
      title: 'Hermes tarafından oluşturulan her şey',
      text: 'Her session'dan görüntüler, dosyalar ve linkler, tek bir yerde indekslendi'
    },
    cron: {
      title: 'Kendiliğinden çalışan iş',
      text: 'Her saat, gece yarısı ya da cron ifadesi olarak bir prompt çalıştırın'
    },
    'command-palette': {
      title: 'Tek kutu herşey için',
      text: 'Sessionlar, ayarlar, yetenekler ve komutlar — hepsi paletten cevap verir'
    },
    profiles: {
      title: 'Profiller ayrı',
      text: 'Her birinin kendi Hermes'sı — kendi anahtarları, kendi memory, kendi sessionlar'
    },
    'composer-mentions': {
      // placeholder for now
    }
  },

  messages: {
    choose: 'Seç',
    chooseHelp: 'Bir platform seçin',
    previewLoading: 'Yükleniyor',
    previewError: 'Hata',
    previewHelp: 'Önizleme',
    previewLimit: 'Sınır',
    you: 'Siz',
    snapshot: 'Anlık görüntü',
    copyNotice: 'Kopyalama uyarısı',
    importing: 'İkiliyor',
    open: 'Aç',
    continue: 'Devam',
    importError: 'İkileme hatası',
    common: 'Ortak',
    apply: 'Uygula',
    back: 'Geri',
    save: 'Kaydet',
    saving: 'Kaydediliyor',
    cancel: 'İptal',
    change: 'Değiştir',
    clear: 'Temizle',
    close: 'Kapat',
    collapse: 'Kollapse',
    confirm: 'Onayla'
  },

  chat: {
    appearance: 'Görünüm',
    workspace: 'Çalışma alanı',
    safety: 'Güvenlik',
    memory: 'Memory',
    voice: 'Ses',
    advanced: 'Gelişmiş',
    searchPlaceholder: 'Ara',
    about: 'Hakkında',
    config: 'Ayarlar',
    gateway: 'Gateway',
    keys: 'Anahtarlar',
    mcp: 'MCP',
    sessions: 'Session',
    modeOptions: 'Mod seçenekleri',
    light: 'Açık',
    dark: 'Koyu',
    system: 'Sistem',
    appearance: 'Görünüm',
    redesign: 'Yeniden düzen',
    toolViewTitle: 'Araç Görünümü',
    toolViewDesc: 'Araç önizlemesi',
    product: 'Ürün',
    introSplashTitle: 'Giriş sürüşü başlığı',
    embedsTitle: 'Emlentiler başlığı',
    chatTextScaleTitle: 'Chat metin ölçeği'
  }
}

export const tr = defineLocale(trOverrides)