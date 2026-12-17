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
      noMatchBody: 'Burada eşleşen yok. Sunucunuzu eklemek için Hermes\'e kendi MCP sunucununu verin.',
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
    }
  },
  gatewayDevices: 'Kayıtlı bağlantılar',
  gatewayManagedUpdatesEmpty: 'Güncellemelerini buradan yönetmek için Kayıtlı bağlantılar\'a bir SSH bağlantısı ekleyin.',
  appTour: {
    sessions: {
      title: 'Sohbetleriniz',
      text: 'Her sohbet burada. Arayın, pinleyin veya yeniden açın.'
    },
    composer: {
      title: 'Burada sorun',
      text: 'Ne yapmak istediğinizi söyleyin. Dosya getirmek için @ yazın.'
    },
    newSession: {
      title: 'Yeni başla',
      text: 'Yeni bir session kendi bağlamını alır. İş başına bir tane kullanın.'
    },
    model: {
      title: 'Model seçici',
      text: 'Size cevap veren modeli seçer.'
    },
    modelLocal: 'Bu bilgisayarda bir model yerel olarak çalıştırılabilir: Ayarlar > Sağlayıcılar > Yerel Modeller.',
    capabilities: {
      title: 'Yetenekler',
      text: 'Hermes kullanabileceği beceriler, araçlar ve eklentiler. Burada ekleyin.'
    },
    messaging: {
      title: 'Mesajlaşma',
      text: 'Hermes\'e Telegram, Slack, Discord ve daha fazlasından ulaşın.'
    },
    rightPane: {
      title: 'İş alanı',
      text: 'Dosyaları, terminali, gözden geçirmeyi ve tarayıcıyı sağda açar.'
    }
  },
  catalog: {
    add: 'Ekle',
    added: 'Eklendi',
    discover: 'Keşfet',
    featured: 'Öne çıkan',
    explorePlugins: 'Eklentileri keşfet',
    exploreSkills: 'Becerileri keşfet',
    mostStarred: 'En çok yıldıza',
    newest: 'En yeni',
    recentlyUpdated: 'Yakın zamanda güncellendi',
    mostUsed: 'En çok kullanılan',
    relevance: 'İlgililik',
    updateAvailable: 'Güncelleme',
    updatesAvailable: (count: number) => `Güncellemeler · ${count}`,
    alphabetical: 'Ad',
    sortBy: 'Sırala',
    seeAll: 'Tümünü gör',
    related: 'Bunlara benzer',
    tags: 'Etiketler',
    screenshots: 'Ekran görüntüleri',
    listView: 'Liste görünümü',
    cardView: 'Kart görünümü',
    installTitle: (name: string) => `“${name}” yükle?`,
    installDescription: 'Bu beceri yeni sessionlarda kullanılabilir. Yalnızca güvenildiğiniz kaynaklardan yükleyin.',
    installTo: 'Şuraya yükle',
    thisComputer: 'Bu bilgisayar',
    installing: 'Yükleniyor...',
    installComplete: (name: string) => `“${name}” yüklendi`,
    destinationChanged: 'Hedef değişti. Bu diyaloğu kapatıp yükleme bağlantısını tekrar açın.',
    install: 'Yükle',
    installed: 'Yüklendi',
    searchSkills: 'Beceriler ara',
    searchCategories: 'Kategoriler ara',
    noCategoryMatches: (query: string) => `“${query}” ile eşleşen kategori yok.`,
    clearSearch: 'Aramayı temizle',
    showAllCategories: (count: number) => `Tümünü göster (${count})`,
    searchPlugins: 'Eklentiler ara',
    allSources: 'Tüm kaynaklar',
    allCategories: 'Tüm kategoriler',
    about: 'Hakkında',
    author: 'Yazar',
    source: 'Kaynak',
    category: 'Kategori',
    version: 'Sürüm',
    platforms: 'Platformlar',
    requires: 'Gerekli',
    tools: 'Araçlar',
    hooks: 'Hook\'lar',
    middleware: 'Ara katman',
    commands: 'Komutlar',
    license: 'Lisans',
    addedDate: 'Eklendi',
    updatedDate: 'Güncellendi',
    repository: 'Depo',
    documentation: 'Dokümantasyon',
    noResults: 'Eşleşme yok',
    tryAnother: 'Başka bir arama yapın veya filtrelerinizi temizleyin.',
    clearFilters: 'Filtreleri temizle',
    filters: 'Filtreler',
    filtersActive: (count: number) => `Filtreler (${count} aktif)`,
    sortedBy: (label: string) => `Sırala: ${label}`,
    updatesFilter: (count: number) => `Güncellemeler ${count}`,
    updateAllCount: (count: number) => `Tümünü güncelle (${count})`,
    loadFailed: 'Kataloğu yükleyemedi',
    retry: 'Tekrar dene',
    more: 'Daha fazla göster',
    pinned: 'İncelenmiş commit',
    snapshotHint: 'Hermes kataloğundan. Keşfetmek kaynak depolara hiçbir zaman ulaşmaz.',
    installHint: 'Yüklemeden önce kaynağı inceleyin. Değişiklikler yeni sessionlar için geçerli.',
    results: (count: number) => `${count.toLocaleString()} sonuç`,
    back: 'Sonuçlara geri',
    tier: 'Seviye',
    previousSlide: 'Önceki öne çıkan',
    nextSlide: 'Sıradaki öne çıkan',
    slideOf: (index: number, count: number) => `${index} / ${count}`,
    tierLabels: {
      official: 'Resmi',
      verified: 'Onaylı',
      community: 'Topluluk'
    },
    tiers: {
      official: {
        title: 'Resmi Eklentiler',
        blurb: 'Nous Research tarafından geliştirilen ve sürdürülen.'
      },
      verified: {
        title: 'Doğrulanmış Eklentiler',
        blurb: 'Entegrasyonu yapan firmadan, Nous tarafından doğrulanan.'
      }
    },
    moreToExplore: 'Daha fazla keşfet',
    moreToExploreBlurb: 'Kataloğun daha küçük köşeleri, tek yerde.',
    skillsFor: (category: string) => `${category.toLowerCase()} için beceriler.`,
    discoverKind: (kind: string) => `${kind} keşfet`,
    developer: {
      heading: 'Geliştirici Modu',
      title: 'Hermes için yaz',
      pitch: 'Bir araç, bağlantı, eklenti veya Mod mı?',
      pitchFollowUp: 'Yapmak istediniz ama nasıl yapacağınızı bilmiyor musunuz?',
      submit: 'Mod gönder',
      docs: 'Geliştirici Dokümantasyonu'
    },
    toolsets: {
      mostUsed: 'En çok kullanılan',
      mostUsedBlurb: 'Bu profilde Hermes en çok neye başvurur.',
      essentials: 'Temel',
      essentialsBlurb: 'Çoğu Hermes işi bunun üzerinde çalışır.',
      toolCount: (count: number) => `${count} ${count === 1 ? 'araç' : 'araç'}`,
      callCount: (count: string, calls: number) => `${count} ${calls === 1 ? 'çağrı' : 'çağrı'}`,
      themes: {
        work: {
          label: 'Taray, çalış ve otomatikleştir',
          blurb: 'Tarayıcı ve masaüstü kontrolü, dosya düzenleme, kod çalıştırma ve iş planlama.'
        },
        create: {
          label: 'Gör, duyar ve oluştur',
          blurb: 'Görüntü ve videoya bakar, sesi transcribe eder ve medya üretir.'
        },
        recall: {
          label: 'Bellek ve bilgi',
          blurb: 'Hermes ne hatırlar ve hangi becerilere ve geçmişlere aranabilir.'
        },
        connect: {
          label: 'Bağla ve ulaş',
          blurb: 'Hesaplar, diğer ajanlar, akıllı ev ve web dışı arama.'
        },
        more: {
          label: 'Daha fazla araç',
          blurb: 'Bu profilde açılabilecek herşey.'
        }
      }
    }
  },
  connectors: {
    title: 'Uygulamalarınızı bağlayın',
    connect: 'Bağlan',
    skip: 'Şimdi değil',
    cancel: 'Beklemeyi bırak',
    retry: 'Tekrar dene',
    grant: 'Yeniden bağlan',
    connected: 'Bağlı',
    checking: 'Uygulamalarınız kontrol ediliyor…',
    notConnected: 'Bağlı değil',
    skipped: 'Atlandı',
    disabled: 'Kullanılamaz',
    failed: 'Bağlanamadı',
    needsAuth: 'Erişim süresi doldu',
    opening: 'Oturum açılıyor…',
    waiting: 'Tarayıcınızı bekliyor…',
    timeout: 'Yetkilendirme için hâlâ bekleniyor.',
    refresh: 'Durumu yenile',
    connectError: 'Yetkilendirme başlatılamadı. Tekrar deneyin.',
    connectErrorFor: (app: string) => `${app} için yetkilendirme başlatılamadı.`,
    unavailable: 'Bu oturum için konnektörler kullanılamaz.',
    ownerMissing: 'Bağlantılarını yönetmek için bu konuşmayı yeniden açın.',
    search: 'Uygulama ara',
    empty: 'Eşleşen uygulama yok',
    disclaimer: 'Bağlamak isteğe bağlıdır. Yalnızca Hermes kullanmasını istediğiniz uygulamalar için yetkilendirin.',
    execution: 'Konnektör araçları',
    setup: (server: string) => `${server} kurulumu`,
    openInBrowser: 'Tarayıcıda aç',
    setupCancel: 'İptal',
    authorizedToolsUnavailable: 'Yetkilendi. Araçlar kullanılamaz.',
    required: 'Zorunlu',
    namedAccount: (app: string, alias: string) => `Hermes bu ${app} hesabını ${alias} olarak adlandırdı.`,
    renameAccount: 'Yeniden adlandır',
    directory: {
      suggested: 'Önerilen',
      allApps: 'Tüm uygulamalar',
      receiptConnected: (apps: string) => `Bağlandı: ${apps}`,
      receiptNone: 'Yeni uygulamalar bağlanmadı',
      receiptTimedOut: '10 dakika sonra kapandı',
      finishInBrowser: 'Tarayıcıda tamamla',
      signInFailed: 'Bağlanamadı. Yeniden denemek için tıklayın'
    }
  },
  externalOpenFailed: {
    title: 'Bu bağlantıyı açamadım',
    message: 'Bu adresi açmak için hiçbir tarayıcı kayıtlı değil. Bağlantıyı kopyalayıp manuel olarak açın.',
    copyUrl: 'Bağlantıyı kopyala',
    close: 'Kapat',
    missing: {
      title: 'Dosya bulunamadı',
      message: 'Bu dosya mevcut değil — silinmiş ya da taşınmış olabilir veya başka bir bilgisayarda duruyor.'
    }
  },
  firstRun: {
    guide: {
      title: 'Ajanınızı kurun',
      resume: 'Kurulumu devam ettir',
      upgradeRequired: 'Bu bilgisayardaki Hermes, session olmadan kurulum için güncellemeye ihtiyaç duyuyor. O bilgisayarda hermes update çalıştırın, Hermes\'i yeniden başlatın ve tekrar deneyin. Sohbetlerinizde değişiklik yok.',
      intro: 'Birkaç isteğe bağlı tercih, ardından normal sohbetiniz. Kurulum bir konuşma oluşturmaz.',
      appearance: 'Görünüm',
      model: 'Model seçin',
      ready: 'Modeliniz hazır.',
      providerNeeded: 'Bir sağlayıcı bağlayın veya mesaj göndermeden önce ücretsiz modeli kullanın.',
      freeModel: 'Ücretsiz modeli kullan',
      freeUnavailable: 'Ücretsiz model burada kullanılamaz. Bir sağlayıcı bağlayın veya sonra seçin.',
      providers: 'Bir sağlayıcı bağlayın',
      finish: 'Kurulumu bitir',
      skip: 'Kurulumu atla',
      back: 'Geri',
      check: 'Hazır olup olmadığını kontrol et',
      checking: 'Kontrol ediliyor…',
      privacy: 'Kullanım metriklerinin paylaşılması isteğe bağlıdır.'
    },
    beats: {
      name: 'Ad',
      theme: 'Vurgu rengi',
      layout: 'Düzen',
      connectors: 'Uygulamalar',
      plugins: 'Eklentiler',
      tour: 'Seyahat',
      build: 'İlk görev'
    },
    namePlaceholder: 'Adınız',
    useName: (name: string) => `“${name}” kullan`,
    install: 'Yükle',
    installed: 'Yüklendi',
    loading: 'Yükleniyor…',
    noPlugins: 'Şu anda gösterilecek eklenti yok.',
    noneChosen: 'Hiçbiri',
    noAnswer: 'Cevap yok',
    answerRefused: 'Cevap kabul edilmedi',
    tours: {
      quick: 'Hızlı tur',
      full: 'Herşeyi göstersin',
      skip: 'Atla, bir şeye başlayalım'
    },
    skippedAll: 'Kurulum atlandı',
    skipTip: 'Rehberli kurulumu bitirip yeni bir sohbet açın.',
    skipFailed: 'Kurulum atlanamadı',
    slashOffTitle: 'Kurulum sırasında slash komutları kapalı',
    slashOffBody: 'Kurulum bitince normal şekilde çalışır.',
    localModel: {
      title: 'Bu bilgisayar modeli yerel olarak çalıştırabilir',
      text: (model: string, size: string) => `${model} (${size}) donanımınızın içinde. Ücretsiz çalışır ve sohbetleriniz bu bilgisayarda kalır.`,
      setUp: 'Kurulumu yap',
      notNow: 'Şimdi değil'
    },
    intro: {
      greeting: 'Merhaba, ben Hermes.',
      plan: 'Size bazı ayarlar yapalım. Sonra bir şey harika yapalım.'
    },
    rerun: {
      title: 'Kurulumu yeniden çalıştır',
      description: 'Şu anki modelinizle ilk kurulum adımlarını gezen yeni bir kurulum sohbeti açın.',
      action: 'Yeniden çalıştır',
      failed: 'Kurulum başlatılamadı'
    }
  },
  gatewayAutostart: {
    sectionTitle: 'Başlangıç',
    title: 'Hermes\'i oturum açarken arkada çalış',
    tooltip: 'Rutines ve telefon bağlantıları uygulamayı açmadan çalışır. Kapalıysa, bunları kullanmak için oturum açtığınızda Hermes\'i açın.',
    changeLater: 'Bunu istediğiniz zaman Ayarlar > Gateway\'dan değiştirebilirsiniz.',
    infoLabel: 'Hermes\'i arkada çalıştırma hakkında',
    status: {
      updating: 'Güncelleniyor…',
      activeLaunchd: 'Etkin · macOS LaunchAgent',
      activeSystemd: 'Etkin · systemd kullanıcı hizmeti',
      activeWindows: 'Etkin · Windows oturum başlangıç',
      activeGeneric: 'Etkin · oturum hizmeti kurulu'
    },
    applyFailed: 'Arkada çalışmayı açamadım. İstediğiniz zaman Ayarlar\'dan değiştirebilirsiniz.',
    loadFailed: 'Arkada ayarı okunamadı',
    saveFailed: 'Arkada ayarı değiştirilemedi',
    unavailable: {
      managed: 'Sistem yapılandırması bunu yönetiyor, Hermes buradan değiştiremiyor.',
      aliasUnavailable: 'Windows Ayarlar > Uygulamalar > Gelişmiş uygulama ayarları > Uygulama yürütme özel durumları > Hermes uygulama yürütme kısayolunu açın ve tekrar deneyin.',
      container: 'Hermes bir container içinde çalıştığında kullanılamaz.',
      unsupported: 'Bu bilgisayar Hermes\'i oturum açarken arkada çalıştıramaz.'
    }
  },
  githubPrLink: {
    stateMerged: 'Birleştirildi',
    stateOpen: 'Açık',
    stateDraft: 'Taslak',
    stateClosed: 'Kapatıldı',
    branch: 'Şube',
    privateRepo: 'Özel depo'
  },
  linearIssueLink: {
    stateTriage: 'Triage',
    stateBacklog: 'Backlog',
    stateUnstarted: 'Todo',
    stateStarted: 'İşin Progress',
    stateCompleted: 'Tamamlandı',
    stateCanceled: 'İptal edildi',
    priorityUrgent: 'Acil',
    priorityHigh: 'Yüksek',
    priorityMedium: 'Orta',
    priorityLow: 'Düşük',
    priority: 'Öncelik',
    assignee: 'Atanan',
    labels: 'Etiketler'
  },
  sharedMetrics: {
    consentTitle: 'Kullanım istatistikleri paylaşılacak?',
    dialogTitle: 'Kullanım istatistikleri',
    consentBody:
      'Hermes, nasıl kullandığınızı sayabilir: session uzunluğu, hangi modeller ve araçlar çalıştığı, ne zaman bir şey başarısız oldu. Mesajlarınızı, dosyalarınızı, yollarınızı veya hata metnini asla kaydetmez.',
    whatIsCollected: 'Neden sayılır',
    collectedActivity: 'Sessionlar: uzunluk, sonuç, hata tipi, günlük aktif süre',
    collectedModels: 'Modeller, token toplamları, Welcome veya Portal rotaları, yeniden denemeler ve yedekler. Ayrıca: kurulumları, kesilen görevleri ve metrik teslimat durumunu tetikleyenler',
    collectedNames: 'Özellikler: kullanılan yerleşik araçlar, komutlar ve uygulama alanları, değiştirilen veya kapatılan ayarlar',
    collectedMilestones: 'Kurulum: hangi adımlar bitti, sağlayıcı bağlantıları, kaç beceri, eklenti ve görev',
    collectedReliability: 'Uygulama sağlığı: çökmeler, başlangıç ve yanıt hızı, güncellemeler, mesajlaşma bağlantıları, her türden kaç gateway bağladığınız, nasıl oturum açtığınız ve başladığınız, bağlantı çalışıyor mu',
    collectedUsage: 'Ajan kalitesi: kaçırılan düzenlemeler, bozuk araç çağrıları, takılan döngüler, görevi başına maliyet',
    collectedMachine: 'Makine: işletim sistemi, RAM aralığı, GPU tipi, Hermes sürümü, yerel model kullanımı',
    sending:
      'Paylaşırsanız, Hermes bu profil için rastgele bir ID ile günde bir kez nousa istatistik gönderir. Hermes kurulduğuna dair tek seferlik bir not dışında, onay almadan önceki istatistikler asla gönderilmez. Bunu Ayarlar\'dan istediğiniz zaman değiştirebilirsiniz.',
    readDocs: 'Ayrıntıları oku',
    share: 'Nous ile paylaş',
    off: 'Teşekkürler',
    saveFailed: 'Seçiminizi kaydedemedi',
    sendLabel: 'Kullanım istatistiklerini Nous ile paylaş',
    sendDesc:
      'Sadece sayılar, bu profil için rastgele bir ID ile günde bir kez gönderilir. Mesajlarınızı, dosyalarınızı, yollarınızı veya hata metnini asla göndermez.',
    unavailable: 'Bu ayarı değiştirmek için Hermes arayüzünü güncelleyin.',
    stripBody: 'Sadece sayılar. Asla mesajlarınız veya dosyalarınız.',
    stripReaskBody: 'Bir kez daha soruluyor: daha eski bir sürüm “Teşekkürler”\'i bu göründüğünüzden önce kaydedebilirdi.',
    stripChoices: { share: 'Nous ile paylaş', off: 'Teşekkürler' },
    stripDetails: 'Ayrıntılar'
  },
  sandbox: {
    starting: 'Sandbox başlatılıyor…',
    stopping: 'Sandbox durduruluyor…',
    restarting: 'Sandbox yeniden başlatılıyor…'
  },
  inbox: {
    title: 'Giriş Kutusu',
    unreadCount: (count: number) => `${count} okunmamış`,
    loading: 'Giriş kutusu yükleniyor…',
    loadFailed: 'Giriş kutusu yüklenemedi',
    emptyTitle: 'Henüz sonuç yok',
    emptyDesc:
      'Bu Giriş Kutusu bu profile ait planlanan görevlerin gönderme olduğu sonuçları gösterir. Bir görevin teslimat ayarlarını ve son çalıştırmalarını Planlanan Görevler bölümünde kontrol edin.',
    running: 'Çalışıyor',
    unread: 'Okunmamış',
    noPreview: 'Cevapsız bitti.',
    refresh: 'Yenile',
    refreshing: 'Yenileniyor…',
    markReadFailed: 'Sonucu okundu olarak işaretleyemedi',
    newResultsTitle: (count: number) => `${count} yeni planlanan görev sonucu`,
    newResultsBody: 'Bunu okumak için Giriş Kutusu\'nu açın.'
  }

  messaging: {
    title: 'Mesajlaşma',
    detail: 'Telegram, Slack, Discord ve daha fazlasını ayarlayın',
    artifacts: {
      title: 'Artıkatlar',
      detail: 'Oluşturulan çıktıları tarayın'
    },
    sectionEntries: {
      sessions: {
        title: 'Sohbet paneli',
        detail: 'Sohbet'leri yönetin, pinleyin ve düzenleyin'
      },
      system: {
        title: 'Sistem paneli',
        detail: 'Mesajlaşma gateway durumu, loglar ve tanılama'
      },
      usage: {
        title: 'Kullanım paneli',
        detail: 'Kimlik bilgileri, maliyet ve yetenek aktivitesi'
      }
    },
    providerNavigate: 'Gezin',
    providerSessions: 'Sohbet',
    refresh: 'Yenile',
    refreshing: 'Yenileniyor...',
    noResults: 'Eşleşen sonuç bulunamadı.',
    pinSession: "Sohbet'i pinle",
    unpinSession: 'Pin iptali',
    exportSession: "Sohbet'i dışa aktar",
    deleteSession: "Sohbet'i sil",
    noSessions: 'Henüz sohbet yok',
    gatewayRunning: "Mesajlaşma gateway'ı çalışıyor",
    gatewayStopped: "Mesajlaşma gateway'ı durdu",
    hermesActiveSessions: (version: string, count: number) => `Hermes ${version} · Aktif session ${count}`,
    restartGateway: "Gateway'ı yeniden başlat",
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
    turnOn: (name: string) => `${name} aç`,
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
      intro: (name: string) => `${name} bir Hermes eklentisi. Yükleyerek devre dışı bırakın, ardından burada kimlik bilgilerini girin.`,
      disclosure: 'Açıklama:',
      install: 'Yükle',
      installing: 'Yükleniyor...'
    },
    searchAria: "Session'ları ara",
    searchPlaceholder: 'Session ara…',
    noMatch: (query: string) => `“${query}” eşleşen session yok`,
    results: 'Sonuçlar',
    pinned: 'Pinli',
    resizePinned: 'Pin boyutunu değiştir (sıfırlamak için çift tıkla)',
    hidePinnedDetails: "Pinli profili ve gateway'ı gizle",
    showPinnedDetails: "Pinli profili ve gateway'ı göster",
    sessions: 'Sohbet',
    terminal: 'Terminal',
    files: 'Dosyalar',
    review: 'Gözden geçir',
    logs: 'Loglar',
    cronJobs: 'Cron görevleri',
    groupAriaGrouped: 'Tek liste olarak sessionlar göster',
    messaging: {
      title: 'Hermes'in masa başında olmama vakti',
      text: 'Telegram, Discord, Slack ve daha fazlasını — aynı ajan, aynı hafıza'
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
    memory: 'Hafıza',
    voice: 'Ses',
    advanced: 'Gelişmiş',
    searchPlaceholder: 'Ara',
    about: 'Hakkında',
    config: 'Ayarlar',
    gateway: 'Ağ geçidi',
    keys: 'Anahtarlar',
    mcp: 'MCP',
    sessions: 'Sohbet',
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

  boot: {
    ready: 'Hermes Masaüstü hazır',
    loadingDesktopHeadline: 'Masaüstü uygulaması yükleniyor...',
    loadingSubtitle: 'Ajans hazır olduğunda burada açılır. Bu biraz zaman alabilir.',
    desktopBootFailedWithMessage: message => `Masaüstü başlatma başarısız oldu: ${message}`,
    steps: {
      connectingGateway: 'Canlı masaüstü ağ geçidi bağlantısı kuruluyor',
      loadingSettings: 'Hermes ayarları yükleniyor',
      loadingSessions: 'Son sohbetler yükleniyor',
      retryingRemoteBackend: 'Uzak Hermes arka uçuna yeniden bağlanıyor…',
      startingDesktopConnection: 'Masaüstü bağlantısı başlatılıyor',
      startingHermesDesktop: 'Hermes Masaüstü başlatılıyor…'
    },
    webapp: {
      ready: 'Hermes hazır',
      loadingHeadline: 'Web uygulaması yükleniyor...',
      steps: {
        startingConnection: 'Bağlantı başlatılıyor',
        startingHermes: 'Hermes başlatılıyor…'
      }
    },
    errors: {
      backgroundExited: 'Sohbetlerinizi çalıştıran hizmet beklenmedik şekilde kapandı. Süreci devam ettirmek için yeniden başlatın — sohbetleriniz ve ayarlarınız güvende.',
      backgroundExitedDuringStartup: 'Hermes başladıktan hemen sonra durdu.',
      backendStopped: 'Hermes arka planda çalışmayı durdurdu',
      restartHermes: 'Hermes'i yeniden başlat',
      openLogs: 'Günlükleri aç',
      desktopBootFailed: 'Hermes başlatılamadı',
      gatewayConnectionLost: 'Hermes bağlantısını kaybetti',
      gatewayConnectionLostDetail: 'Yeniden bağlanmaya devam ediliyor. Okumaya ve taslaklara devam edebilirsiniz. Bu sorun sürerse şimdi yeniden bağlanın veya bağlantı ayarlarınızı kontrol edin.',
      reconnectNow: 'Şimdi yeniden bağlan',
      connectionSettings: 'Bağlantı ayarları',
      gatewaySignInRequired: 'Uzak Hermes oturumunuzu dışarıda bıraktı',
      gatewaySignInRequiredDetail: 'Yeniden bağlanmak için tekrar giriş yapın. Sohbetleriniz ve ayarlarınız güvende.',
      signInAgain: 'Tekrar giriş yap',
      ipcBridgeUnavailable: "Hermes Masaüstü kendi arka plan katmanıyla konuşamadı. Uygulamayı yeniden başlatın."
    },
    causes: {
      exitedEarly: "Hermes'in arka plan hizmeti başladıktan hemen sonra durdu.",
      timedOut: "Hermes'in arka plan hizmeti zamanında yanıt vermedi.",
      permission: "Hermes veri klasörüne yazamadı (izin sorunu).",
      diskFull: 'Disk doldu, bu yüzden Hermes başlatılamadı.',
      portInUse: 'Hermes'in ihtiyaç duyduğu ağ portunu başka bir program kullanıyor.',
      installMissing: "Hermes kurulumunun bir kısmı eksik. Geri yüklemek için Kurulumu Onar seçeneğini kullanın."
    },
    failure: {
      title: "Hermes başlatılamadı",
      description: "Hermes'in arka plan hizmeti açılmadı. Aşağıdaki kurtarma adımlarından birini deneyin. Burada yapılan hiçbir şey sohbetlerinizi veya ayarlarınızı silmez.",
      details: 'Ayrıntılar',
      remoteTitle: 'Uzak ağ geçidi girişi gerekli',
      remoteDescription: 'Uzak ağ geçidi oturumunuzun süresi doldu. Yeniden bağlanmak için tekrar giriş yapın. Burada yapılan hiçbir şey sohbetlerinizi veya ayarlarınızı silmez.',
      webappTitle: 'Hermes'e giriş yap',
      webappDescription: 'Bu tarayıcıyı oturum açmak için bu bilgisayarda hermes webapp çalıştırın.',
      retry: 'Tekrar dene',
      repairInstall: 'Kurulumu onar',
      useLocalGateway: 'Yerel ağ geçidi kullan',
      gatewaySettings: 'Ağ geçidi ayarları',
      back: 'Geri',
      openLogs: 'Günlükleri aç',
      repairHint: 'Kurulumu onar yükleyiciyi yeniden çalıştırır ve taze bir makinede birkaç dakika sürebilir.',
      bundledReinstallHint: "Bu paketli kurulum uygulamadan içinden kendi kendini onaramaz — arka ucu geri yüklemek için uygulamayı yeniden kurun.",
      reinstallApp: 'Uygulamayı yeniden kur',
      remoteSignInHint: signInLabel =>
        `Kayıtlı uzak tarayıcı oturumundan çıkarır, ardından ${signInLabel} açar. Yerine yerel ağ geçidine geçmek için yerel ağ geçidi kullanın.`,
      signOutAndSignIn: 'Çıkış yap ve giriş yap',
      remoteFailureHint: 'Ağ geçidi adresini ve girişi Ağ Geçidi Ayarları altında kontrol edin veya yerel ağ geçidine geçin.',
      cloudDownTitle: 'Nous Bulut ajansı kesildi',
      cloudDownDescription: 'Bu ağ geçidi bağlandığı Nous tarafından yönetilen bulut ajansı bir sunucu hatası döndürüyor. Buradan yeniden başlatılamaz — durumunu kontrol edin, yerel ağ geçidine geçin veya destek alın.',
      cloudDownHint: 'Aşağıdaki düğmeler Nous Portalı (örnek durumunu ve denetimlerini) ve destek için Discord'umuzu açar.',
      cloudDownCheckPortal: 'Portal durumunu kontrol et',
      cloudDownDiscord: 'Discord'da yardım al',
      hideRecentLogs: 'Son günlükleri gizle',
      showRecentLogs: 'Son günlükleri göster',
      signedInTitle: 'Giriş yapıldı',
      signedInMessage: 'Uzak ağ geçidi yeniden bağlanıyor…',
      signInIncompleteTitle: 'Giriş eksik',
      signInIncompleteMessage: 'Giriş penceresi kimlik doğrulaması tamamlanmadan önce kapandı.',
      browserSignInIncompleteMessage: 'Giriş tarayıcıda tamamlanmadı.',
      signInFailed: 'Giriş başarısız',
      signInToRemoteGateway: 'Uzak ağ geçidine giriş yap',
      signInWithProvider: provider => `${provider} ile giriş yap`,
      identityProvider: 'kimlik sağlayıcınız'
    },
    updateHold: {
      title: 'Daha önce bir güncelleme Hermes'i tutuyor',
      titleUnverified: "Hermes son güncellemenin bittiğini teyit edemiyor",
      description: 'Hermes, bir güncellemenin hâlâ değiştiren dosyaları yükleyememek için başlamayı erteliyor. Tutma biter kendiliğinden başlar.',
      heldByProcess: pid =>
        `Güncelleme (süreç ${pid}) çıktı, ama başlattığı bir süreç hâlâ Hermes kurulumunu tutuyor.`,
      heldUnknown: 'Bir güncelleme çıktı, ama başlattığı bir süreç hâlâ Hermes kurulumunu tutuyor.',
      unverified: "Güncelleme yardımcı şu anda Hermes kurulumunu kimin tuttuğunu kontrol edemedi. Hermes kontrolü sürdürüyor.",
      since: time => `${time} dan bekleniyor`,
      lastChecked: time => `Son kontrol: ${time}`,
      recoveryHint: 'Bu genellikle birkaç dakikada geçerli. Geçmezse: Hermes'i kapatın, kalan git veya hermes süreçlerini sonlandırın (veya bilgisayarı yeniden başlatın), sonra Hermes'i tekrar açın.',
      checkAgain: 'Tekrar kontrol et',
      quit: 'Hermes'i çıkar',
      openLogs: 'Günlükleri aç',
      startAnyway: 'Yine de başlat…',
      confirmTitle: 'Güncelleme hâlâ Hermes'i tutarken başlatılsın mı?',
      confirmBody: "Kalıcı güncelleme süreci hâlâ Hermes dosyalarını değiştirebilir. Şimdi başlatmak, güncellemeyi tekrar çalıştırmaya kadar çalışmayabilir, yarım güncellenmiş bir kurulum yükleyebilir. Hermes bu seçimi günlüğüne kaydeder ve güncelleme işaretini bırakır.",
      confirmKeepWaiting: 'Beklemeye devam et',
      confirmStart: 'Yine de başlat',
      startAnywayRefused: 'Hermes başlamadan önce kurulumu tutan şey değişti. Bunu gözden geçirip tekrar deneyin.'
    },
    crashNotice: {
      rendererTitle: 'Hermes penceresini yeniden yükledi',
      rendererMessage: reason =>
        `Pencere beklenmedik şekilde durdurdu (Chromium bildirimi: ${reason}) ve Hermes onu yeniden yükledi. O zamana kadar kaydedilen sohbetler korunur.`,
      killedHint: '"killed" pencerenin dışında bir şeyin onu bittiğini anlamına gelir — genellikle sistemle belleği geri alma, ama başka bir program da olabilir.',
      uncleanTitle: "Hermes son seferde normal şekilde kapanmadı",
      uncleanMessage: 'Hermes son seferde normal kapatmadan durdu — ör. çökme, zor kapatma, sistem bellek yetersizken bitirmesi veya bilgisayarın kapanması. O zamana kadar kaydedilen sohbetler korunur; hâlâ devam eden bir yanıt eksik olabilir.',
      nextSteps: 'Bu tekrar olursa, günlükleri aç veya bir terminalde `hermes debug share --local` çalıştırın. Raporu gözden geçirin ve destekle paylaşmadan önce özel detayları kaldırın. Bu bildirim hiçbir şey gönderir.',
      openLogs: 'Günlükleri aç',
      getHelp: 'Yardım al'
    }
  },

  openInThisPanel: 'Bu panelde aç',
}
