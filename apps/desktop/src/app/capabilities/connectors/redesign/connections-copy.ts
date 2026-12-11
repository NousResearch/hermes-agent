import { isBundledLocale, useI18n } from '@/i18n'
import type { BundledLocale } from '@/i18n/types'

import { ar, ja, ru, zh, zhHant } from './connections-copy-intl'
import { de, es, fr } from './connections-copy-latin'
import type { ToolFacet } from './filter-logic'
import type { ConnectionCategoryId, ConnectionSubgroupId } from './taxonomy'

export type ConnectionBadge = ToolFacet | 'off'

/**
 * The redesigned Connections surface's own words (Figma `1511:10722`).
 *
 * Nothing here reuses the classic connector vocabulary: the page speaks about
 * apps, tools, connections and accounts, never about the old surface's terms.
 */
export interface ConnectionsCopy {
  badges: Record<ConnectionBadge, string>
  bulk: {
    someOn: string
    turnAllOff: string
    turnAllOn: string
    undo: string
  }
  card: {
    add: string
    connect: string
    connected: string
    disconnect: string
    manage: string
    menu: string
    notConnected: string
    reconnect: string
    refreshTools: string
    remove: string
    rename: string
    toolsOff: (count: number) => string
    toolsOn: (count: number) => string
    toolsSomeOn: (on: number, total: number) => string
    waiting: string
  }
  categories: Record<ConnectionCategoryId, { name: string; subtitle: string }>
  disconnect: {
    body: (name: string) => string
    cancel: string
    confirm: string
    title: (name: string) => string
  }
  errors: {
    connectBody: string
    connectTitle: (name: string) => string
    dismiss: string
    loadBody: string
    loadTitle: string
    tryAgain: string
  }
  facetTooltips: Record<ToolFacet, string>
  filters: {
    activeFilters: (count: number) => string
    addMcpServer: string
    all: string
    allCategories: string
    apply: string
    backToConnections: string
    button: string
    categories: string
    categoryChipLabel: string
    chooseOne: string
    clear: string
    close: string
    findCategory: string
    noResultsBody: string
    noResultsQuery: (query: string) => string
    noResultsTitle: string
    resultCount: (count: number) => string
    searchCategory: (name: string) => string
    selectedCount: (count: number) => string
    showConnections: (count: number) => string
    status: string
    statusAny: string
    statusChipLabel: string
    statusConnected: string
    statusNotConnected: string
    title: string
  }
  page: { appsTab: string; subtitle: string; title: string }
  /** A model provider's app (ChatGPT): signing in adds its models to the model picker. */
  provider: {
    account: (name: string) => string
    chooseMainModel: string
    /** A provider app's one-line row description, by Connections slug. */
    descriptions: Readonly<Record<string, string>>
    disconnectBody: (name: string) => string
    models: string
    modelsBody: (name: string) => string
  }
  removeAccount: {
    body: (name: string) => string
    cancel: string
    confirm: string
    title: string
  }
  search: { clear: string; placeholder: string }
  sections: {
    connected: string
    other: string
    seeAll: (count: number) => string
    shownAbove: string
    suggested: string
  }
  sheet: {
    account: string
    accounts: string
    addAnAccount: string
    addAnotherAccount: string
    availableLocalSubtitle: string
    availableLocalTitle: string
    availableSubtitle: string
    availableToAgents: string
    cancelConnection: string
    changeAfterConnect: string
    close: string
    connected: string
    connectedOn: (date: string) => string
    disconnectFailed: (app: string) => string
    facetDescriptions: Record<ToolFacet, string>
    finishSignIn: string
    finishSignInBody: (app: string) => string
    notConnected: string
    permissionsTooltip: (app: string) => string
    previewAll: (count: number) => string
    removeAccountBody: (app: string) => string
    removeAccountTitle: (alias: string) => string
    removeFailed: (alias: string) => string
    removedSuccess: (alias: string) => string
    renamePlaceholder: string
    reopenSignIn: string
    reviewAll: (count: number) => string
    reviewTools: string
    signInBody: (app: string) => string
    signInWith: (app: string) => string
    startsOff: string
    startsOn: string
    toolPermissions: string
    tools: string
    toolsCount: (count: number) => string
    waiting: string
    waitingFor: (app: string) => string
  }
  subgroups: Record<ConnectionSubgroupId, string>
  toast: {
    connected: (name: string) => string
    disconnected: (name: string) => string
    removed: (name: string) => string
    renamed: (name: string) => string
    toolsOff: (count: number) => string
    toolsOn: (count: number) => string
  }
  toolFilters: {
    all: string
    apply: string
    areas: string
    behavior: string
    clear: string
    close: string
    status: string
    title: string
    uncategorised: string
  }
  tools: {
    allAreas: string
    areaChipLabel: string
    emptyBody: string
    emptyTitle: string
    errorBody: string
    errorTitle: string
    filter: string
    findArea: string
    loading: string
    lockedByOrg: string
    noResultsBody: string
    noResultsTitle: string
    off: string
    on: string
    pageSummary: (on: number, total: number, app: string) => string
    pageTitle: (app: string) => string
    permissionChipLabel: string
    searchAppTools: (app: string) => string
    searchPlaceholder: string
    showTools: (count: number) => string
    subtitle: (name: string) => string
    summary: (on: number, total: number) => string
    title: string
    toolNamePrefix: string
    whatItDoes: string
    whatItDoesHint: string
  }
}

export const en: ConnectionsCopy = {
  badges: { destructive: 'Destructive', off: 'Off', read: 'Read', write: 'Write' },
  bulk: {
    someOn: 'Some on',
    turnAllOff: 'Turn all off',
    turnAllOn: 'Turn all on',
    undo: 'Undo'
  },
  card: {
    add: 'Add',
    connect: 'Connect',
    connected: 'Connected',
    disconnect: 'Disconnect',
    manage: 'Manage',
    menu: 'More options',
    notConnected: 'Not connected',
    reconnect: 'Reconnect',
    refreshTools: 'Refresh tool list',
    remove: 'Remove',
    rename: 'Rename',
    toolsOff: count => `${count} ${count === 1 ? 'tool' : 'tools'} off`,
    toolsOn: count => `${count} ${count === 1 ? 'tool' : 'tools'} on`,
    toolsSomeOn: (on, total) => `${on} of ${total} tools on`,
    waiting: 'Waiting for sign-in'
  },
  categories: {
    google: {
      name: 'Google',
      subtitle: 'Gmail, Calendar, Drive and the rest of your Google account.'
    },
    'model-providers': {
      name: 'Model providers',
      subtitle: 'Sign in to an AI subscription and use its models in Hermes.'
    },
    'customers-growth': {
      name: 'Customers & growth',
      subtitle: 'Marketing, sales and support.'
    },
    'data-analytics': {
      name: 'Data & analytics',
      subtitle: 'Understand your product and your data.'
    },
    'design-content': {
      name: 'Design & content',
      subtitle: 'Create, design and publish.'
    },
    engineering: {
      name: 'Engineering',
      subtitle: 'Build, host and monitor.'
    },
    money: {
      name: 'Money',
      subtitle: 'Payments, banking and investments.'
    },
    reference: {
      name: 'Reference',
      subtitle: 'Look things up without leaving the chat.'
    },
    'travel-fitness': {
      name: 'Travel & fitness',
      subtitle: 'Plan trips and track your training.'
    },
    'work-productivity': {
      name: 'Work & productivity',
      subtitle: 'Docs, projects, meetings and the apps your team lives in.'
    }
  },
  disconnect: {
    body: name => `Every agent loses access to ${name}. You can connect again anytime.`,
    cancel: 'Cancel',
    confirm: 'Disconnect',
    title: name => `Disconnect ${name}?`
  },
  errors: {
    connectBody: 'Check that you finished signing in, then try again.',
    connectTitle: name => `Could not connect ${name}`,
    dismiss: 'Dismiss',
    loadBody: 'Your apps could not be checked. Anything loaded before is still here.',
    loadTitle: 'Connections could not load',
    tryAgain: 'Try again'
  },
  facetTooltips: {
    destructive: 'Destructive: can delete data or undo work.',
    read: 'Read: can look at your data but cannot change it.',
    write: 'Write: can create and change data.'
  },
  filters: {
    activeFilters: count => `${count} ${count === 1 ? 'filter' : 'filters'}`,
    addMcpServer: 'Add MCP server',
    all: 'All',
    allCategories: 'All categories',
    apply: 'Show results',
    backToConnections: 'Connections',
    button: 'Filters',
    categories: 'Categories',
    categoryChipLabel: 'Category',
    chooseOne: 'Choose one',
    clear: 'Clear all',
    close: 'Close',
    findCategory: 'Find a category',
    noResultsBody: 'Nothing matches these filters. Clear them to see every app.',
    noResultsQuery: query => `Nothing matches “${query}”. Try another search or clear your filters.`,
    noResultsTitle: 'No connections match',
    resultCount: count => `${count} ${count === 1 ? 'connection' : 'connections'}`,
    searchCategory: name => `Search ${name}`,
    selectedCount: count => `${count} selected`,
    showConnections: count => `Show ${count} connections`,
    status: 'Status',
    statusAny: 'All',
    statusChipLabel: 'Status',
    statusConnected: 'Connected',
    statusNotConnected: 'Not connected',
    title: 'Filters'
  },
  page: {
    appsTab: 'Apps',
    subtitle: 'Connect the apps you already use. Connections follow your account; choose which agents use each one in Agent settings.',
    title: 'Connections'
  },
  provider: {
    account: name => `${name} account`,
    chooseMainModel: 'Choose main model',
    descriptions: { chatgpt: 'Use the models in your ChatGPT Plus or Pro plan' },
    disconnectBody: name =>
      `This signs out every ${name} account saved for this agent on this machine, and its models leave the model picker. Agents that share this agent's ${name} login lose it too. You can connect again anytime.`,
    models: 'Models',
    modelsBody: name => `${name} models are in the model picker. Pick one for any chat, or make one your main model.`
  },
  removeAccount: {
    body: name => `${name} will be removed from this connection. The app stays connected with your other accounts.`,
    cancel: 'Cancel',
    confirm: 'Remove',
    title: 'Remove this account?'
  },
  search: { clear: 'Clear search', placeholder: 'Search for apps and keywords' },
  sections: {
    connected: 'Connected',
    other: 'Other apps',
    seeAll: count => `See all ${count}`,
    shownAbove: 'Already listed above',
    suggested: 'Suggested for you'
  },
  sheet: {
    account: 'Account',
    accounts: 'Accounts',
    addAnAccount: '+ Add an account',
    addAnotherAccount: '+ Add another account',
    availableLocalSubtitle: "When off, this agent stops seeing the server's tools. It stays installed and configured.",
    availableLocalTitle: 'Available to this agent',
    availableSubtitle: "When off, agents signed into this account stop seeing the app's tools. The account stays connected.",
    availableToAgents: 'Available to agents',
    cancelConnection: 'Cancel connection',
    changeAfterConnect: 'You can change these after you connect.',
    close: 'Close',
    connected: 'Connected',
    connectedOn: date => `Connected ${date}`,
    disconnectFailed: app => `Couldn’t disconnect ${app}. Check your connection and `,
    facetDescriptions: {
      destructive: 'Permanent deletion',
      read: 'View only',
      write: 'Create and edit'
    },
    finishSignIn: 'Finish signing in',
    finishSignInBody: app => `Approve access on the ${app} page in your browser, then come back here.`,
    notConnected: 'Not connected',
    permissionsTooltip: app =>
      `${app} decides whether each tool is Read, Write, or Destructive. You choose which ones are on.`,
    previewAll: count => `Preview all ${count}`,
    removeAccountBody: app => `Agents can no longer use this ${app} account. Other accounts stay connected.`,
    removeAccountTitle: alias => `Remove “${alias}”?`,
    removeFailed: alias => `Couldn’t remove “${alias}”. Check your connection and `,
    removedSuccess: alias => `Removed “${alias}” successfully`,
    renamePlaceholder: 'Account name',
    reopenSignIn: 'Reopen sign-in page',
    reviewAll: count => `Review all ${count}`,
    reviewTools: 'Review all tools',
    signInBody: app => `Opens ${app} in your browser. Hermes never sees your password.`,
    signInWith: app => `Sign in with ${app}`,
    startsOff: 'Starts off',
    startsOn: 'Starts on',
    toolPermissions: 'Tool permissions',
    tools: 'Tools',
    toolsCount: count => `${count} tools`,
    waiting: 'Waiting for sign-in',
    waitingFor: app => `Waiting for ${app}…`
  },
  subgroups: {
    'google-workspace': 'Google Workspace',
    'ai-subscriptions': 'AI subscriptions',
    'ai-media-presentations': 'AI, media & presentations',
    'automation-ai-apis': 'Automation, AI & APIs',
    'bi-search-warehouses': 'BI, search & warehouses',
    'code-review-ci': 'Code review & CI',
    communication: 'Communication',
    'customer-support': 'Customer support',
    'design-whiteboards': 'Design & whiteboards',
    'docs-files': 'Docs & files',
    'docs-knowledge': 'Docs & knowledge',
    'hiring-people': 'Hiring & people',
    'hosting-databases': 'Hosting & databases',
    'marketing-seo': 'Marketing & SEO',
    'meetings-scheduling': 'Meetings & scheduling',
    'monitoring-incidents': 'Monitoring & incidents',
    'outdoors-fitness': 'Outdoors & fitness',
    'payments-commerce': 'Payments & commerce',
    'product-analytics': 'Product analytics',
    'projects-tasks': 'Projects & tasks',
    'sales-crm': 'Sales & CRM',
    'spend-investing-crypto': 'Spending, investing & crypto',
    travel: 'Travel',
    'websites-assets': 'Websites & assets'
  },
  toast: {
    connected: name => `${name} is connected.`,
    disconnected: name => `${name} is disconnected.`,
    removed: name => `${name} was removed.`,
    renamed: name => `Renamed to ${name}.`,
    toolsOff: count => `${count} ${count === 1 ? 'tool' : 'tools'} turned off.`,
    toolsOn: count => `${count} ${count === 1 ? 'tool' : 'tools'} turned on.`
  },
  toolFilters: {
    all: 'All',
    apply: 'Show results',
    areas: 'Areas',
    behavior: 'Behavior',
    clear: 'Clear all',
    close: 'Close',
    status: 'Status',
    title: 'Filter tools',
    uncategorised: 'Uncategorised'
  },
  tools: {
    allAreas: 'All areas',
    areaChipLabel: 'Area',
    emptyBody: 'This app has not shared any tools.',
    emptyTitle: 'No tools yet',
    errorBody: 'The tool list could not be read. Try again.',
    errorTitle: 'Tools could not load',
    filter: 'Filters',
    findArea: 'Find an area',
    loading: 'Loading tools',
    lockedByOrg: 'Turned off by your organisation',
    noResultsBody: 'Nothing matches this search or these filters.',
    noResultsTitle: 'No tools match',
    off: 'Off',
    on: 'On',
    pageSummary: (on, total, app) =>
      `${on} of ${total} tools on. Changes apply to every agent that uses ${app}.`,
    pageTitle: app => `${app} Tools`,
    permissionChipLabel: 'Permission',
    searchAppTools: app => `Search ${app} tools`,
    searchPlaceholder: 'Search tools',
    showTools: count => `Show ${count} tools`,
    subtitle: name => `Choose what ${name} can do.`,
    summary: (on, total) => `${on} of ${total} on`,
    title: 'All tools',
    toolNamePrefix: 'Tool name:',
    whatItDoes: 'What it does',
    whatItDoesHint: 'Choose one or more. All clears other choices.'
  }
}

const COPY: Record<BundledLocale, ConnectionsCopy> = {
  ar,
  de,
  en,
  es,
  fr,
  ja,
  ru,
  zh,
  'zh-hant': zhHant
}

/** Figma names the locale `zhHant`; the i18n catalog spells it `zh-hant`. */
function bundledLocaleOf(locale: string): BundledLocale {
  const normalized = locale.toLowerCase()

  if (isBundledLocale(normalized)) {
    return normalized
  }

  return normalized === 'zhhant' || normalized === 'zh_hant' ? 'zh-hant' : 'en'
}

const tr: ConnectionsCopy = {
  badges: { destructive: 'Silme', off: 'Kapalı', read: 'Okuma', write: 'Yazma' },
  bulk: { someOn: 'Bazıları açık', turnAllOff: 'Tümünü kapat', turnAllOn: 'Tümünü aç', undo: 'Geri al' },
  card: {
    add: 'Ekle',
    connect: 'Bağlan',
    connected: 'Bağlı',
    disconnect: 'Bağlantıyı kes',
    manage: 'Yönet',
    menu: 'Diğer seçenekler',
    notConnected: 'Bağlı değil',
    reconnect: 'Yeniden bağlan',
    refreshTools: 'Araç listesini yenile',
    remove: 'Kaldır',
    rename: 'Yeniden adlandır',
    toolsOff: count => `${count} araç kapalı`,
    toolsOn: count => `${count} araç açık`,
    toolsSomeOn: (on, total) => `${total} araçtan ${on} tanesi açık`,
    waiting: 'Oturum açma bekleniyor'
  },
  categories: {
    google: { name: 'Google', subtitle: 'Gmail, Takvim, Drive ve Google hesabınızın geri kalanı.' },
    'model-providers': {
      name: 'Model sağlayıcıları',
      subtitle: 'Bir yapay zekâ aboneliğinde oturum açın ve modellerini Hermes’te kullanın.'
    },
    'customers-growth': { name: 'Müşteriler ve büyüme', subtitle: 'Pazarlama, satış ve destek.' },
    'data-analytics': { name: 'Veri ve analiz', subtitle: 'Ürününüzü ve verilerinizi anlayın.' },
    'design-content': { name: 'Tasarım ve içerik', subtitle: 'Oluşturun, tasarlayın ve yayımlayın.' },
    engineering: { name: 'Mühendislik', subtitle: 'Geliştirin, barındırın ve izleyin.' },
    money: { name: 'Para', subtitle: 'Ödemeler, bankacılık ve yatırımlar.' },
    reference: { name: 'Başvuru', subtitle: 'Sohbetten ayrılmadan bilgilere bakın.' },
    'travel-fitness': { name: 'Seyahat ve fitness', subtitle: 'Seyahatlerinizi planlayın ve antrenmanınızı izleyin.' },
    'work-productivity': { name: 'İş ve verimlilik', subtitle: 'Belgeler, projeler, toplantılar ve ekibinizin kullandığı uygulamalar.' }
  },
  disconnect: {
    body: name => `Her ajan ${name} erişimini kaybeder. İstediğiniz zaman yeniden bağlanabilirsiniz.`,
    cancel: 'Vazgeç',
    confirm: 'Bağlantıyı kes',
    title: name => `${name} bağlantısı kesilsin mi?`
  },
  errors: {
    connectBody: 'Oturum açmayı tamamladığınızı denetleyin, sonra yeniden deneyin.',
    connectTitle: name => `${name} bağlanamadı`,
    dismiss: 'Kapat',
    loadBody: 'Uygulamalarınız denetlenemedi. Daha önce yüklenenler hâlâ burada.',
    loadTitle: 'Bağlantılar yüklenemedi',
    tryAgain: 'Yeniden dene'
  },
  facetTooltips: {
    destructive: 'Silme: verileri silebilir veya yapılan işi geri alabilir.',
    read: 'Okuma: verilerinize bakabilir ama değiştiremez.',
    write: 'Yazma: veri oluşturabilir ve değiştirebilir.'
  },
  filters: {
    activeFilters: count => `${count} filtre`,
    addMcpServer: 'MCP sunucusu ekle',
    all: 'Tümü',
    allCategories: 'Tüm kategoriler',
    apply: 'Sonuçları göster',
    backToConnections: 'Bağlantılar',
    button: 'Filtreler',
    categories: 'Kategoriler',
    categoryChipLabel: 'Kategori',
    chooseOne: 'Birini seçin',
    clear: 'Tümünü temizle',
    close: 'Kapat',
    findCategory: 'Kategori bulun',
    noResultsBody: 'Bu filtrelerle hiçbir şey eşleşmiyor. Tüm uygulamaları görmek için filtreleri temizleyin.',
    noResultsQuery: query => `“${query}” ile hiçbir şey eşleşmiyor. Başka bir arama deneyin veya filtrelerinizi temizleyin.`,
    noResultsTitle: 'Eşleşen bağlantı yok',
    resultCount: count => `${count} bağlantı`,
    searchCategory: name => `${name} içinde ara`,
    selectedCount: count => `${count} seçili`,
    showConnections: count => `${count} bağlantıyı göster`,
    status: 'Durum',
    statusAny: 'Tümü',
    statusChipLabel: 'Durum',
    statusConnected: 'Bağlı',
    statusNotConnected: 'Bağlı değil',
    title: 'Filtreler'
  },
  page: {
    appsTab: 'Uygulamalar',
    subtitle: 'Zaten kullandığınız uygulamaları bağlayın. Bağlantılar hesabınızı izler; her birini hangi ajanların kullanacağını Ajan ayarlarından seçin.',
    title: 'Bağlantılar'
  },
  provider: {
    account: name => `${name} hesabı`,
    chooseMainModel: 'Ana modeli seç',
    descriptions: { chatgpt: 'ChatGPT Plus veya Pro planınızdaki modelleri kullanın' },
    disconnectBody: name =>
      `Bu işlem, bu ajan için bu bilgisayarda kayıtlı bütün ${name} hesaplarının oturumunu kapatır ve modelleri model seçiciden çıkar. Bu ajanın ${name} oturumunu paylaşan ajanlar da oturumu kaybeder. İstediğiniz zaman yeniden bağlanabilirsiniz.`,
    models: 'Modeller',
    modelsBody: name =>
      `${name} modelleri model seçicide. Herhangi bir sohbet için birini seçin ya da birini ana modeliniz yapın.`
  },
  removeAccount: {
    body: name => `${name} bu bağlantıdan kaldırılacak. Uygulama diğer hesaplarınızla bağlı kalır.`,
    cancel: 'Vazgeç',
    confirm: 'Kaldır',
    title: 'Bu hesap kaldırılsın mı?'
  },
  search: { clear: 'Aramayı temizle', placeholder: 'Uygulama ve anahtar sözcük arayın' },
  sections: {
    connected: 'Bağlı',
    other: 'Diğer uygulamalar',
    seeAll: count => `${count} uygulamanın tümünü gör`,
    shownAbove: 'Yukarıda zaten listeleniyor',
    suggested: 'Sizin için önerilenler'
  },
  sheet: {
    account: 'Hesap',
    accounts: 'Hesaplar',
    addAnAccount: '+ Hesap ekle',
    addAnotherAccount: '+ Başka hesap ekle',
    availableLocalSubtitle: 'Kapalıyken bu ajan sunucunun araçlarını görmez. Yüklü ve yapılandırılmış kalır.',
    availableLocalTitle: 'Bu ajana açık',
    availableSubtitle: 'Kapalıyken bu hesaba oturum açan ajanlar uygulamanın araçlarını görmez. Hesap bağlı kalır.',
    availableToAgents: 'Ajanlara açık',
    cancelConnection: 'Bağlantıyı iptal et',
    changeAfterConnect: 'Bunları bağlandıktan sonra değiştirebilirsiniz.',
    close: 'Kapat',
    connected: 'Bağlı',
    connectedOn: date => `${date} tarihinde bağlandı`,
    disconnectFailed: app => `${app} bağlantısı kesilemedi. Bağlantınızı denetleyin ve `,
    facetDescriptions: { destructive: 'Kalıcı silme', read: 'Yalnızca görüntüleme', write: 'Oluşturma ve düzenleme' },
    finishSignIn: 'Oturum açmayı tamamla',
    finishSignInBody: app => `Tarayıcınızda ${app} sayfasında erişimi onaylayın, sonra buraya dönün.`,
    notConnected: 'Bağlı değil',
    permissionsTooltip: app =>
      `${app}, her aracın okuma, yazma ya da silme aracı olup olmadığına karar verir. Hangilerinin açık olacağını siz seçersiniz.`,
    previewAll: count => `${count} aracın tümünü önizle`,
    removeAccountBody: app => `Ajanlar artık bu ${app} hesabını kullanamaz. Diğer hesaplar bağlı kalır.`,
    removeAccountTitle: alias => `“${alias}” kaldırılsın mı?`,
    removeFailed: alias => `“${alias}” kaldırılamadı. Bağlantınızı denetleyin ve `,
    removedSuccess: alias => `“${alias}” başarıyla kaldırıldı`,
    renamePlaceholder: 'Hesap adı',
    reopenSignIn: 'Oturum açma sayfasını yeniden aç',
    reviewAll: count => `${count} aracın tümünü gözden geçir`,
    reviewTools: 'Tüm araçları gözden geçir',
    signInBody: app => `${app} uygulamasını tarayıcınızda açar. Hermes parolanızı asla görmez.`,
    signInWith: app => `${app} ile oturum aç`,
    startsOff: 'Kapalı başlar',
    startsOn: 'Açık başlar',
    toolPermissions: 'Araç izinleri',
    tools: 'Araçlar',
    toolsCount: count => `${count} araç`,
    waiting: 'Oturum açma bekleniyor',
    waitingFor: app => `${app} bekleniyor…`
  },
  subgroups: {
    'ai-media-presentations': 'Yapay zekâ, medya ve sunumlar',
    'ai-subscriptions': 'Yapay zekâ abonelikleri',
    'google-workspace': 'Google Workspace',
    'automation-ai-apis': 'Otomasyon, yapay zekâ ve API’ler',
    'bi-search-warehouses': 'BI, arama ve veri depoları',
    'code-review-ci': 'Kod gözden geçirme ve CI',
    communication: 'İletişim',
    'customer-support': 'Müşteri desteği',
    'design-whiteboards': 'Tasarım ve beyaz tahtalar',
    'docs-files': 'Belgeler ve dosyalar',
    'docs-knowledge': 'Belgeler ve bilgi',
    'hiring-people': 'İşe alım ve kişiler',
    'hosting-databases': 'Barındırma ve veritabanları',
    'marketing-seo': 'Pazarlama ve SEO',
    'meetings-scheduling': 'Toplantılar ve zamanlama',
    'monitoring-incidents': 'İzleme ve olaylar',
    'outdoors-fitness': 'Açık hava ve fitness',
    'payments-commerce': 'Ödemeler ve ticaret',
    'product-analytics': 'Ürün analizi',
    'projects-tasks': 'Projeler ve görevler',
    'sales-crm': 'Satış ve CRM',
    'spend-investing-crypto': 'Harcama, yatırım ve kripto',
    travel: 'Seyahat',
    'websites-assets': 'Web siteleri ve varlıklar'
  },
  toast: {
    connected: name => `${name} bağlandı.`,
    disconnected: name => `${name} bağlantısı kesildi.`,
    removed: name => `${name} kaldırıldı.`,
    renamed: name => `${name} olarak yeniden adlandırıldı.`,
    toolsOff: count => `${count} araç kapatıldı.`,
    toolsOn: count => `${count} araç açıldı.`
  },
  toolFilters: {
    all: 'Tümü',
    apply: 'Sonuçları göster',
    areas: 'Alanlar',
    behavior: 'Davranış',
    clear: 'Tümünü temizle',
    close: 'Kapat',
    status: 'Durum',
    title: 'Araçları filtrele',
    uncategorised: 'Kategorisiz'
  },
  tools: {
    allAreas: 'Tüm alanlar',
    areaChipLabel: 'Alan',
    emptyBody: 'Bu uygulama hiç araç paylaşmadı.',
    emptyTitle: 'Henüz araç yok',
    errorBody: 'Araç listesi okunamadı. Yeniden deneyin.',
    errorTitle: 'Araçlar yüklenemedi',
    filter: 'Filtreler',
    findArea: 'Alan bulun',
    loading: 'Araçlar yükleniyor',
    lockedByOrg: 'Kuruluşunuz tarafından kapatıldı',
    noResultsBody: 'Bu arama veya filtrelerle hiçbir şey eşleşmiyor.',
    noResultsTitle: 'Eşleşen araç yok',
    off: 'Kapalı',
    on: 'Açık',
    pageSummary: (on, total, app) =>
      `${total} araçtan ${on} tanesi açık. Değişiklikler ${app} kullanan her ajan için geçerlidir.`,
    pageTitle: app => `${app} Araçları`,
    permissionChipLabel: 'İzin',
    searchAppTools: app => `${app} araçlarında ara`,
    searchPlaceholder: 'Araç ara',
    showTools: count => `${count} aracı göster`,
    subtitle: name => `${name} ne yapabilir seçin.`,
    summary: (on, total) => `${total} araçtan ${on} tanesi açık`,
    title: 'Tüm araçlar',
    toolNamePrefix: 'Araç adı:',
    whatItDoes: 'Ne yapar',
    whatItDoesHint: 'Bir veya daha fazlasını seçin. Tümü, diğer seçimleri temizler.'
  }
}

export function connectionsCopy(locale: string): ConnectionsCopy {
  if (locale === 'tr') {
    return tr
  }
  return COPY[bundledLocaleOf(locale)]
}

export function useConnectionsCopy(): ConnectionsCopy {
  return connectionsCopy(useI18n().locale)
}
