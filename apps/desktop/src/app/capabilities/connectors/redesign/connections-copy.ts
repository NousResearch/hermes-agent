import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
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
    /** The accounts an app-level disconnect signs out, by name. */
    accounts: (names: string) => string
    body: (name: string) => string
    cancel: string
    /** The accounts changed under an open confirmation: it shows the new set and asks again. */
    changed: string
    chooseOne: string
    /** The accounts are still loading; nothing can be confirmed yet. */
    loading: string
    /** A connected app whose account list could not be read: nothing was disconnected. */
    unavailable: (app: string) => string
    confirm: string
    /** What disconnecting leaves behind: nothing in Hermes is deleted, and the app's own grant list. */
    keeps: (name: string) => string
    title: (name: string) => string
  }
  /** The Apps page with no rows and no filter set. */
  empty: {
    addBody: string
    offlineBody: string
    offlineTitle: string
    signIn: string
    signedOutBody: string
    signedOutTitle: string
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
  page: { appsTab: string; emptyTitle: string; subtitle: string; title: string }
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
    /** An account name several accounts share, numbered in list order. */
    numberedAccount: (name: string, n: number) => string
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
    accounts: names => `Accounts that stop working: ${names}.`,
    body: name => `Every agent loses access to ${name}. You can connect again anytime.`,
    cancel: 'Cancel',
    chooseOne: 'Remove one account instead',
    changed: 'The accounts changed since you opened this. Check the list, then confirm again.',
    loading: 'Loading the accounts this disconnect signs out…',
    unavailable: app => `Couldn’t load the ${app} accounts, so nothing was disconnected.`,
    confirm: 'Disconnect',
    keeps: name =>
      `Disconnecting deletes nothing in Hermes: chats and files that already used ${name} stay until you delete them. To make sure ${name} no longer lists Hermes, check the security settings of your ${name} account.`,
    title: name => `Disconnect ${name}?`
  },
  empty: {
    addBody: 'You can still add an MCP server of your own.',
    offlineBody: 'Your apps could not be checked. Try again when you are back online.',
    offlineTitle: 'Hermes is offline',
    signIn: 'Sign in',
    signedOutBody: 'Managed apps come with your Nous account. You can add an MCP server without signing in.',
    signedOutTitle: 'Sign in to see your apps'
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
    emptyTitle: 'No apps available yet',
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
    availableSubtitle: "When off, this agent stops seeing and using the app's tools. The account stays connected and other agents keep it.",
    availableToAgents: 'Available to this agent',
    cancelConnection: 'Cancel connection',
    changeAfterConnect: 'You can change these after you connect.',
    close: 'Close',
    connected: 'Connected',
    connectedOn: date => `Connected ${date}`,
    numberedAccount: (name, n) => `${name} (${n})`,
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
    toolsCount: count => `${count} ${count === 1 ? 'tool' : 'tools'}`,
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
      `${on} of ${total} ${total === 1 ? 'tool' : 'tools'} on. Changes apply to every agent that uses ${app}.`,
    pageTitle: app => `${app} Tools`,
    permissionChipLabel: 'Permission',
    searchAppTools: app => `Search ${app} tools`,
    searchPlaceholder: 'Search tools',
    showTools: count => `Show ${count} ${count === 1 ? 'tool' : 'tools'}`,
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
  cs: {
    badges: { destructive: 'Destruktivní', off: 'Vypnuto', read: 'Čtení', write: 'Zápis' },
    bulk: { someOn: 'Některé zapnuté', turnAllOff: 'Vypnout vše', turnAllOn: 'Zapnout vše', undo: 'Zpět' },
    card: {
      add: 'Přidat',
      connect: 'Připojit',
      connected: 'Připojeno',
      disconnect: 'Odpojit',
      manage: 'Spravovat',
      menu: 'Další možnosti',
      notConnected: 'Nepřipojeno',
      reconnect: 'Připojit znovu',
      refreshTools: 'Obnovit seznam nástrojů',
      remove: 'Odebrat',
      rename: 'Přejmenovat',
      toolsOff: count => `${count} nástrojů vypnuto`,
      toolsOn: count => `${count} nástrojů zapnuto`,
      toolsSomeOn: (on, total) => `${on} z ${total} nástrojů zapnuto`,
      waiting: 'Čekání na přihlášení'
    },
    categories: {
      google: { name: 'Google', subtitle: 'Gmail, Kalendář, Disk a zbytek vašeho účtu Google.' },
      'model-providers': {
        name: 'Poskytovatelé modelů',
        subtitle: 'Přihlaste se k předplatnému AI a používejte jeho modely v Hermes.'
      },
      'customers-growth': { name: 'Zákazníci a růst', subtitle: 'Marketing, prodej a podpora.' },
      'data-analytics': { name: 'Data a analytika', subtitle: 'Poznejte svůj produkt a svá data.' },
      'design-content': { name: 'Design a obsah', subtitle: 'Tvořte, navrhujte a publikujte.' },
      engineering: { name: 'Vývoj', subtitle: 'Sestavujte, hostujte a sledujte.' },
      money: { name: 'Peníze', subtitle: 'Platby, bankovnictví a investice.' },
      reference: { name: 'Reference', subtitle: 'Vyhledávejte informace, aniž byste opustili chat.' },
      'travel-fitness': { name: 'Cestování a fitness', subtitle: 'Plánujte cesty a sledujte svůj trénink.' },
      'work-productivity': {
        name: 'Práce a produktivita',
        subtitle: 'Dokumenty, projekty, schůzky a aplikace, v nichž váš tým žije.'
      }
    },
    disconnect: {
      accounts: names => `Účty, které přestanou fungovat: ${names}.`,
      body: name => `Každý agent ztratí přístup k ${name}. Připojit můžete kdykoli znovu.`,
      cancel: 'Zrušit',
      chooseOne: 'Místo toho odebrat jen jeden účet',
      changed: 'Účty se od otevření změnily. Zkontrolujte seznam a potvrďte znovu.',
      loading: 'Načítám účty, které toto odpojení odhlásí…',
      unavailable: app => `Účty ${app} se nepodařilo načíst, takže se nic neodpojilo.`,
      confirm: 'Odpojit',
      keeps: name =>
        `Odpojení v Hermesu nic nesmaže: chaty a soubory, které ${name} už používaly, zůstanou, dokud je nesmažete. Aby ${name} Hermese už neuváděl, zkontrolujte nastavení zabezpečení svého účtu ${name}.`,
      title: name => `Odpojit ${name}?`
    },
    errors: {
      connectBody: 'Zkontrolujte, že jste přihlášení dokončili, a zkuste to znovu.',
      connectTitle: name => `Nepodařilo se připojit ${name}`,
      dismiss: 'Zavřít',
      loadBody: 'Aplikace nešlo zkontrolovat. Co se načetlo dříve, je stále zde.',
      loadTitle: 'Připojení se nepodařilo načíst',
      tryAgain: 'Zkusit znovu'
    },
    facetTooltips: {
      destructive: 'Ničivé: může mazat data nebo rušit práci.',
      read: 'Čtení: může nahlížet do vašich dat, ale nemůže je měnit.',
      write: 'Zápis: může vytvářet a měnit data.'
    },
    filters: {
      activeFilters: count => `${count} filtrů`,
      addMcpServer: 'Přidat server MCP',
      all: 'Vše',
      allCategories: 'Všechny kategorie',
      apply: 'Zobrazit výsledky',
      backToConnections: 'Připojení',
      button: 'Filtry',
      categories: 'Kategorie',
      categoryChipLabel: 'Kategorie',
      chooseOne: 'Vyberte jednu',
      clear: 'Vymazat vše',
      close: 'Zavřít',
      findCategory: 'Najít kategorii',
      noResultsBody: 'Těmto filtrům nic neodpovídá. Vymažte je a uvidíte všechny aplikace.',
      noResultsQuery: query => `Výrazu „${query}“ nic neodpovídá. Zkuste jiné hledání nebo vymažte filtry.`,
      noResultsTitle: 'Žádné připojení neodpovídá',
      resultCount: count => `${count} připojení`,
      searchCategory: name => `Hledat v kategorii ${name}`,
      selectedCount: count => `Vybráno: ${count}`,
      showConnections: count => `Zobrazit ${count} připojení`,
      status: 'Stav',
      statusAny: 'Vše',
      statusChipLabel: 'Stav',
      statusConnected: 'Připojeno',
      statusNotConnected: 'Nepřipojeno',
      title: 'Filtry'
    },
    page: {
      appsTab: 'Aplikace',
      subtitle:
        'Připojte aplikace, které už používáte. Připojení sledují váš účet; kteří agenti je používají, zvolte v nastavení agenta.',
      title: 'Připojení'
    },
    provider: {
      account: name => `Účet ${name}`,
      chooseMainModel: 'Zvolit hlavní model',
      descriptions: { chatgpt: 'Používejte modely ze svého plánu ChatGPT Plus nebo Pro' },
      disconnectBody: name =>
        `Tímto odhlásíte všechny účty ${name} uložené pro tohoto agenta na tomto stroji a jeho modely zmizí z nabídky modelů. Agenti, kteří sdílejí přihlášení ${name} tohoto agenta, o ně přijdou také. Připojit můžete kdykoli znovu.`,
      models: 'Modely',
      modelsBody: name =>
        `V nabídce modelů je ${name} modelů. Vyberte jeden pro jakýkoli chat, nebo si jeden nastavte jako hlavní model.`
    },
    removeAccount: {
      body: name =>
        `Účet ${name} bude z tohoto připojení odebrán. Aplikace zůstane připojena přes vaše ostatní účty.`,
      cancel: 'Zrušit',
      confirm: 'Odebrat',
      title: 'Odebrat tento účet?'
    },
    search: { clear: 'Vymazat hledání', placeholder: 'Hledat aplikace a klíčová slova' },
    sections: {
      connected: 'Připojeno',
      other: 'Další aplikace',
      seeAll: count => `Zobrazit vše (${count})`,
      shownAbove: 'Již uvedeno výše',
      suggested: 'Doporučeno pro vás'
    },
    sheet: {
      account: 'Účet',
      accounts: 'Účty',
      addAnAccount: '+ Přidat účet',
      addAnotherAccount: '+ Přidat další účet',
      availableLocalSubtitle:
        'Když je vypnuto, tento agent přestane vidět nástroje serveru. Server zůstane nainstalovaný a nastavený.',
      availableLocalTitle: 'Dostupné pro tohoto agenta',
      availableSubtitle:
        'Když je vypnuto, agenti přihlášení k tomuto účtu přestanou vidět nástroje aplikace. Účet zůstane připojen.',
      availableToAgents: 'Dostupné pro agenty',
      cancelConnection: 'Zrušit připojení',
      changeAfterConnect: 'Toto můžete změnit po připojení.',
      close: 'Zavřít',
      connected: 'Připojeno',
      connectedOn: date => `Připojeno ${date}`,
      numberedAccount: (name, n) => `${name} (${n})`,
      disconnectFailed: app => `Nepodařilo se odpojit ${app}. Zkontrolujte připojení a `,
      facetDescriptions: { destructive: 'Trvalé smazání', read: 'Jen pro čtení', write: 'Vytváření a úpravy' },
      finishSignIn: 'Dokončit přihlášení',
      finishSignInBody: app => `Schvalte přístup na stránce ${app} v prohlížeči a vraťte se sem.`,
      notConnected: 'Nepřipojeno',
      permissionsTooltip: app =>
        `${app} určuje, zda je každý nástroj pro čtení, zápis, nebo ničivý. Vy volíte, které budou zapnuté.`,
      previewAll: count => `Náhled všech (${count})`,
      removeAccountBody: app => `Agenti už nemohou používat tento účet ${app}. Ostatní účty zůstanou připojené.`,
      removeAccountTitle: alias => `Odebrat „${alias}“?`,
      removeFailed: alias => `Nepodařilo se odebrat „${alias}“. Zkontrolujte připojení a `,
      removedSuccess: alias => `Úspěšně odebráno: „${alias}“`,
      renamePlaceholder: 'Název účtu',
      reopenSignIn: 'Znovu otevřít přihlašovací stránku',
      reviewAll: count => `Zkontrolovat vše (${count})`,
      reviewTools: 'Zkontrolovat všechny nástroje',
      signInBody: app => `Otevře ${app} ve vašem prohlížeči. Hermes nikdy nevidí vaše heslo.`,
      signInWith: app => `Přihlásit se přes ${app}`,
      startsOff: 'Výchozí: vypnuto',
      startsOn: 'Výchozí: zapnuto',
      toolPermissions: 'Oprávnění nástrojů',
      tools: 'Nástroje',
      toolsCount: count => `${count} nástrojů`,
      waiting: 'Čekání na přihlášení',
      waitingFor: app => `Čekání na ${app}…`
    },
    subgroups: {
      'google-workspace': 'Google Workspace',
      'ai-subscriptions': 'Předplatná AI',
      'ai-media-presentations': 'AI, média a prezentace',
      'automation-ai-apis': 'Automatizace, AI a API',
      'bi-search-warehouses': 'BI, vyhledávání a datové sklady',
      'code-review-ci': 'Revize kódu a CI',
      communication: 'Komunikace',
      'customer-support': 'Zákaznická podpora',
      'design-whiteboards': 'Design a tabule',
      'docs-files': 'Dokumenty a soubory',
      'docs-knowledge': 'Dokumenty a znalosti',
      'hiring-people': 'Nábor a lidé',
      'hosting-databases': 'Hosting a databáze',
      'marketing-seo': 'Marketing a SEO',
      'meetings-scheduling': 'Schůzky a plánování',
      'monitoring-incidents': 'Monitoring a incidenty',
      'outdoors-fitness': 'Outdoor a fitness',
      'payments-commerce': 'Platby a obchod',
      'product-analytics': 'Produktová analytika',
      'projects-tasks': 'Projekty a úkoly',
      'sales-crm': 'Prodej a CRM',
      'spend-investing-crypto': 'Výdaje, investice a krypto',
      travel: 'Cestování',
      'websites-assets': 'Weby a assety'
    },
    toast: {
      connected: name => `${name} je připojeno.`,
      disconnected: name => `${name} je odpojeno.`,
      removed: name => `${name} bylo odebráno.`,
      renamed: name => `Přejmenováno na ${name}.`,
      toolsOff: count => `${count} nástrojů vypnuto.`,
      toolsOn: count => `${count} nástrojů zapnuto.`
    },
    toolFilters: {
      all: 'Vše',
      apply: 'Zobrazit výsledky',
      areas: 'Oblasti',
      behavior: 'Chování',
      clear: 'Vymazat vše',
      close: 'Zavřít',
      status: 'Stav',
      title: 'Filtrovat nástroje',
      uncategorised: 'Nezařazené'
    },
    tools: {
      allAreas: 'Všechny oblasti',
      areaChipLabel: 'Oblast',
      emptyBody: 'Tato aplikace nesdílí žádné nástroje.',
      emptyTitle: 'Zatím žádné nástroje',
      errorBody: 'Seznam nástrojů se nepodařilo načíst. Zkuste to znovu.',
      errorTitle: 'Nástroje se nepodařilo načíst',
      filter: 'Filtry',
      findArea: 'Najít oblast',
      loading: 'Načítání nástrojů',
      lockedByOrg: 'Vypnuto vaší organizací',
      noResultsBody: 'Tomuto hledání ani těmto filtrům nic neodpovídá.',
      noResultsTitle: 'Žádný nástroj neodpovídá',
      off: 'Vypnuto',
      on: 'Zapnuto',
      pageSummary: (on, total, app) =>
        `Zapnuto ${on} z ${total} nástrojů. Změny platí pro každého agenta, který používá ${app}.`,
      pageTitle: app => `Nástroje ${app}`,
      permissionChipLabel: 'Oprávnění',
      searchAppTools: app => `Hledat v nástrojích ${app}`,
      searchPlaceholder: 'Hledat nástroje',
      showTools: count => `Zobrazit ${count} nástrojů`,
      subtitle: name => `Zvolte, co ${name} umí.`,
      summary: (on, total) => `Zapnuto ${on} z ${total}`,
      title: 'Všechny nástroje',
      toolNamePrefix: 'Název nástroje:',
      whatItDoes: 'Co dělá',
      whatItDoesHint: 'Vyberte jednu nebo více. Volba Vše vymaže ostatní volby.'
    }
  },
  en,
  es,
  fr,
  ja,
  ru,
  zh,
  'zh-hant': zhHant
}

/** Figma names the locale `zhHant`; the i18n catalog spells it `zh-hant`. Any other id passes
 *  through, so a language pack for it still reaches this page. */
function catalogLocaleOf(locale: string): string {
  const normalized = locale.toLowerCase()

  return normalized === 'zhhant' || normalized === 'zh_hant' ? 'zh-hant' : normalized
}

export const connectionsCopyResolver = redesignCopy('connections', COPY)

export function connectionsCopy(locale: string): ConnectionsCopy {
  return connectionsCopyResolver(catalogLocaleOf(locale))
}

export function useConnectionsCopy(): ConnectionsCopy {
  return connectionsCopy(useI18n().locale)
}
