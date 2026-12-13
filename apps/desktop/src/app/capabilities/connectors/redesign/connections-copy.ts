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

const pl: ConnectionsCopy = {
  badges: {
    destructive: 'Destrukcyjne',
    off: 'Wył.',
    read: 'Odczyt',
    write: 'Zapis'
  },
  bulk: {
    someOn: 'Część włączona',
    turnAllOff: 'Wyłącz wszystkie',
    turnAllOn: 'Włącz wszystkie',
    undo: 'Cofnij'
  },
  card: {
    add: 'Dodaj',
    connect: 'Połącz',
    connected: 'Połączono',
    disconnect: 'Odłącz',
    manage: 'Zarządzaj',
    menu: 'Więcej opcji',
    notConnected: 'Nie połączono',
    reconnect: 'Połącz ponownie',
    refreshTools: 'Odśwież listę narzędzi',
    remove: 'Usuń',
    rename: 'Zmień nazwę',
    toolsOff: count => `Narzędzia wyłączone: ${count}`,
    toolsOn: count => `Narzędzia włączone: ${count}`,
    toolsSomeOn: (on, total) => `Narzędzia włączone: ${on} z ${total}`,
    waiting: 'Oczekiwanie na logowanie'
  },
  categories: {
    google: {
      name: 'Google',
      subtitle: 'Gmail, Kalendarz, Dysk i reszta Twojego konta Google.'
    },
    'model-providers': {
      name: 'Dostawcy modeli',
      subtitle: 'Zaloguj się do subskrypcji AI i używaj jej modeli w Hermesie.'
    },
    'customers-growth': {
      name: 'Klienci i rozwój',
      subtitle: 'Marketing, sprzedaż i wsparcie.'
    },
    'data-analytics': {
      name: 'Dane i analityka',
      subtitle: 'Zrozum swój produkt i swoje dane.'
    },
    'design-content': {
      name: 'Design i treści',
      subtitle: 'Twórz, projektuj i publikuj.'
    },
    engineering: {
      name: 'Inżynieria',
      subtitle: 'Buduj, hostuj i monitoruj.'
    },
    money: {
      name: 'Finanse',
      subtitle: 'Płatności, bankowość i inwestycje.'
    },
    reference: {
      name: 'Informacje',
      subtitle: 'Sprawdzaj informacje bez wychodzenia z czatu.'
    },
    'travel-fitness': {
      name: 'Podróże i fitness',
      subtitle: 'Planuj podróże i śledź swoje treningi.'
    },
    'work-productivity': {
      name: 'Praca i produktywność',
      subtitle: 'Dokumenty, projekty, spotkania i aplikacje, w których żyje Twój zespół.'
    }
  },
  disconnect: {
    body: name => `Każdy agent traci dostęp do ${name}. Możesz połączyć ponownie w każdej chwili.`,
    cancel: 'Anuluj',
    confirm: 'Odłącz',
    title: name => `Odłączyć ${name}?`
  },
  errors: {
    connectBody: 'Sprawdź, czy logowanie zostało ukończone, i spróbuj ponownie.',
    connectTitle: name => `Nie udało się połączyć: ${name}`,
    dismiss: 'Zamknij',
    loadBody: 'Nie udało się sprawdzić aplikacji. Wszystko wcześniej wczytane nadal tu jest.',
    loadTitle: 'Nie udało się wczytać połączeń',
    tryAgain: 'Spróbuj ponownie'
  },
  facetTooltips: {
    destructive: 'Destrukcyjne: może usuwać dane lub cofać pracę.',
    read: 'Odczyt: może przeglądać dane, ale nie może ich zmieniać.',
    write: 'Zapis: może tworzyć i zmieniać dane.'
  },
  filters: {
    activeFilters: count => `Filtry: ${count}`,
    addMcpServer: 'Dodaj serwer MCP',
    all: 'Wszystkie',
    allCategories: 'Wszystkie kategorie',
    apply: 'Pokaż wyniki',
    backToConnections: 'Połączenia',
    button: 'Filtry',
    categories: 'Kategorie',
    categoryChipLabel: 'Kategoria',
    chooseOne: 'Wybierz jedną',
    clear: 'Wyczyść wszystko',
    close: 'Zamknij',
    findCategory: 'Znajdź kategorię',
    noResultsBody: 'Nic nie pasuje do tych filtrów. Wyczyść je, aby zobaczyć wszystkie aplikacje.',
    noResultsQuery: query => `Nic nie pasuje do „${query}”. Spróbuj innego wyszukiwania lub wyczyść filtry.`,
    noResultsTitle: 'Brak pasujących połączeń',
    resultCount: count => `Połączenia: ${count}`,
    searchCategory: name => `Szukaj: ${name}`,
    selectedCount: count => `Wybrane: ${count}`,
    showConnections: count => `Pokaż połączenia (${count})`,
    status: 'Status',
    statusAny: 'Wszystkie',
    statusChipLabel: 'Status',
    statusConnected: 'Połączono',
    statusNotConnected: 'Nie połączono',
    title: 'Filtry'
  },
  page: {
    appsTab: 'Aplikacje',
    subtitle:
      'Podłącz aplikacje, których już używasz. Połączenia są przypisane do Twojego konta — wybierz w ustawieniach agenta, które agenty mają używać każdego z nich.',
    title: 'Połączenia'
  },
  provider: {
    account: name => `Konto ${name}`,
    chooseMainModel: 'Wybierz główny model',
    descriptions: {
      chatgpt: 'Używaj modeli z planu ChatGPT Plus lub Pro'
    },
    disconnectBody: name =>
      `To wyloguje wszystkie konta ${name} zapisane dla tego agenta na tej maszynie, a jego modele znikną z wyboru modeli. Agenty współdzielące logowanie ${name} tego agenta również je utracą. Możesz połączyć ponownie w każdej chwili.`,
    models: 'Modele',
    modelsBody: name =>
      `Modele ${name} są dostępne w wyborze modeli. Wybierz jeden do dowolnego czatu lub ustaw jako swój główny model.`
  },
  removeAccount: {
    body: name =>
      `${name} zostanie usunięte z tego połączenia. Aplikacja pozostanie połączona z Twoimi pozostałymi kontami.`,
    cancel: 'Anuluj',
    confirm: 'Usuń',
    title: 'Usunąć to konto?'
  },
  search: {
    clear: 'Wyczyść wyszukiwanie',
    placeholder: 'Szukaj aplikacji i słów kluczowych'
  },
  sections: {
    connected: 'Połączono',
    other: 'Inne aplikacje',
    seeAll: count => `Zobacz wszystkie (${count})`,
    shownAbove: 'Już wymienione powyżej',
    suggested: 'Proponowane dla Ciebie'
  },
  sheet: {
    account: 'Konto',
    accounts: 'Konta',
    addAnAccount: '+ Dodaj konto',
    addAnotherAccount: '+ Dodaj kolejne konto',
    availableLocalSubtitle:
      'Po wyłączeniu ten agent przestaje widzieć narzędzia serwera. Serwer pozostaje zainstalowany i skonfigurowany.',
    availableLocalTitle: 'Dostępne dla tego agenta',
    availableSubtitle:
      'Po wyłączeniu agenty zalogowane do tego konta przestają widzieć narzędzia aplikacji. Konto pozostaje połączone.',
    availableToAgents: 'Dostępne dla agentów',
    cancelConnection: 'Anuluj połączenie',
    changeAfterConnect: 'Możesz to zmienić po połączeniu.',
    close: 'Zamknij',
    connected: 'Połączono',
    connectedOn: date => `Połączono: ${date}`,
    disconnectFailed: app => `Nie udało się odłączyć ${app}. Sprawdź połączenie i `,
    facetDescriptions: {
      destructive: 'Trwałe usunięcie',
      read: 'Tylko podgląd',
      write: 'Tworzenie i edycja'
    },
    finishSignIn: 'Dokończ logowanie',
    finishSignInBody: app => `Zatwierdź dostęp na stronie ${app} w przeglądarce, a następnie wróć tutaj`,
    notConnected: 'Nie połączono',
    permissionsTooltip: app =>
      `${app} decyduje, czy każde narzędzie służy do odczytu, zapisu czy jest destrukcyjne. Ty wybierasz, które są włączone.`,
    previewAll: count => `Podgląd wszystkich: ${count}`,
    removeAccountBody: app => `Agenci nie mogą już korzystać z tego konta ${app}. Pozostałe konta pozostają połączone.`,
    removeAccountTitle: alias => `Usunąć „${alias}”?`,
    removeFailed: alias => `Nie udało się usunąć „${alias}”. Sprawdź połączenie i `,
    removedSuccess: alias => `Pomyślnie usunięto „${alias}”`,
    renamePlaceholder: 'Nazwa konta',
    reopenSignIn: 'Otwórz ponownie stronę logowania',
    reviewAll: count => `Przejrzyj wszystkie: ${count}`,
    reviewTools: 'Przejrzyj wszystkie narzędzia',
    signInBody: app => `Otwiera ${app} w przeglądarce. Hermes nigdy nie widzi Twojego hasła.`,
    signInWith: app => `Zaloguj się przez ${app}`,
    startsOff: 'Domyślnie wyłączone',
    startsOn: 'Domyślnie włączone',
    toolPermissions: 'Uprawnienia narzędzi',
    tools: 'Narzędzia',
    toolsCount: count => `Narzędzia: ${count}`,
    waiting: 'Oczekiwanie na logowanie',
    waitingFor: app => `Oczekiwanie na ${app}…`
  },
  subgroups: {
    'google-workspace': 'Google Workspace',
    'ai-subscriptions': 'Subskrypcje AI',
    'ai-media-presentations': 'AI, multimedia i prezentacje',
    'automation-ai-apis': 'Automatyzacja, AI i interfejsy API',
    'bi-search-warehouses': 'BI, wyszukiwanie i hurtownie danych',
    'code-review-ci': 'Przegląd kodu i CI',
    communication: 'Komunikacja',
    'customer-support': 'Obsługa klienta',
    'design-whiteboards': 'Projektowanie i tablice',
    'docs-files': 'Dokumenty i pliki',
    'docs-knowledge': 'Dokumenty i wiedza',
    'hiring-people': 'Rekrutacja i ludzie',
    'hosting-databases': 'Hosting i bazy danych',
    'marketing-seo': 'Marketing i SEO',
    'meetings-scheduling': 'Spotkania i harmonogramy',
    'monitoring-incidents': 'Monitoring i incydenty',
    'outdoors-fitness': 'Aktywność na świeżym powietrzu i fitness',
    'payments-commerce': 'Płatności i handel',
    'product-analytics': 'Analityka produktu',
    'projects-tasks': 'Projekty i zadania',
    'sales-crm': 'Sprzedaż i CRM',
    'spend-investing-crypto': 'Wydatki, inwestycje i krypto',
    travel: 'Podróże',
    'websites-assets': 'Strony internetowe i zasoby'
  },
  toast: {
    connected: name => `${name} jest połączone.`,
    disconnected: name => `${name} jest odłączone.`,
    removed: name => `Usunięto ${name}.`,
    renamed: name => `Zmieniono nazwę na ${name}.`,
    toolsOff: count => `Wyłączone narzędzia: ${count}`,
    toolsOn: count => `Włączone narzędzia: ${count}`
  },
  toolFilters: {
    all: 'Wszystkie',
    apply: 'Pokaż wyniki',
    areas: 'Obszary',
    behavior: 'Zachowanie',
    clear: 'Wyczyść wszystko',
    close: 'Zamknij',
    status: 'Status',
    title: 'Filtruj narzędzia',
    uncategorised: 'Bez kategorii'
  },
  tools: {
    allAreas: 'Wszystkie obszary',
    areaChipLabel: 'Obszar',
    emptyBody: 'Ta aplikacja nie udostępniła żadnych narzędzi.',
    emptyTitle: 'Brak narzędzi',
    errorBody: 'Nie udało się odczytać listy narzędzi. Spróbuj ponownie.',
    errorTitle: 'Nie udało się wczytać narzędzi',
    filter: 'Filtry',
    findArea: 'Znajdź obszar',
    loading: 'Wczytywanie narzędzi',
    lockedByOrg: 'Wyłączone przez Twoją organizację',
    noResultsBody: 'Nic nie pasuje do tego wyszukiwania ani tych filtrów.',
    noResultsTitle: 'Brak pasujących narzędzi',
    off: 'Wył.',
    on: 'Wł.',
    pageSummary: (on, total, app) =>
      `Włączone: ${on} z ${total} narzędzi. Zmiany dotyczą każdego agenta korzystającego z ${app}.`,
    pageTitle: app => `Narzędzia: ${app}`,
    permissionChipLabel: 'Uprawnienie',
    searchAppTools: app => `Szukaj narzędzi ${app}`,
    searchPlaceholder: 'Szukaj narzędzi',
    showTools: count => `Pokaż narzędzia: ${count}`,
    subtitle: name => `Wybierz, co może robić ${name}.`,
    summary: (on, total) => `Włączone: ${on} z ${total}`,
    title: 'Wszystkie narzędzia',
    toolNamePrefix: 'Nazwa narzędzia:',
    whatItDoes: 'Co robi',
    whatItDoesHint: 'Wybierz jedną lub więcej. „Wszystkie” czyści pozostałe wybory.'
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
    subtitle:
      'Connect the apps you already use. Connections follow your account; choose which agents use each one in Agent settings.',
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
    availableSubtitle:
      "When off, agents signed into this account stop seeing the app's tools. The account stays connected.",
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
    pageSummary: (on, total, app) => `${on} of ${total} tools on. Changes apply to every agent that uses ${app}.`,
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
  'zh-hant': zhHant,
  pl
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
