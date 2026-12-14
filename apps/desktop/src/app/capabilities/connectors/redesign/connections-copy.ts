import type { ConnectorCheckStatus } from '@hermes/shared'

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
  access: {
    notSignedIn: (accounts: string) => string
    stale: (count: number) => string
    check: {
      account: string
      cancel: string
      consent: (account: string) => string
      copyDraft: string
      current: (when: string) => string
      draft: (account: string) => string
      draftFailed: string
      draftHint: string
      draftOnly: (app: string) => string
      draftTitle: string
      expired: (when: string) => string
      historyFailed: string
      item: (argument: string) => string
      lastFailed: string
      never: string
      noCheck: (app: string) => string
      noSwitch: (account: string) => string
      pickAccount: string
      provenance: (account: string, app: string, argument: string, item: string) => string
      reconnect: (account: string) => string
      result: Record<ConnectorCheckStatus, (account: string, answeredBy: string) => string>
      run: string
      sendUnverified: (account: string, app: string) => string
      start: string
      title: string
      tool: string
    }
    failed: string
    failedHint: string
    found: (count: number) => string
    loading: string
    lookAgain: string
    none: string
    noneHint: string
    nousSignIn: string
    retry: string
    signedIn: string
    signedInAs: (accounts: string) => string
    title: string
  }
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
  access: {
    notSignedIn: accounts => `Not signed in: ${accounts}`,
    stale: count => `Couldn’t refresh tools; showing the ${count} found earlier`,
    check: {
      account: 'Account',
      cancel: 'Cancel',
      consent: account =>
        `Read this one item once as ${account} to test access. Hermes shows only whether it worked; the item is not shown or saved.`,
      current: when => `last successful read ${when}`,
      draft: account => `Draft a reply as ${account}`,
      copyDraft: 'Copy draft',
      draftFailed: 'The item was read, but Hermes could not write a draft. Try again.',
      draftHint:
        'Hermes reads this item again as the same account and asks your model for a reply. Nothing is sent or saved.',
      draftOnly: app => `Hermes has no send tool on for ${app}, so this stays a draft. Copy it to send it yourself.`,
      draftTitle: 'Unsent draft',
      expired: when => `last successful read ${when}, no longer current. Test again.`,
      historyFailed: 'Couldn’t load earlier test results, so none are shown.',
      item: argument => `Item ID (${argument})`,
      lastFailed: 'last test failed',
      never: 'not tested yet',
      noCheck: app => `Hermes has no read-only test for ${app}, so it won’t test this app.`,
      noSwitch: account => `Hermes won’t switch to another account. Reconnect ${account} to fix it.`,
      provenance: (account, app, argument, item) => `Drafted as ${account} from ${app} ${argument} ${item}. Not sent.`,
      pickAccount: 'the account you choose',
      result: {
        ambiguous_account: account =>
          `${account} has no name and another account of this app is signed in, so Hermes can’t tell which one answers. Name it, then test again; nothing was read.`,
        empty: account => `The read returned no item, so ${account} is not confirmed.`,
        failed: () => `The read failed; this account is not confirmed.`,
        not_signed_in: account => `${account} needs to sign in again; nothing was read.`,
        ok: account => `${account} read the item.`,
        refused: () => `Hermes refused this test; nothing was read.`,
        unconfirmed: account => `The app didn’t say which account answered, so ${account} is not confirmed.`,
        wrong_account: (account, answeredBy) =>
          `A different account (${answeredBy}) answered, so ${account} is not confirmed.`,
        wrong_item: account => `The read returned a different item than the one you named, so ${account} is not confirmed.`
      },
      reconnect: account => `Reconnect ${account}`,
      sendUnverified: (account, app) =>
        `Hermes has not checked that ${account} may send in ${app}, so it sends nothing. Copy the draft to send it yourself.`,
      run: 'Run test',
      start: 'Test access…',
      title: 'Test access',
      tool: 'Read with'
    },
    failed: 'Couldn’t load tools',
    failedHint: 'Your sign-in is unaffected. Try again in a moment.',
    found: count => `${count} ${count === 1 ? 'tool' : 'tools'} found`,
    loading: 'Looking for tools…',
    lookAgain: 'Look again',
    none: 'No tools found',
    noneHint: 'Your sign-in is still valid; this app listed no tools for it. Look again later.',
    nousSignIn: 'Sign in to Nous to load this app’s tools.',
    retry: 'Try again',
    signedIn: 'Signed in',
    signedInAs: accounts => `Signed in as ${accounts}`,
    title: 'Access'
  },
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
