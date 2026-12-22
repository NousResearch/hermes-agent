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

const ko: ConnectionsCopy = {
  badges: { destructive: '파괴적', off: '꺼짐', read: '읽기', write: '쓰기' },
  bulk: {
    someOn: '일부 켜짐',
    turnAllOff: '모두 끄기',
    turnAllOn: '모두 켜기',
    undo: '실행 취소'
  },
  card: {
    add: '추가',
    connect: '연결',
    connected: '연결됨',
    disconnect: '연결 해제',
    manage: '관리',
    menu: '더 보기',
    notConnected: '연결되지 않음',
    reconnect: '다시 연결',
    refreshTools: '도구 목록 새로고침',
    remove: '제거',
    rename: '이름 바꾸기',
    toolsOff: count => `도구 ${count}개 꺼짐`,
    toolsOn: count => `도구 ${count}개 켜짐`,
    toolsSomeOn: (on, total) => `도구 ${total}개 중 ${on}개 켜짐`,
    waiting: '로그인 대기 중'
  },
  categories: {
    google: {
      name: 'Google',
      subtitle: 'Gmail, 캘린더, 드라이브 등 Google 계정의 모든 서비스.'
    },
    'model-providers': {
      name: '모델 공급자',
      subtitle: 'AI 구독에 로그인하면 그 모델을 Hermes에서 쓸 수 있습니다.'
    },
    'customers-growth': {
      name: '고객 및 성장',
      subtitle: '마케팅, 영업, 지원.'
    },
    'data-analytics': {
      name: '데이터 및 분석',
      subtitle: '제품과 데이터를 이해합니다.'
    },
    'design-content': {
      name: '디자인 및 콘텐츠',
      subtitle: '만들고, 디자인하고, 게시합니다.'
    },
    engineering: {
      name: '엔지니어링',
      subtitle: '빌드, 호스팅, 모니터링.'
    },
    money: {
      name: '금융',
      subtitle: '결제, 은행, 투자.'
    },
    reference: {
      name: '참고 자료',
      subtitle: '채팅을 떠나지 않고 정보를 찾아봅니다.'
    },
    'travel-fitness': {
      name: '여행 및 운동',
      subtitle: '여행을 계획하고 운동을 기록합니다.'
    },
    'work-productivity': {
      name: '업무 및 생산성',
      subtitle: '문서, 프로젝트, 회의, 팀이 사용하는 앱.'
    }
  },
  disconnect: {
    accounts: names => `동작하지 않게 되는 계정: ${names}.`,
    body: name => `모든 에이전트가 ${name}에 접근할 수 없게 됩니다. 언제든 다시 연결할 수 있습니다.`,
    cancel: '취소',
    chooseOne: '대신 계정 하나만 제거',
    changed: '열어 둔 사이에 계정이 바뀌었습니다. 목록을 확인한 뒤 다시 확인해 주세요.',
    loading: '이 연결 해제로 로그아웃될 계정을 불러오는 중…',
    unavailable: app => `${app} 계정을 불러오지 못해 아무것도 연결 해제하지 않았습니다.`,
    confirm: '연결 해제',
    keeps: name =>
      `연결을 해제해도 Hermes의 데이터는 삭제되지 않습니다. ${name} 사용 이력이 있는 채팅과 파일은 직접 삭제하기 전까지 그대로 남습니다. ${name}에서 Hermes가 더 이상 표시되지 않는지 확인하려면 ${name} 계정의 보안 설정을 확인하세요.`,
    title: name => `${name} 연결을 해제할까요?`
  },
  errors: {
    connectBody: '로그인을 마쳤는지 확인한 뒤 다시 시도하세요.',
    connectTitle: name => `${name} 연결에 실패했습니다`,
    dismiss: '닫기',
    loadBody: '앱을 확인하지 못했습니다. 이전에 불러온 항목은 그대로 남아 있습니다.',
    loadTitle: '연결 목록을 불러오지 못했습니다',
    tryAgain: '다시 시도'
  },
  facetTooltips: {
    destructive: '파괴적: 데이터를 삭제하거나 작업을 되돌릴 수 있습니다.',
    read: '읽기: 데이터를 볼 수 있지만 변경할 수는 없습니다.',
    write: '쓰기: 데이터를 만들고 변경할 수 있습니다.'
  },
  filters: {
    activeFilters: count => `필터 ${count}개`,
    addMcpServer: 'MCP 서버 추가',
    all: '전체',
    allCategories: '모든 카테고리',
    apply: '결과 보기',
    backToConnections: '연결',
    button: '필터',
    categories: '카테고리',
    categoryChipLabel: '카테고리',
    chooseOne: '하나를 선택하세요',
    clear: '모두 지우기',
    close: '닫기',
    findCategory: '카테고리 찾기',
    noResultsBody: '이 필터와 일치하는 항목이 없습니다. 필터를 지우면 모든 앱이 표시됩니다.',
    noResultsQuery: query => `“${query}” 검색 결과가 없습니다. 다른 검색어를 입력하거나 필터를 지워 보세요.`,
    noResultsTitle: '일치하는 연결이 없습니다',
    resultCount: count => `연결 ${count}개`,
    searchCategory: name => `${name} 검색`,
    selectedCount: count => `${count}개 선택됨`,
    showConnections: count => `연결 ${count}개 보기`,
    status: '상태',
    statusAny: '전체',
    statusChipLabel: '상태',
    statusConnected: '연결됨',
    statusNotConnected: '연결되지 않음',
    title: '필터'
  },
  page: {
    appsTab: '앱',
    subtitle:
      '이미 사용 중인 앱을 연결하세요. 연결은 계정을 따라가며, 각 연결을 사용할 에이전트는 에이전트 설정에서 선택합니다.',
    title: '연결'
  },
  provider: {
    account: name => `${name} 계정`,
    chooseMainModel: '메인 모델 선택',
    descriptions: { chatgpt: 'ChatGPT Plus 또는 Pro 요금제의 모델을 사용합니다' },
    disconnectBody: name =>
      `이 머신에서 이 에이전트에 저장된 ${name} 계정이 모두 로그아웃되고, 해당 모델이 모델 선택기에서 사라집니다. 이 에이전트의 ${name} 로그인을 함께 쓰는 에이전트도 로그인을 잃습니다. 언제든 다시 연결할 수 있습니다.`,
    models: '모델',
    modelsBody: name => `${name} 모델이 모델 선택기에 있습니다. 어떤 채팅에든 골라 쓰거나 메인 모델로 지정하세요.`
  },
  removeAccount: {
    body: name => `${name} 계정이 이 연결에서 제거됩니다. 앱은 다른 계정으로 계속 연결된 상태로 유지됩니다.`,
    cancel: '취소',
    confirm: '제거',
    title: '이 계정을 제거할까요?'
  },
  search: { clear: '검색 지우기', placeholder: '앱과 키워드 검색' },
  sections: {
    connected: '연결됨',
    other: '기타 앱',
    seeAll: count => `${count}개 모두 보기`,
    shownAbove: '위에 이미 표시됨',
    suggested: '추천 앱'
  },
  sheet: {
    account: '계정',
    accounts: '계정',
    addAnAccount: '+ 계정 추가',
    addAnotherAccount: '+ 다른 계정 추가',
    availableLocalSubtitle:
      '끄면 이 에이전트가 서버의 도구를 볼 수 없게 됩니다. 서버는 설치되고 구성된 상태로 남아 있습니다.',
    availableLocalTitle: '이 에이전트에서 사용 가능',
    availableSubtitle:
      '끄면 이 계정으로 로그인한 에이전트가 앱의 도구를 볼 수 없게 됩니다. 계정은 연결된 상태로 유지됩니다.',
    availableToAgents: '에이전트에서 사용 가능',
    cancelConnection: '연결 취소',
    changeAfterConnect: '연결한 뒤에 변경할 수 있습니다.',
    close: '닫기',
    connected: '연결됨',
    connectedOn: date => `${date}에 연결됨`,
    numberedAccount: (name, n) => `${name} (${n})`,
    disconnectFailed: app => `${app} 연결을 해제하지 못했습니다. 연결 상태를 확인하고 `,
    facetDescriptions: {
      destructive: '영구 삭제',
      read: '보기 전용',
      write: '만들기 및 편집'
    },
    finishSignIn: '로그인 마치기',
    finishSignInBody: app => `브라우저의 ${app} 페이지에서 접근을 승인한 뒤 여기로 돌아오세요.`,
    notConnected: '연결되지 않음',
    permissionsTooltip: app =>
      `각 도구가 읽기, 쓰기, 파괴적 중 무엇인지는 ${app}에서 정합니다. 어떤 도구를 켤지는 사용자가 선택합니다.`,
    previewAll: count => `${count}개 모두 미리 보기`,
    removeAccountBody: app =>
      `에이전트가 더 이상 이 ${app} 계정을 사용할 수 없습니다. 다른 계정은 연결된 상태로 유지됩니다.`,
    removeAccountTitle: alias => `“${alias}” 계정을 제거할까요?`,
    removeFailed: alias => `“${alias}” 계정을 제거하지 못했습니다. 연결 상태를 확인하고 `,
    removedSuccess: alias => `“${alias}” 계정을 제거했습니다`,
    renamePlaceholder: '계정 이름',
    reopenSignIn: '로그인 페이지 다시 열기',
    reviewAll: count => `${count}개 모두 검토`,
    reviewTools: '모든 도구 검토',
    signInBody: app => `브라우저에서 ${app} 페이지가 열립니다. Hermes는 비밀번호를 볼 수 없습니다.`,
    signInWith: app => `${app} 계정으로 로그인`,
    startsOff: '꺼진 상태로 시작',
    startsOn: '켜진 상태로 시작',
    toolPermissions: '도구 권한',
    tools: '도구',
    toolsCount: count => `도구 ${count}개`,
    waiting: '로그인 대기 중',
    waitingFor: app => `${app} 대기 중…`
  },
  subgroups: {
    'google-workspace': 'Google Workspace',
    'ai-subscriptions': 'AI 구독',
    'ai-media-presentations': 'AI, 미디어 및 프레젠테이션',
    'automation-ai-apis': '자동화, AI 및 API',
    'bi-search-warehouses': 'BI, 검색 및 데이터 웨어하우스',
    'code-review-ci': '코드 리뷰 및 CI',
    communication: '커뮤니케이션',
    'customer-support': '고객 지원',
    'design-whiteboards': '디자인 및 화이트보드',
    'docs-files': '문서 및 파일',
    'docs-knowledge': '문서 및 지식',
    'hiring-people': '채용 및 인사',
    'hosting-databases': '호스팅 및 데이터베이스',
    'marketing-seo': '마케팅 및 SEO',
    'meetings-scheduling': '회의 및 일정',
    'monitoring-incidents': '모니터링 및 장애',
    'outdoors-fitness': '야외 활동 및 운동',
    'payments-commerce': '결제 및 커머스',
    'product-analytics': '제품 분석',
    'projects-tasks': '프로젝트 및 작업',
    'sales-crm': '영업 및 CRM',
    'spend-investing-crypto': '지출, 투자 및 암호화폐',
    travel: '여행',
    'websites-assets': '웹사이트 및 자산'
  },
  toast: {
    connected: name => `${name} 연결이 완료되었습니다.`,
    disconnected: name => `${name} 연결이 해제되었습니다.`,
    removed: name => `${name} 제거가 완료되었습니다.`,
    renamed: name => `이름 변경: ${name}`,
    toolsOff: count => `도구 ${count}개를 껐습니다.`,
    toolsOn: count => `도구 ${count}개를 켰습니다.`
  },
  toolFilters: {
    all: '전체',
    apply: '결과 보기',
    areas: '영역',
    behavior: '동작',
    clear: '모두 지우기',
    close: '닫기',
    status: '상태',
    title: '도구 필터',
    uncategorised: '분류 없음'
  },
  tools: {
    allAreas: '모든 영역',
    areaChipLabel: '영역',
    emptyBody: '이 앱은 공유한 도구가 없습니다.',
    emptyTitle: '아직 도구가 없습니다',
    errorBody: '도구 목록을 읽지 못했습니다. 다시 시도하세요.',
    errorTitle: '도구를 불러오지 못했습니다',
    filter: '필터',
    findArea: '영역 찾기',
    loading: '도구 불러오는 중',
    lockedByOrg: '조직에서 꺼 둠',
    noResultsBody: '이 검색어나 필터와 일치하는 항목이 없습니다.',
    noResultsTitle: '일치하는 도구가 없습니다',
    off: '꺼짐',
    on: '켜짐',
    pageSummary: (on, total, app) =>
      `도구 ${total}개 중 ${on}개 켜짐. 변경 사항은 ${app} 앱을 사용하는 모든 에이전트에 적용됩니다.`,
    pageTitle: app => `${app} 도구`,
    permissionChipLabel: '권한',
    searchAppTools: app => `${app} 도구 검색`,
    searchPlaceholder: '도구 검색',
    showTools: count => `도구 ${count}개 보기`,
    subtitle: name => `${name}에서 할 수 있는 작업을 선택하세요.`,
    summary: (on, total) => `${total}개 중 ${on}개 켜짐`,
    title: '모든 도구',
    toolNamePrefix: '도구 이름:',
    whatItDoes: '하는 일',
    whatItDoesHint: '하나 이상 선택하세요. 전체를 선택하면 다른 선택이 해제됩니다.'
  }
}

const COPY: Record<BundledLocale, ConnectionsCopy> = {
  ar,
  de,
  en,
  es,
  fr,
  ja,
  ko,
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
