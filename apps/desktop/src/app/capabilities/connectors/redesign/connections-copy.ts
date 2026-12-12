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

const pt: ConnectionsCopy = {
  badges: { destructive: 'Destrutivo', off: 'Desativado', read: 'Ler', write: 'Escrever' },
  bulk: {
    someOn: 'Alguns ativados',
    turnAllOff: 'Desativar tudo',
    turnAllOn: 'Ativar tudo',
    undo: 'Desfazer'
  },
  card: {
    add: 'Adicionar',
    connect: 'Conectar',
    connected: 'Conectado',
    disconnect: 'Desconectar',
    manage: 'Gerenciar',
    menu: 'Mais opções',
    notConnected: 'Não conectado',
    reconnect: 'Reconectar',
    refreshTools: 'Atualizar lista de ferramentas',
    remove: 'Remover',
    rename: 'Renomear',
    toolsOff: count => `${count} ${count === 1 ? 'ferramenta' : 'ferramentas'} desativada(s)`,
    toolsOn: count => `${count} ${count === 1 ? 'ferramenta' : 'ferramentas'} ativada(s)`,
    toolsSomeOn: (on, total) => `${on} de ${total} ferramentas ativadas`,
    waiting: 'Aguardando login'
  },
  categories: {
    'customers-growth': {
      name: 'Clientes e crescimento',
      subtitle: 'Marketing, vendas e suporte.'
    },
    'data-analytics': {
      name: 'Dados e análise',
      subtitle: 'Entenda seu produto e seus dados.'
    },
    'design-content': {
      name: 'Design e conteúdo',
      subtitle: 'Crie, projete e publique.'
    },
    engineering: {
      name: 'Engenharia',
      subtitle: 'Crie, hospede e monitore.'
    },
    money: {
      name: 'Dinheiro',
      subtitle: 'Pagamentos, bancos e investimentos.'
    },
    reference: {
      name: 'Referência',
      subtitle: 'Pesquise coisas sem sair do chat.'
    },
    'travel-fitness': {
      name: 'Viagem e fitness',
      subtitle: 'Planeje viagens e acompanhe seu treinamento.'
    },
    'work-productivity': {
      name: 'Trabalho e produtividade',
      subtitle: 'Docs, projetos, reuniões e os apps que sua equipe usa no dia a dia.'
    }
  },
  disconnect: {
    body: name => `Cada agente perde acesso a ${name}. Você pode conectar novamente a qualquer momento.`,
    cancel: 'Cancelar',
    confirm: 'Desconectar',
    title: name => `Desconectar ${name}?`
  },
  errors: {
    connectBody: 'Verifique se você concluiu o login e tente novamente.',
    connectTitle: name => `Não foi possível conectar ${name}`,
    dismiss: 'Dispensar',
    loadBody: 'Não foi possível verificar seus apps. O que foi carregado antes ainda está aqui.',
    loadTitle: 'Não foi possível carregar as conexões',
    tryAgain: 'Tentar novamente'
  },
  facetTooltips: {
    destructive: 'Destrutivo: pode excluir dados ou desfazer trabalho.',
    read: 'Ler: pode ver seus dados, mas não pode alterá-los.',
    write: 'Escrever: pode criar e alterar dados.'
  },
  filters: {
    activeFilters: count => `${count} ${count === 1 ? 'filtro' : 'filtros'}`,
    addMcpServer: 'Adicionar servidor MCP',
    all: 'Todos',
    allCategories: 'Todas as categorias',
    apply: 'Mostrar resultados',
    backToConnections: 'Conexões',
    button: 'Filtros',
    categories: 'Categorias',
    categoryChipLabel: 'Categoria',
    chooseOne: 'Escolha um',
    clear: 'Limpar tudo',
    close: 'Fechar',
    findCategory: 'Buscar uma categoria',
    noResultsBody: 'Nada corresponde a estes filtros. Limpe-os para ver todos os apps.',
    noResultsQuery: query => `Nada corresponde a “${query}”. Tente outra pesquisa ou limpe seus filtros.`,
    noResultsTitle: 'Nenhuma conexão corresponde',
    resultCount: count => `${count} ${count === 1 ? 'conexão' : 'conexões'}`,
    searchCategory: name => `Pesquisar ${name}`,
    selectedCount: count => `${count} selecionado(s)`,
    showConnections: count => `Mostrar ${count} conexões`,
    status: 'Status',
    statusAny: 'Todos',
    statusChipLabel: 'Status',
    statusConnected: 'Conectado',
    statusNotConnected: 'Não conectado',
    title: 'Filtros'
  },
  page: {
    appsTab: 'Apps',
    subtitle:
      'Conecte os aplicativos que você já usa. As conexões acompanham sua conta; escolha quais agentes usam cada uma nas configurações do agente.',
    title: 'Conexões'
  },
  removeAccount: {
    body: name => `${name} será removida desta conexão. O app permanece conectado com suas outras contas.`,
    cancel: 'Cancelar',
    confirm: 'Remover',
    title: 'Remover esta conta?'
  },
  search: { clear: 'Limpar busca', placeholder: 'Pesquisar por apps e palavras-chave' },
  sections: {
    connected: 'Conectado',
    other: 'Outros apps',
    seeAll: count => `Ver todos os ${count}`,
    shownAbove: 'Já listado acima',
    suggested: 'Sugerido para você'
  },
  sheet: {
    account: 'Conta',
    accounts: 'Contas',
    addAnAccount: '+ Adicionar uma conta',
    addAnotherAccount: '+ Adicionar outra conta',
    availableLocalSubtitle:
      'Quando desativado, este agente deixa de ver as ferramentas do servidor. Ele continua instalado e configurado.',
    availableLocalTitle: 'Disponível para este agente',
    availableSubtitle:
      'Quando desativado, os agentes conectados a esta conta deixam de ver as ferramentas do app. A conta continua conectada.',
    availableToAgents: 'Disponível para agentes',
    cancelConnection: 'Cancelar conexão',
    changeAfterConnect: 'Você pode alterar isso depois de conectar.',
    close: 'Fechar',
    connected: 'Conectado',
    connectedOn: date => `Conectado ${date}`,
    disconnectFailed: app => `Não foi possível desconectar ${app}. Verifique sua conexão e `,
    facetDescriptions: {
      destructive: 'Exclusão permanente',
      read: 'Somente visualização',
      write: 'Criar e editar'
    },
    finishSignIn: 'Concluir login',
    finishSignInBody: app => `Aprove o acesso na página ${app} no seu navegador e depois volte aqui.`,
    notConnected: 'Não conectado',
    permissionsTooltip: app =>
      `${app} decide se cada ferramenta é de Leitura, Escrita ou Destrutiva. Você escolhe quais estão ativadas.`,
    previewAll: count => `Visualizar todos ${count}`,
    removeAccountBody: app =>
      `Os agentes não podem mais usar esta conta do ${app}. As outras contas permanecem conectadas.`,
    removeAccountTitle: alias => `Remover “${alias}”?`,
    removeFailed: alias => `Não foi possível remover “${alias}”. Verifique sua conexão e `,
    removedSuccess: alias => `“${alias}” removido com sucesso`,
    renamePlaceholder: 'Nome da conta',
    reopenSignIn: 'Reabrir página de login',
    reviewAll: count => `Revisar todos os ${count}`,
    reviewTools: 'Revisar todas as ferramentas',
    signInBody: app => `Abre ${app} no seu navegador. O Hermes nunca vê sua senha.`,
    signInWith: app => `Entrar com ${app}`,
    startsOff: 'Começa desativado',
    startsOn: 'Começa ativado',
    toolPermissions: 'Permissões de ferramentas',
    tools: 'Ferramentas',
    toolsCount: count => `${count} ferramentas`,
    waiting: 'Aguardando login',
    waitingFor: app => `Aguardando ${app}…`
  },
  subgroups: {
    'ai-media-presentations': 'IA, mídia e apresentações',
    'automation-ai-apis': 'Automação, IA e APIs',
    'bi-search-warehouses': 'BI, busca e data warehouses',
    'code-review-ci': 'Revisão de código e CI',
    communication: 'Comunicação',
    'customer-support': 'Suporte ao cliente',
    'design-whiteboards': 'Design e quadros brancos',
    'docs-files': 'Docs e arquivos',
    'docs-knowledge': 'Docs e conhecimento',
    'hiring-people': 'Contratação e pessoas',
    'hosting-databases': 'Hospedagem e bancos de dados',
    'marketing-seo': 'Marketing e SEO',
    'meetings-scheduling': 'Reuniões e agendamento',
    'monitoring-incidents': 'Monitoramento e incidentes',
    'outdoors-fitness': 'Atividades ao ar livre e fitness',
    'payments-commerce': 'Pagamentos e comércio',
    'product-analytics': 'Análises de produto',
    'projects-tasks': 'Projetos e tarefas',
    'sales-crm': 'Vendas e CRM',
    'spend-investing-crypto': 'Gastos, investimentos e cripto',
    travel: 'Viagem',
    'websites-assets': 'Sites e assets'
  },
  toast: {
    connected: name => `${name} está conectada.`,
    disconnected: name => `${name} está desconectada.`,
    removed: name => `${name} foi removida.`,
    renamed: name => `Renomeado para ${name}.`,
    toolsOff: count => `${count} ${count === 1 ? 'ferramenta' : 'ferramentas'} desativada(s).`,
    toolsOn: count => `${count} ${count === 1 ? 'ferramenta' : 'ferramentas'} ativada(s).`
  },
  toolFilters: {
    all: 'Todos',
    apply: 'Mostrar resultados',
    areas: 'Áreas',
    behavior: 'Comportamento',
    clear: 'Limpar tudo',
    close: 'Fechar',
    status: 'Status',
    title: 'Filtrar ferramentas',
    uncategorised: 'Sem categoria'
  },
  tools: {
    allAreas: 'Todas as áreas',
    areaChipLabel: 'Área',
    emptyBody: 'Este app não compartilhou nenhuma ferramenta.',
    emptyTitle: 'Ainda não há ferramentas',
    errorBody: 'Não foi possível ler a lista de ferramentas. Tente novamente.',
    errorTitle: 'Não foi possível carregar as ferramentas',
    filter: 'Filtros',
    findArea: 'Buscar uma área',
    loading: 'Carregando ferramentas',
    lockedByOrg: 'Desativado pela sua organização',
    noResultsBody: 'Nada corresponde a esta pesquisa ou a estes filtros.',
    noResultsTitle: 'Nenhuma ferramenta corresponde',
    off: 'Desativado',
    on: 'Ativado',
    pageSummary: (on, total, app) =>
      `${on} de ${total} ferramentas ativadas. As alterações se aplicam a todos os agentes que usam ${app}.`,
    pageTitle: app => `Ferramentas do ${app}`,
    permissionChipLabel: 'Permissão',
    searchAppTools: app => `Pesquisar ferramentas de ${app}`,
    searchPlaceholder: 'Pesquisar ferramentas',
    showTools: count => `Mostrar ${count} ferramentas`,
    subtitle: name => `Escolha o que ${name} pode fazer.`,
    summary: (on, total) => `${on} de ${total} ativados`,
    title: 'Todas as ferramentas',
    toolNamePrefix: 'Nome da ferramenta:',
    whatItDoes: 'O que ele faz',
    whatItDoesHint: 'Escolha um ou mais. Todos limpa as outras escolhas.'
  }
}

const COPY: Record<BundledLocale | 'pt', ConnectionsCopy> = { pt, ar, de, en, es, fr, ja, ru, zh, 'zh-hant': zhHant }

/** Figma names the locale `zhHant`; the i18n catalog spells it `zh-hant`. */
function bundledLocaleOf(locale: string): BundledLocale {
  const normalized = locale.toLowerCase()

  if (isBundledLocale(normalized)) {
    return normalized
  }

  return normalized === 'zhhant' || normalized === 'zh_hant' ? 'zh-hant' : 'en'
}

export function connectionsCopy(locale: string): ConnectionsCopy {
  return COPY[bundledLocaleOf(locale)]
}

export function useConnectionsCopy(): ConnectionsCopy {
  return connectionsCopy(useI18n().locale)
}
