import type { Translations } from './types'

export const ptModelMenu: Translations['shell']['modelMenu'] = {
  pickDeferred: (model: string) => `${model} passa a valer a partir da sua próxima mensagem`,
  search: 'Pesquisar modelos',
  noModels: 'Nenhum modelo encontrado',
  editModels: 'Editar modelos…',
  followDefault: 'Usar o padrão das Configurações',
  refreshModels: 'Atualizar modelos',
  favorites: 'Favoritos',
  addFavorite: 'Adicionar aos favoritos',
  removeFavorite: 'Remover dos favoritos',
  favoriteShortcut: '⇧ Clique',
  fast: 'Rápido',
  free: 'grátis',
  cacheRead: 'leitura em cache',
  priceTitle: (input: string, output: string, cache: string) =>
    `Entrada ${input}/Mtok · Saída ${output}/Mtok` + (cache ? ` · Leitura em cache ${cache}/Mtok` : ''),
  localSetup: {
    title: 'Rodar local · grátis, privado',
    text: (model: string, size: string) => `${model} cabe nesta máquina · download de ${size}`,
    action: 'Configurar'
  },
  limited: 'Limitado',
  limitedUntil: (time: string) => `Limitado até ${time}`,
  limitedTip: (provider: string, time: null | string) =>
    time
      ? `${provider} atingiu o limite de uso. Ele redefine em ${time}; você ainda pode escolher um modelo para depois.`
      : `${provider} atingiu o limite de uso. Você ainda pode escolher um modelo para depois que ele redefinir.`,
  modelResets: (time: string) => `redefine em ${time}`,
  modelLimitedTip: (time: string) =>
    `Este modelo atingiu o próprio limite e redefine em ${time}. Os outros modelos daqui continuam funcionando.`,
  allowanceUsed: (percent: string) => `${percent}% usado`,
  allowanceRemaining: (percent: string) => `${percent}% restante`,
  modelShares: 'Parcela de uso por modelo',
  usageUnavailable: 'Uso temporariamente indisponível',
  usageLastKnown: (percent: number, ago: string) => `${percent}% restantes em ${ago}`,
  usageLeft: (percent: number, time: null | string) =>
    time ? `${percent}% restantes · redefine em ${time}` : `${percent}% restantes`,
  poolAccounts: (count: number) => `${count} ${count === 1 ? 'conta' : 'contas'}`,
  poolLimited: (limited: number, total: number) => `${limited}/${total} contas limitadas`,
  poolAccount: (number: number) => `Conta ${number}`,
  poolUnknown: 'Uso indisponível',
  sessionExpired: 'Sessão expirada',
  sessionExpiredDetail: 'Sua sessão expirou. Reconecte para continuar.',
  signInExpired: (provider: string) => (provider ? `Login no ${provider} expirou` : 'Login expirou'),
  poolUnavailable: 'Fazer login novamente',
  usageTip: (provider: string) => `${provider} está perto do limite de uso.`,
  usageWindow: (label: string, percent: number, time: null | string) =>
    time ? `${label}: ${percent}% restantes, redefine em ${time}` : `${label}: ${percent}% restantes`,
  refreshModelsUpdated: 'Lista de modelos atualizada.',
  refreshModelsUnchanged: 'Sem mudanças na lista de modelos.',
  refreshModelsFailed: 'Não foi possível atualizar os modelos.',
  refreshModelsUnreachable: (list: string) => `Não foi possível alcançar: ${list}`
}
