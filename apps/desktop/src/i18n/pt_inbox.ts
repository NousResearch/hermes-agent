import type { InboxCopy } from './types_inbox'

export const ptInbox: InboxCopy = {
  title: 'Caixa de entrada',
  unreadCount: (count: number) => `${count} não lidos`,
  loading: 'Carregando a caixa de entrada…',
  loadFailed: 'Não foi possível carregar a caixa de entrada',
  emptyTitle: 'Nenhum resultado ainda',
  emptyDesc:
    'Esta caixa de entrada mostra os resultados que os jobs agendados deste perfil enviam para cá. Confira as configurações de entrega e as execuções recentes de um job em Jobs agendados.',
  running: 'Em execução',
  unread: 'Não lido',
  noPreview: 'Terminou sem resposta.',
  refresh: 'Atualizar',
  refreshing: 'Atualizando…',
  markReadFailed: 'Não foi possível marcar o resultado como lido',
  newResultsTitle: (count: number) => `${count} novos resultados de jobs agendados`,
  newResultsBody: 'Abra a caixa de entrada para lê-los.',
  unsupported: 'O Hermes ao qual este app está conectado não oferece a Caixa de entrada. Se for uma versão mais antiga, atualize-o e tente de novo.',
  all: 'Tudo',
  caughtUp: 'Você está em dia',
  showAll: 'Mostrar todos os resultados',
  earlierResults: (count: number) => `${count} ${count === 1 ? "resultado anterior" : "resultados anteriores"}`,
  failedCount: (count: number) => `${count} falharam`,
  markAllReadFailed: 'Não foi possível marcar todos os resultados como lidos',
  resultGone: 'Este resultado não está mais na Caixa de entrada.',
  rowActions: (name: string) => `Ações para ${name}`,
  runningCount: (count: number) => `${count} em execução`
}
