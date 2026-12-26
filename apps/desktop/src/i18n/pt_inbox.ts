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
  newResultsBody: 'Abra a caixa de entrada para lê-los.'
}
