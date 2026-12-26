import type { MemoryLayersTranslations } from './types_memory_layers'

export const ptMemoryLayers: MemoryLayersTranslations = {
  activeProvider: 'Provedor de memória ativo',
  selectedProvider: 'Provedor de memória selecionado',
  selectedDesc: current => `Ainda não ativo: as sessões continuam usando ${current} até que esta escolha seja salva.`,
  builtinMemory: 'apenas a memória integrada',
  noProvider: 'Nenhum — apenas a memória integrada',
  noProviderDesc:
    'O Hermes usa apenas a camada integrada abaixo. Escolha um provedor externo em Configurações › Memória e contexto para adicionar um.',
  providerDesc: name => `${name} adiciona o próprio recall a cada sessão, por cima da camada integrada.`,
  providerNotReadyDesc: name =>
    `${name} é o provedor salvo, mas não adiciona recall até ficar pronto. A camada integrada funciona de qualquer forma.`,
  providerUnknownDesc: name => `${name} é o provedor salvo; o Hermes não conseguiu ler se está pronto.`,
  statusUnavailable: 'Status da memória indisponível',
  statusUnavailableDesc: 'Não foi possível ler qual provedor de memória está ativo nem se está pronto.',
  retry: 'Tentar novamente',
  status: {
    ready: 'pronto',
    needs_config: 'precisa de configuração',
    unavailable: 'indisponível',
    missing: 'não instalado'
  },
  builtinLayer: 'Camada integrada',
  onByDefault: 'Ativada por padrão',
  on: 'Ativada',
  off: 'Desativada',
  onlyFile: file => `apenas ${file}`,
  builtinDesc:
    'MEMORY.md e USER.md são a memória do próprio Hermes, separada de qualquer provedor externo. Ambos são carregados nas sessões por padrão; os interruptores de memória e de perfil de usuário em Configurações › Memória e contexto desligam cada um. Um provedor se soma a esta camada; nunca a substitui.',
  pendingMemory: {
    title: 'Alterações de memória pendentes',
    description: 'Revise as alterações que o Hermes quer salvar na memória antes que entrem em vigor.',
    loading: 'Carregando as alterações de memória pendentes…',
    emptyTitle: 'Nenhuma alteração de memória pendente',
    emptyDescription: 'O Hermes não tem nada aguardando revisão. Novas escritas de memória aparecem aqui quando a aprovação está ativada.',
    originBackground: 'Revisão em segundo plano',
    originForeground: 'Edição proposta',
    originUnknown: 'Alteração de memória',
    targetMemory: 'Memória do agente (MEMORY.md)',
    targetUser: 'Seu perfil (USER.md)',
    actionAdd: 'Adicionar',
    actionEdit: 'Editar',
    actionRemove: 'Remover',
    before: 'Antes',
    after: 'Depois',
    stale: 'Desatualizado',
    unpinned: 'Não é possível verificar',
    staleWhy: 'A entrada mudou depois que isto foi proposto, então não pode ser aplicado como está. Descarte-o e pergunte ao Hermes de novo.',
    unpinnedWhy: 'O Hermes não encontra a entrada em que esta alteração se baseou. Descarte-a e pergunte ao Hermes de novo.',
    approve: 'Aprovar',
    discard: 'Descartar',
    approveAll: 'Aprovar tudo',
    discardAll: 'Descartar tudo',
    done: 'Concluído',
    retry: 'Tentar novamente',
    approvalGateOn: 'Aprovação: Ativada',
    approvalGateOff: 'Aprovação: Desativada',
    loadFailed: 'Não foi possível carregar as alterações de memória pendentes.',
    approveFailed: 'Não foi possível aprovar esta alteração.',
    discardFailed: 'Não foi possível descartar esta alteração.',
    partialFailure: count =>
      count === 1
        ? 'Uma alteração não pôde ser aplicada e permanece na lista.'
        : `${count} alterações não puderam ser aplicadas e permanecem na lista.`,
    pendingRowDesc: count => (count === 1 ? 'Uma alteração aguarda revisão.' : `${count} alterações aguardam revisão.`),
    pendingRowAction: 'Revisar',
    reviewChanges: 'Revisar alterações'
  }
}
