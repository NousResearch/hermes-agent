import type { ClarifyCopy } from './types_clarify'

export const ptClarify: ClarifyCopy = {
  notReady: 'A solicitação de esclarecimento ainda não está pronta',
  gatewayDisconnected: 'O Hermes está offline neste momento. Reconecte e envie-a novamente.',
  sendFailed: 'Não foi possível enviar a resposta de esclarecimento',
  alreadyClosed:
    'Esta pergunta já havia sido encerrada, então o Hermes pode não ter usado a sua resposta. Envie como mensagem se ainda for relevante.',
  loadingQuestion: 'Carregando a pergunta…',
  other: 'Outra (digite a sua resposta)',
  placeholder: 'Digite a sua resposta…',
  skip: 'Pular',
  skipped: 'Pulada',
  noAnswer: 'Sem resposta',
  confirmAndContinueLabel: 'Confirmar e continuar',
  singleSelectHint: 'Escolha uma',
  multiSelectHint: 'Selecione todas que se aplicam',
  oneQuestion: '1 pergunta',
  questionProgress: (answered, total) => `${answered} de ${total} respondidas`,
  notDelivered:
    'Esta pergunta não chegou ao app, então não pode ser respondida aqui. Pressione Parar para encerrar o turno e responda no chat.'
}
