import type { UpdateWaitCopy } from './types_update_wait'

export const ptUpdateWait: UpdateWaitCopy = {
  preflightHeading: count => (count === 1 ? '1 tarefa ativa em execução' : `${count} tarefas ativas em execução`),
  preflightBody:
    'O trabalho em andamento nunca é interrompido. Iniciar a atualização agora espera estas tarefas terminarem antes de reiniciar.',
  windowsAppBody:
    'O Hermes fecha enquanto isso termina, por até 10 minutos, depois atualiza e reabre. O que ainda estiver em execução depois disso é interrompido.',
  preflightErrorHeading: 'Não foi possível verificar tarefas ativas',
  retryCheck: 'Verificar novamente',
  updateWhenIdle: 'Atualizar quando ocioso',
  waitingTitle: 'Aguardando o trabalho ativo terminar',
  waitingBody: 'O trabalho em andamento nunca é interrompido. A atualização continuará automaticamente quando estas tarefas terminarem.',
  waitingCountdown: remaining => `Janela de espera: restam ${remaining}`,
  waitingForAnswer: 'Precisa da sua resposta',
  openChat: 'Abrir chat',
  continueInBackground: 'Continuar em segundo plano',
  cancelUpdate: 'Cancelar atualização',
  cancelling: 'Cancelando…',
  cancelUnavailable: 'A atualização já começou a ser aplicada e não pode mais ser cancelada.',
  forceAction: 'Parar trabalho ativo e atualizar agora',
  forceConfirmTitle: 'Parar o trabalho ativo e atualizar agora?',
  forceConfirmBody: count =>
    count === 1
      ? 'Isso interrompe 1 tarefa em execução para que o backend reinicie imediatamente.'
      : `Isso interrompe ${count} tarefas em execução para que o backend reinicie imediatamente.`,
  forceConfirmAction: 'Parar e atualizar agora',
  forcing: 'Parando o trabalho ativo…',
  keepWaiting: 'Continuar esperando',
  pillHint: count => (count > 0 ? `aguardando · ${count}` : 'aguardando'),
  pillTooltip: count =>
    count === 1
      ? 'Atualização do backend aguardando 1 tarefa ativa — clique para ver'
      : `Atualização do backend aguardando ${count} tarefas ativas — clique para ver`,
  kindChat: 'Chat ativo',
  kindRoutine: 'Tarefa agendada',
  kindSubagent: 'Subagente',
  kindProcess: 'Comando em segundo plano',
  kindApi: 'Pedido de API',
  kindDeferred: 'Trabalho deixado por um turno anterior',
  kindMutation: 'Mudança em um chat',
  kindNotice: 'Resultado de subagente pendente de entrega',
  kindBackgroundPrompt: 'Prompt em segundo plano',
  kindSideQuestion: 'Pergunta paralela',
  kindPreviewRestart: 'Reinício do preview',
  kindWork: 'Tarefa ativa',
  sourceAppBody: 'O Hermes fecha e espera isto terminar, normalmente por até 30 minutos, depois atualiza e reabre.',
  sourceStopNote:
    'Se você parar em vez disso, as respostas interrompidas neste app ou em um terminal não continuam sozinhas: envie a sua mensagem de novo.',
  sourceConfirmBody: 'Isso para tudo o que o Hermes está rodando neste computador, inclusive o que foi iniciado depois que esta lista apareceu.'
}
