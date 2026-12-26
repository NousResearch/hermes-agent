import type { SessionCommandNotices } from './types_notices'

// Typed /undo /retry /steer /queue lines: the Ink TUI's wording on the same gateway.
export const ptSessionCommands: SessionCommandNotices = {
  undoUsage: 'uso: /undo [N]',
  undoNothing: 'nada para desfazer',
  undidOne: (count: string) => `desfez ${count} mensagem — a mensagem removida está no composer`,
  undidOther: (count: string) => `desfez ${count} mensagens — a mensagem removida está no composer`,
  retryNothing: 'nada para tentar novamente',
  retryUnsupported: '/retry: o retry não suporta mídia ou partes de conteúdo desconhecidas',
  busy: (command: string) =>
    `sessão ocupada — o Hermes ainda está respondendo. Pare a resposta atual primeiro (botão Parar, ou Ctrl+C em um terminal), depois execute /${command}.`,
  titleSet: (title: string, queued: boolean) => `Título da sessão definido: ${title}${queued ? ' (na fila enquanto a sessão inicializa)' : ''}`,
  titleCleared: 'Título da sessão limpo.',
  busyCompressing: (command: string) =>
    `sessão ocupada — um /compress está em execução; execute /${command} quando ele terminar.`,
  steerUsage: 'uso: /steer <prompt>',
  steerQueued: (preview: string) => `steer na fila — chega após a próxima chamada de ferramenta: "${preview}"`,
  steerNoActiveTurn: (preview: string) => `sem turno ativo — na fila para o próximo: "${preview}"`,
  steerRejected: 'steer rejeitado — sem turno ativo, na fila para o próximo turno',
  queued: (preview: string) => `na fila: "${preview}"`,
  queueFailed: 'não foi possível colocar a mensagem na fila',
  countOne: (count: string) => `${count} mensagem na fila`,
  countOther: (count: string) => `${count} mensagens na fila`,
  queueEditKeptTitle: 'Mensagem na fila não alterada',
  queueEditKept: 'Ele começou ou foi recusado antes de sua edição ser salva. Seu texto editado está no composer.',
  queueEditUnconfirmedTitle: 'Edição não confirmada',
  queueEditUnconfirmed:
    'O Hermes não pôde confirmar sua edição. Salve novamente para repetir a mesma edição; ela nunca é colocada na fila duas vezes.'
}
