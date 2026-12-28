import { ptDesktopCommands } from './pt_desktop_commands'
import { ptSessionCommands } from './pt_session_commands'
import type { Translations } from './types'

// Shell notices (remote-display toast, butterbar, keep-awake offer), spread into pt.ts.
export const ptNotices = {
  remoteDisplayBanner: {
    message: reason =>
      `Renderização por software ativa — display remoto detectado (${reason}). A aceleração por GPU está desativada para evitar tremulação.`
  },
  previewDraft: {
    discardTitle: 'Descartar as alterações não salvas?',
    discardBody: label => `${label} tem edições que você não salvou. Fechar a aba as descarta.`,
    discardConfirm: 'Descartar alterações'
  },
  butterbar: {
    goTo: (index, total) => `Mostrar aviso ${index} de ${total}`,
    legal: {
      before: 'O uso do Hermes Agent está sujeito aos nossos ',
      terms: 'Termos de Serviço',
      between: ' e à nossa ',
      privacy: 'Política de Privacidade',
      after: '.'
    }
  },
  promptNotices: {
    legacySendUnconfirmed:
      'Este servidor não pôde confirmar o envio anterior desta mensagem, então ela pode já ter sido executada. Verifique a conversa antes de enviá-la de novo.',
    restoredDraftAttachmentsDropped:
      'Os anexos da sua mensagem não enviada não foram restaurados. Anexe-os novamente antes de enviá-la.',
    mcpReloadDeferred:
      'Este chat está ocupado: a alteração do MCP vale quando o turno dele terminar e o MCP recarregar, ou quando você reabrir o chat',
    mcpReloadUnavailable: servers => `Não conectou: ${servers}`,
    compactedTurnUnavailable:
      'Essa mensagem foi resumida quando o chat foi compactado, então não pode mais ser restaurada nem editada.',
    staleTurnUnavailable: 'Essa mensagem não está mais no histórico deste chat.',
    sessionCommands: ptSessionCommands,
    desktopCommands: ptDesktopCommands
  },
  keepAwakeOffer: {
    title: 'Seu computador dormiu enquanto o Hermes trabalhava',
    message:
      'O Hermes pode manter seu computador acordado enquanto uma tarefa roda. A tela ainda apaga e, na bateria, seu computador ainda pode dormir.',
    action: 'Manter acordado enquanto trabalha'
  },
  connectorOffer: {
    heading: 'Mantenha os seus apps conectados',
    body: 'Faça login com uma conta Nous gratuita para manter na sua conta os apps que você conectou, como Gmail ou Slack.'
  }
} satisfies Pick<
  Translations,
  'remoteDisplayBanner' | 'previewDraft' | 'butterbar' | 'promptNotices' | 'keepAwakeOffer' | 'connectorOffer'
>
