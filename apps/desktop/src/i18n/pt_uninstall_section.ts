import type { UninstallSectionTranslations } from './types_uninstall_section'

// Settings > About > Uninstall, composed by pt.ts as `settings.uninstallSection`.
export const ptUninstallSection: UninstallSectionTranslations = {
  dangerZone: 'Zona de perigo',
  checkingInstalled: 'Verificando o que está instalado…',
  uninstallHermes: 'Desinstalar o Hermes',
  managedBody: 'Esta instalação é gerenciada pelo seu sistema, então o Hermes não pode se remover.',
  dataKept: path => `Sua configuração, seus chats e segredos ficam em ${path}. Remover o app não os apaga.`,
  openAppsSettings: 'Abrir as configurações de Apps',
  chooseHowMuch:
    'Escolha quanto remover. O app fecha para concluir o trabalho; reabra o instalador quando quiser para voltar.',
  confirmUninstall: 'Confirmar desinstalação',
  confirmBody: what => `Isso remove ${what}. Não dá para desfazer.`,
  appLabel: 'App:',
  couldNotStart: 'A desinstalação não pôde começar.',
  uninstalling: 'Desinstalando…',
  yesUninstall: 'Sim, desinstalar',
  options: {
    gui: {
      title: 'Desinstalar apenas a GUI de chat',
      description: 'Remove este app desktop. O agente Hermes, sua configuração e seus chats permanecem.',
      consequence: 'a GUI de chat desktop (este app e seus dados)'
    },
    lite: {
      title: 'Desinstalar GUI + agente, manter meus dados',
      description: 'Remove o app e o agente Hermes, mas mantém configuração, chats e segredos para uma reinstalação futura.',
      consequence: 'a GUI de chat e o agente Hermes (configuração, chats e segredos são mantidos)'
    },
    full: {
      title: 'Desinstalar tudo',
      description: 'Remove o app, o agente e todos os dados do usuário — configuração, chats, jobs agendados, segredos, logs.',
      consequence: 'TUDO — a GUI de chat, o agente Hermes e toda a sua configuração, chats, segredos e logs'
    }
  }
}
