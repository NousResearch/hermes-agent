// Notification settings copy used when the desktop locale loads.
export const ptNotifications = {
  title: 'Notificações',
  intro: 'Notificações do sistema operacional (não toasts dentro do app). Por dispositivo.',
  enableAll: 'Ativar notificações',
  enableAllDesc: 'Desativado silencia todas as notificações abaixo.',
  focusedHint: 'Alertas de conclusão só disparam quando o Hermes está em segundo plano.',
  kinds: {
    approval: {
      label: 'Aprovação necessária',
      description: 'Um comando está esperando você aprovar ou rejeitar.'
    },
    input: {
      label: 'Entrada necessária',
      description: 'O Hermes fez uma pergunta ou precisa de uma senha ou segredo.'
    },
    turnDone: {
      label: 'Resposta pronta',
      description: 'Um turno terminou enquanto o Hermes estava em segundo plano.'
    },
    turnError: {
      label: 'Falha no turno',
      description: 'Erros de turno em segundo plano.'
    },
    backgroundDone: {
      label: 'Tarefa em segundo plano concluída',
      description: 'Um comando de terminal em segundo plano foi concluído.'
    },
    inbox: {
      label: 'Resultados de jobs agendados',
      description: 'Um job agendado terminou e o resultado dele está na caixa de entrada.'
    },
    credits: {
      label: 'Alertas de créditos',
      description: 'O acesso a créditos foi pausado ou restaurado.'
    },
    plugin: {
      label: 'Notificações de plugins',
      description: 'Um plugin do desktop enviou uma notificação enquanto o Hermes estava em segundo plano.'
    }
  },
  browserPermission: {
    title: 'Notificações do navegador',
    allow: 'Permitir',
    states: {
      default:
        'Mostra alertas deste navegador enquanto a aba está em segundo plano. Até você permitir, apenas o título da aba pisca.',
      granted: 'Permitido. Os alertas aparecem enquanto esta aba está em segundo plano; o título da aba também pisca.',
      denied: 'Bloqueado nas configurações de site deste navegador. O título da aba ainda pisca.',
      insecure: 'Precisa de HTTPS, como o Tailscale serve. Em HTTP puro, o título da aba ainda pisca.',
      unsupported: 'Este navegador não consegue mostrar notificações. O título da aba ainda pisca.'
    }
  },
  phonePresence: {
    title: 'Este computador para as notificações do celular',
    description: 'O que esta janela diz ao Hermes sobre você estar aqui. Um plugin de notificação do celular decide o que fazer com isso.',
    unsupported: 'As notificações do celular não são afetadas pela atividade neste backend.',
    disconnected: 'Não conectado.',
    watchingComputer: (time: string) => `Enquanto uma conversa estiver aberta nesta janela, o Hermes é avisado de quando você usou este computador pela última vez. Última entrada há ${time}.`,
    watchingWindow: (time: string) => `Enquanto uma conversa estiver aberta nesta janela, o Hermes é avisado de quando você usou esta janela pela última vez. Última entrada há ${time}.`,
    watchingWindowNoInput: 'Enquanto uma conversa estiver aberta nesta janela, o Hermes é avisado de quando você usou esta janela pela última vez. Nenhuma entrada vista ainda.'
  },
  test: 'Enviar notificação de teste',
  testTitle: 'Hermes',
  testBody: 'As notificações estão funcionando.',
  testSent: 'Teste enviado. Se nada aparecer, verifique as permissões de notificação do seu sistema operacional e o Foco/Não Perturbe.',
  testUnsupported: 'Este sistema não suporta notificações nativas.',
  muteSoundsTitle: 'Silenciar sons da interface',
  muteSoundsDesc:
    'Silencia as dicas automáticas de conclusão, wake-word e pensamento, o feedback háptico e os sons de notificação do sistema operacional. Prévias de som e respostas faladas continuam tocando.',
  completionSoundTitle: 'Som de Conclusão',
  completionSoundDesc: 'Toca quando um turno do agente termina. Escolha um preset e ouça uma prévia aqui.',
  completionSoundPreview: 'Prévia',
  completionSoundVolumeTitle: 'Volume do som de conclusão',
  completionSoundVolumeDesc: 'Ajusta o volume com que o som de conclusão de fim de turno toca.'
}
