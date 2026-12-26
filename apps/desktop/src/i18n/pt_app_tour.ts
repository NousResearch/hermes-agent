import type { Translations } from './types'

export const ptAppTour: Translations['appTour'] = {
  sessions: { title: 'Suas conversas', text: 'Toda conversa fica aqui. Pesquise, fixe ou reabra qualquer uma delas.' },
  composer: { title: 'Pergunte aqui', text: 'Diga o que você quer feito. Digite @ para trazer um arquivo.' },
  newSession: { title: 'Comece do zero', text: 'Uma nova sessão tem o próprio contexto. Use uma por tarefa.' },
  model: { title: 'Seletor de modelo', text: 'Escolhe qual modelo responde você.' },
  modelLocal: 'Este computador pode executar um localmente: Configurações > Provedores > Modelos locais.',
  capabilities: { title: 'Capacidades', text: 'Skills, ferramentas e plugins que o Hermes pode usar. Adicione mais aqui.' },
  messaging: { title: 'Mensageria', text: 'Acesse o Hermes pelo Telegram, Slack, Discord e mais.' },
  rightPane: { title: 'O painel de trabalho', text: 'Abre arquivos, terminal, revisão e o navegador do app à direita.' }
}
