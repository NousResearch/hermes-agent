import type { Translations } from './types'

export const ptSharedMetrics: Translations['sharedMetrics'] = {
  consentTitle: 'Compartilhar estatísticas de uso?',
  dialogTitle: 'Estatísticas de uso',
  consentBody:
    'O Hermes pode contar como você o usa: duração das sessões, quais modelos e ferramentas rodam e quando algo falha. Ele nunca registra suas mensagens, arquivos, caminhos nem texto de erros.',
  whatIsCollected: 'O que é contado',
  collectedActivity: 'Sessões: duração, resultado, tipo de erro, tempo ativo por dia',
  collectedModels: 'Modelos, totais de tokens, rotas de Welcome ou Portal, retentativas e fallbacks. Também: o que disparou instalações, tarefas interrompidas e status de entrega de métricas',
  collectedNames: 'Funcionalidades: ferramentas integradas, comandos e áreas do app usados, configurações alteradas ou desativadas. Layout diário: interface clássica ou redesenhada, estilo salvo da sidebar, densidade da interface e da lista de chats (incluindo os padrões). Testes de funcionalidades: uma instalação nova que compartilha pode receber uma funcionalidade depois das outras, e em qual metade ela está é contado',
  collectedMilestones: 'Configuração: quais etapas foram concluídas, conexões de provedores, quantos skills, plugins e jobs',
  collectedReliability: 'Saúde do app: travamentos, velocidade de início e de resposta, atualizações, conexões de mensageria, quantos gateways de cada tipo você conecta, como eles fazem login e iniciam, e se a conexão funciona',
  collectedUsage: 'Qualidade do agente: edições perdidas, chamadas de ferramenta quebradas, loops travados, custo por tarefa',
  collectedMachine: 'Máquina: sistema operacional, faixa de RAM, tipo de GPU, versão do Hermes, uso de modelos locais',
  sending:
    'Se você compartilhar, o Hermes envia estatísticas para a Nous uma vez por dia com um ID aleatório para este perfil. Exceto um aviso único de que o Hermes foi instalado, estatísticas de antes da sua adesão nunca são enviadas. Mude isso quando quiser em Configurações.',
  readDocs: 'Ler todos os detalhes',
  share: 'Compartilhar com a Nous',
  off: 'Não, obrigado',
  saveFailed: 'Não foi possível salvar sua escolha',
  sendLabel: 'Compartilhar estatísticas de uso com a Nous',
  sendDesc:
    'Apenas contagens, enviadas uma vez por dia com um ID aleatório para este perfil. Nunca suas mensagens, arquivos, caminhos nem texto de erros.',
  unavailable: 'Atualize o backend do Hermes para mudar esta configuração.',
  stripBody: 'Apenas contagens. Nunca suas mensagens nem arquivos.',
  stripReaskBody: 'Perguntando mais uma vez: uma versão anterior podia salvar “Não, obrigado” antes de você ver isto.',
  stripChoices: { share: 'Compartilhar com a Nous', off: 'Não, obrigado' },
  stripDetails: 'Detalhes'
}
