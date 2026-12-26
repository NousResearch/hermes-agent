import type { FirstRunCopy } from './types_first_run'

export const ptFirstRun: FirstRunCopy = {
  guide: {
    title: 'Configure seu agente',
    resume: 'Retomar configuração',
    upgradeRequired:
      'O Hermes nesta máquina precisa de uma atualização para a configuração sem sessão. Nessa máquina, execute hermes update, reinicie o Hermes e tente novamente. Seus chats permanecem intactos.',
    intro: 'Algumas preferências opcionais e depois o seu chat normal. A configuração nunca cria uma conversa.',
    appearance: 'Aparência',
    model: 'Escolha um modelo',
    ready: 'Seu modelo está pronto.',
    providerNeeded: 'Conecte um provedor ou use o modelo gratuito antes de enviar uma mensagem.',
    freeModel: 'Usar modelo gratuito',
    freeUnavailable: 'O modelo gratuito não está disponível aqui. Conecte um provedor ou escolha um depois.',
    providers: 'Conectar um provedor',
    finish: 'Concluir configuração',
    skip: 'Pular configuração',
    back: 'Voltar',
    check: 'Verificar disponibilidade',
    checking: 'Verificando…',
    privacy: 'Compartilhar métricas de uso é opcional.'
  },
  beats: {
    name: 'Nome',
    theme: 'Cor de destaque',
    layout: 'Layout',
    connectors: 'Apps',
    plugins: 'Plugins',
    tour: 'Tour',
    build: 'Primeira tarefa'
  },
  namePlaceholder: 'Seu nome',
  useName: name => `Usar “${name}”`,
  install: 'Instalar',
  installed: 'Instalado',
  loading: 'Carregando…',
  noPlugins: 'Nenhum plugin para mostrar agora.',
  noneChosen: 'Nenhum',
  noAnswer: 'Sem resposta',
  answerRefused: 'Resposta não aceita',
  tours: {
    quick: 'Tour rápido',
    full: 'Me mostre tudo',
    skip: 'Pular, vamos construir algo'
  },
  skippedAll: 'Configuração pulada',
  skip: 'Pular configuração',
  skipTip: 'Encerra a configuração guiada e abre um novo chat.',
  skipFailed: 'Não foi possível pular a configuração',
  slashOffTitle: 'Comandos com barra ficam desativados durante a configuração',
  slashOffBody: 'Eles funcionam normalmente quando a configuração terminar.',
  localModel: {
    title: 'Este computador pode rodar um modelo localmente',
    text: (model, size) =>
      `${model} (${size}) é compatível com o seu hardware. Roda de graça, e seus chats ficam neste computador.`,
    setUp: 'Configurar',
    notNow: 'Agora não'
  },
  intro: {
    greeting: 'Oi, eu sou o Hermes.',
    plan: 'Vamos deixar tudo pronto para você. Depois faremos algo legal.'
  },
  rerun: {
    title: 'Executar o onboarding novamente',
    description: 'Abre um novo chat de configuração que percorre as etapas da primeira execução com seu modelo atual.',
    action: 'Executar novamente',
    failed: 'Não foi possível iniciar o onboarding'
  }
}
