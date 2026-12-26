import type { BackupTransferTranslations } from './types_backup_transfer'

// Settings ▸ Backup & Transfer, composed by pt.ts as `settings.backup`.
export const ptBackupTransfer: BackupTransferTranslations = {
  intro: 'Salve este agente em um arquivo, ou copie os seus agentes para a sua máquina do Hermes Cloud.',
  backupCommand: 'Fazer backup deste agente',
  transferCommand: 'Transferir para o Hermes Cloud',
  backupTitle: 'Fazer backup deste agente',
  backupHelp:
    'Um único arquivo com tudo: todos os perfis, configurações, memória, skills, agendamentos, histórico de conversas e chaves. Mantenha-o privado.',
  unavailableHere:
    'Não disponível para este agente: as configurações dele ficam na configuração remota em vez de um arquivo de configurações na máquina dele, e o backup e a transferência copiam esse arquivo.',
  backup: 'Fazer backup',
  backupRunning: 'Fazendo backup…',
  backupSaved: 'Salvo.',
  backupKept: path => `Mantido no agente em ${path}`,
  backupFailed: 'O backup não foi concluído',
  transferTitle: 'Transferir para o Hermes Cloud',
  transferHelp:
    'Copie os seus agentes para a sua máquina do Hermes Cloud. Eles se juntam aos agentes que já estão lá; nada lá é substituído, e nada neste computador muda.',
  signInTitle: 'Fazer login no Hermes Cloud',
  signInHelp: 'Use a conta Nous à qual os seus agentes de nuvem pertencem.',
  signIn: 'Fazer login',
  allowAccessTitle: 'Permitir acesso às suas máquinas do Hermes Cloud',
  allowAccessHelp: 'Você está logado no Nous Portal. Permita que este Hermes abra as suas máquinas do Hermes Cloud uma vez, e elas aparecem aqui.',
  allowAccess: 'Permitir acesso às suas máquinas do Hermes Cloud',
  signInWebappHelp: 'Faça login no Nous Portal em Configurações ▸ Provedores, depois volte aqui.',
  openProviders: 'Abrir Provedores',
  pickOrg: 'Escolha uma equipe',
  chooseAgent: 'Escolha a máquina de nuvem',
  provisioning: 'Configurando…',
  down: 'Offline',
  noAgentsTitle: 'Nenhuma máquina de nuvem ainda',
  noAgentsHelp: 'Crie uma no Nous Portal, depois volte aqui.',
  openPortal: 'Abrir portal',
  newAgentTitle: 'Nova máquina de nuvem',
  machinesNotListed: 'Ainda não foi possível listar as suas máquinas de nuvem.',
  newAgentHelp: 'Crie uma no Nous Portal, depois volte aqui.',
  pitchTitle: 'Por que mudar para o Hermes Cloud?',
  pitchPoints: [
    'Sempre ligado: os seus agentes continuam trabalhando, respondendo e executando tarefas agendadas quando este computador está dormindo ou desligado.',
    'Integração perfeita no app móvel: converse com os mesmos agentes, com o histórico incluído, pelo celular.',
    'Os mesmos agentes em todo lugar: Desktop, web e celular conversam com um único lugar.',
    'Seu computador permanece como está: isso copia os seus agentes, não os tira de lá.'
  ],
  agentsTitle: 'Agentes a copiar',
  collision: (cloud, name) => `${cloud} já tem um agente chamado ${name}. Escolha um novo nome para este.`,
  invalidName: 'Use letras minúsculas, dígitos, - e _ (não “default”).',
  duplicateName: 'Outro agente aqui já usa este nome.',
  renameLabel: agent => `Novo nome para ${agent}`,
  copyAgents: (count, cloud) => `Copiar ${count} ${count === 1 ? 'agente' : 'agentes'} para ${cloud}`,
  botNote: agent =>
    `Bots de mensageria (Telegram, Discord…) chegam desligados no ${agent} e as tarefas agendadas chegam pausadas, para este computador continuar respondendo. Os logins ficam aqui: faça login de novo lá.`,
  cancel: 'Cancelar',
  stepBackup: 'Empacotando os seus agentes',
  stepUpload: 'Fazendo upload',
  stepRestore: agent => `Adicionando-os em ${agent}`,
  doneTitle: 'Copiado',
  doneAgents: (count, cloud) =>
    `${count} ${count === 1 ? 'agente está' : 'agentes estão'} agora no ${cloud}, ao lado dos que já estavam lá.`,
  signInsAgain: (providers, cloud) => `Faça login de novo no ${cloud} com ${providers}: os logins nunca saem deste computador.`,
  notAdded: (name, error) => `Não adicionado: ${name}. ${error}`,
  botsOff: (bots, agent) =>
    `${bots} chegaram desligados no ${agent}. Quando você estiver pronto, ative-os na página de Mensageria: desligados aqui, ligados lá.`,
  routinesPaused: (count, agent) =>
    `${count} ${count === 1 ? 'tarefa agendada chegou pausada' : 'tarefas agendadas chegaram pausadas'} no ${agent}, então cada uma ainda roda só aqui. Quando você estiver pronto, mova-as na página de Tarefas agendadas: pause aqui, retome lá.`,
  undo: 'Desfazer',
  undoing: 'Desfazendo…',
  openAgent: 'Abrir agente',
  undoneTitle: 'Desfeito',
  undoneHelp: agent => `Os agentes que esta transferência adicionou em ${agent} são removidos. Nada mais lá mudou.`,
  startAgain: 'Começar de novo',
  errorTitle: 'A transferência parou',
  sourceChanged: 'O endereço de origem mudou ou não pôde ser verificado. Comece de novo para confirmar a origem antes de transferir.',
  partialHelp: agent => `Alguns agentes já podem estar em ${agent}. Desfazer remove os que esta transferência adicionou.`,
  retry: 'Tentar de novo'
}
