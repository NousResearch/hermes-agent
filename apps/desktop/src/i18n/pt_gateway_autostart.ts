import type { GatewayAutostartCopy } from './types_gateway_autostart'

export const ptGatewayAutostart: GatewayAutostartCopy = {
  sectionTitle: 'Inicialização',
  title: 'Executar o Hermes em segundo plano no login',
  tooltip:
    'Rotinas e conexões de telefone funcionam sem abrir o app. Se isto estiver desativado, abra o Hermes depois de fazer login para usá-las.',
  changeLater: 'Você pode mudar isso a qualquer momento em Configurações → Gateway.',
  infoLabel: 'Sobre executar o Hermes em segundo plano',
  status: {
    updating: 'Atualizando…',
    activeLaunchd: 'Ativo · LaunchAgent do macOS',
    activeSystemd: 'Ativo · serviço systemd do usuário',
    activeWindows: 'Ativo · inicialização no login do Windows',
    activeGeneric: 'Ativo · serviço de login instalado'
  },
  applyFailed: 'Não foi possível ativar a execução em segundo plano. Você pode mudar isso depois nas Configurações.',
  loadFailed: 'Não foi possível ler a configuração de segundo plano',
  saveFailed: 'Não foi possível alterar a configuração de segundo plano',
  unavailable: {
    managed: 'A configuração do seu sistema controla isso, então o Hermes não pode alterá-lo aqui.',
    aliasUnavailable:
      'Ative o alias de execução do app Hermes em Configurações do Windows > Apps > Configurações avançadas de aplicativos > Aliases de execução de aplicativo, e tente novamente.',
    container: 'Não disponível quando o Hermes roda em um container.',
    unsupported: 'Este computador não consegue executar o Hermes em segundo plano no login.'
  }
}
