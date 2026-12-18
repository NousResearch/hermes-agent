import type { GatewayHostTranslations } from './types_gateway_host'

// Settings → Gateways copy where the connection cannot change, spread into zh.ts.
export const zhGatewayHost: GatewayHostTranslations = {
  unavailableTitle: '网关设置不可用',
  unavailableDesc: '桌面 IPC 桥未暴露网关设置。',
  webappHostTitle: 'Hermes 主机',
  webappHostDesc:
    'Webapp 始终运行在提供它的 Hermes 主机上。下方已保存的连接是这台机器的列表，与 Hermes Desktop 应用共享；其他网关通过此主机访问。',
  webappOauthPaste: {
    title: '完成登录',
    description: '如果登录标签页停在无法打开的地址（此浏览器不在网关所在的机器上），请将该地址粘贴到这里。',
    placeholder: 'http://127.0.0.1:…/webapp/gateway-connections/oauth/callback?…',
    finish: '完成',
    failed: '无法完成登录'
  },
  webAccess: {
    title: '网页访问',
    intro: '用手机或其他电脑，以你的 Nous 账户登录并打开这台电脑上的 Hermes。登录的人可以在这台电脑上运行命令。',
    failed: '无法更改网页访问',
    running: '运行中',
    stopped: '已停止',
    starting: '正在启动',
    stopping: '正在停止',
    restartNeeded: '需要重启',
    unavailable: '不可用',
    notRunningDetail: '启动后即可从其他设备打开 Hermes。',
    needsNous: '请先在“提供商”中登录你的 Nous 账户。',
    runningLan: '在同一网络中的设备上打开此地址。',
    runningPublic: '通过你的网址提供服务。',
    runningLocal: '只有这台电脑可以打开。要从其他设备打开，请先停止，再重新启动。',
    pendingOn: '已保存。网关重启后将提供网页应用。',
    pendingOff: '已关闭，但网关在重启前仍会继续提供网页应用。',
    unavailableDetail: reason => `网关无法提供网页应用：${reason}`,
    restartBusy: '已保存。有对话正在进行，因此网关没有重启。对话结束后请选择“重启网关”。',
    restartFailed: '已保存，但网关无法重启。请选择“重启网关”重试。',
    restartFailedBecause: reason => `网关无法重启：${reason}`,
    startTimedOut: '网关未能在 90 秒内提供网页应用。',
    stopTimedOut: '网关未能在 90 秒内停止提供网页应用。',
    startStages: {
      preparing: '正在准备网页应用。构建可能需要几分钟。',
      building: '正在构建网页应用，可能需要几分钟。',
      registering: '正在为此地址设置 Nous 登录。',
      restarting: '正在重启网关以提供网页应用。'
    },
    startElapsed: time => `已用时 ${time}`,
    start: '启动',
    stop: '停止',
    restartGateway: '重启网关',
    modeLan: '当前网络',
    modeLanDetail: url => `你的 Wi-Fi 中的设备可打开 ${url}。仅在你信任的网络中使用。`,
    lanUnencrypted: '连接未加密：同一网络中的其他人可能读取你发送和接收的内容。',
    noLan: '这台电脑没有其他设备可以访问的网络地址。',
    modePublic: '我自己的网址',
    modePublicDetail: port => `你已有的 HTTPS 地址（例如 Tailscale Serve 或隧道），并转发到 http://127.0.0.1:${port}。`,
    multiAccount: providers =>
      `通过 ${providers} 登录可能允许多个账户进入。每个登录的人都以你的身份操作，使用相同的聊天、记忆、智能体和终端。请为每个人提供独立的配置文件或 Hermes 实例。`,
    multiAccountDocs: '每个 Hermes 只有一个所有者',
    viewers: {
      title: '已登录的设备',
      intro: '已登录此电脑 Web 应用的设备。将其中一台登出会结束它的访问并关闭它的打开连接；其他设备、它们正在运行的聊天以及此电脑保存的连接都会继续。',
      empty: '还没有设备登录。',
      failed: '无法加载已登录的设备。',
      account: (user, provider) => `${user} · 通过 ${provider} 登录`,
      lastContact: time => `最后活动 ${time}`,
      openConnections: count => `${count} 个打开的连接`,
      fullAccess: '以已登录账户身份完全访问',
      signedOut: '已登出',
      signOut: '登出',
      sharedLimit: provider => `通过 ${provider} 登录的设备共用一个凭据，因此无法单独登出其中一台。更换该凭据即可登出所有设备。`,
      confirmTitle: device => `登出 ${device}？`,
      confirmDescription: (device, user) => `${device}（${user}）会立即失去访问权限，其打开的连接会关闭。其他设备和正在运行的聊天会继续。它需要重新登录才能回来。`,
      revokeFailed: reason => `无法登出该设备：${reason}`,
      revoked: device => `已登出 ${device}`
    }
  },
  userDevice: {
    section: '你的电脑',
    title: '在此电脑上执行',
    description:
      '允许这个运行在另一台机器上的智能体在这台电脑上运行命令、读取和编辑文件以及使用应用。每个智能体有各自的设置。Hermes 的命令审批仍然适用。',
    overviewDescription: '在这台电脑上运行命令、编辑文件和使用应用',
    status: (os, shell) => `${os} · ${shell}`,
    noGitBash:
      '需要 Git for Windows 才能在此运行命令。请从 git-scm.com 安装，然后重启 Hermes。',
    computerUseOn: '电脑操控可用。',
    computerUseOff: '此电脑未安装电脑操控。',
    failed: '无法更改此设置',
    notAsked: '尚未询问：该智能体第一次想使用这台电脑时，Hermes 会先问你。'
  }
}
