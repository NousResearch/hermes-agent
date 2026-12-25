import type { ApprovalCopy } from './types_approval'

export const zhApproval: Partial<ApprovalCopy> = {
  gatewayDisconnected: 'Hermes 网关未连接',
  sendFailed: '无法发送审批响应',
  alreadyAnswered: '此请求已有答复，无法确认本次选择是否生效。',
  permanentUnconfirmed: '此请求已有答复，无法确认永久授权是否生效。',
  timedOutSystemLine:
    '审批已超时 — 命令未运行。请让 Hermes 重试，或在 设置 → 安全 → 审批超时 中提高上限。',
  run: '运行',
  command: '命令',
  moreOptions: '更多审批选项',
  allowSession: '允许本会话',
  alwaysAllowMenu: '始终允许…',
  jumpToApproval: '需要审批',
  reject: '拒绝',
  alwaysTitle: '始终允许此命令？',
  alwaysDescription: pattern =>
    `这会将“${pattern}”模式加入永久允许列表 (~/.hermes/config.yaml)。Hermes 对类似命令将不再询问，包括当前会话和未来会话。`,
  alwaysAllow: '始终允许',
  deny: '拒绝',
  allow: '允许',
  allowHint: '直到关闭沙盒',
  denyReason: '拒绝原因',
  denyReasonPlaceholder: '告诉 Hermes 原因（可选）',
  access: {
    title: '文件夹访问',
    readOnly: '只读',
    readWrite: '读写',
    timedOut: folder => `请求已超时 — 未授予对文件夹 ${folder} 的访问权限。请让 Hermes 重试。`,
    alwaysTitle: '始终允许此文件夹？',
    alwaysDescription: '该文件夹将加入此档案的沙盒。Hermes 在任何对话中都不会再询问。'
  },
  network: {
    title: '网站访问',
    timedOut: site => `请求已超时 — 未授予对 ${site} 的访问权限。请让 Hermes 重试。`,
    alwaysTitle: '始终允许此网站？',
    alwaysDescription: '该网站将加入此档案的允许网站。Hermes 在任何对话中都不会再询问。'
  },
  spoken: {
    asksCommand: who => `${who} 请求运行命令`,
    asksAccess: who => `${who} 请求访问文件夹`,
    asksNetwork: who => `${who} 请求访问网站`,
    position: (index, total) => `第 ${index} 个，共 ${total} 个`,
    needed: card => `需要批准：${card}`,
    runLasts: run => `“${run}”仅允许这一次。`,
    allowLasts: (allow, until) => `“${allow}”：${until}。`,
    approvedOnce: target => `已批准一次：${target}`,
    allowed: target => `已允许：${target}`,
    allowedSession: target => `本会话已允许：${target}`,
    alwaysAllowed: target => `始终允许：${target}`,
    rejected: target => `已拒绝：${target}`,
    denied: target => `已拒绝：${target}`
  },
  device: {
    badge: '你的电脑',
    badgeHint: '此操作在你的电脑上运行，而不是在智能体的机器上。',
    askTitle: (agent, machine) => `允许 ${machine} 上的 ${agent} 使用这台电脑吗？`,
    askBody:
      '它可以在这里运行命令、编辑文件和使用应用，仍需经过你平常的命令审批。选择“不允许”会为该智能体关闭此功能；之后可在它的页面重新开启。',
    askBodyUnsaved:
      '它可以在这里运行命令、编辑文件和使用应用，仍需经过你平常的命令审批。你的回答不会保存：“允许”适用于此聊天，“不允许”仅适用于本次请求。',
    allow: '允许',
    deny: '不允许',
    askFailed: '无法保存你的选择'
  },
  fileEdit: {
    title: '允许此文件更改？',
    partial: '此更改过长，无法完整显示：中间部分已省略。'
  },
  spend: {
    title: '开始生成这个付费视频吗？',
    timedOutSystemLine:
      '审批超时——视频未开始，也未扣费。如果仍需要，请让 Hermes 重试。'
  },
  schedule: {
    title: '安排此任务？',
    allowSession: '在此对话中允许',
    alwaysAllowMenu: '始终允许新任务…',
    alwaysTitle: '始终允许新的计划任务？',
    alwaysDescription:
      'Hermes 将不经询问直接创建计划任务。从 config.yaml 的 command_allowlist 中移除 cron_create 即可重新开启询问。',
    timedOutSystemLine:
      '审批已超时 — 任务未创建。请让 Hermes 重试，或在 设置 → 安全 → 审批超时 中提高上限。',
    editTitle: '修改此任务？',
    editTimedOutSystemLine:
      '审批已超时 — 任务未修改。请让 Hermes 重试，或在 设置 → 安全 → 审批超时 中提高上限。',
    batchTitle: '安排这些任务？',
    batchSelected: (kept: number, total: number) => `已选 ${kept}/${total}`,
    batchNone: '至少选择一个任务才能允许',
    savedJob: (name: string) => `已保存“${name}”`,
    undo: '撤销',
    undone: '已删除',
    undoFailed: '无法删除'
  },
  requestedBy: name => `提出请求的子代理：${name}`,
  requestedByMore: (name, more) => `${name}（另有 ${more} 个）`,
  runsOn: {
    device: '在你的电脑上运行',
    deviceHint: '通过此应用运行，在代理自己的机器或沙盒之外。只批准你希望在这台电脑上执行的操作。',
    ssh: '在代理的 SSH 主机上运行',
    docker: '在代理的 Docker 容器中运行',
    sandbox: '在代理的云沙盒中运行',
    other: name => `在代理的 ${name} 环境中运行`,
    agentHint: '可能影响挂载的文件。'
  },
  boundary: {
    hostLabel: '位置',
    toolHost: '智能体的工具主机',
    device: '你的电脑',
    availabilityLabel: '可用性',
    availability: { verified: '刚刚已验证', configured: '已配置，尚未检查', unavailable: '不可用', unknown: '未知' },
    unavailableNotice: '当前不可用。此命令不会运行，Hermes 也不会改在其他地方运行它。',
    filesLabel: '文件',
    files: { host: '那台机器的全部', device: '你的整台电脑', unknown: '未报告' },
    filesNone: '未挂载文件夹',
    filesMore: count => `另有 ${count} 个`,
    hostAccess: '已启用主机访问',
    networkLabel: '网络',
    network: { unrestricted: '无沙盒限制', on: '开启', off: '关闭', unknown: '未报告' },
    source: { verified: '已验证', configured: '已配置', unknown: '未知' }
  }
}
