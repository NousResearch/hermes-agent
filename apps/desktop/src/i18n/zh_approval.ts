import type { ApprovalCopy } from './types_approval'

export const zhApproval: Partial<ApprovalCopy> = {
  gatewayDisconnected: 'Unitalk 网关未连接',
  sendFailed: '无法发送审批响应',
  run: '运行',
  command: '命令',
  moreOptions: '更多审批选项',
  allowSession: '允许本会话',
  alwaysAllowMenu: '始终允许…',
  jumpToApproval: '需要审批',
  reject: '拒绝',
  alwaysTitle: '始终允许此命令？',
  alwaysDescription: pattern =>
    `这会将“${pattern}”模式加入永久允许列表 (~/.hermes/config.yaml)。Unitalk 对类似命令将不再询问，包括当前会话和未来会话。`,
  alwaysAllow: '始终允许',
  deny: '拒绝',
  allow: '允许',
  allowHint: '直到关闭沙盒',
  denyReason: '拒绝原因',
  denyReasonPlaceholder: '告诉 Unitalk 原因（可选）',
  access: {
    title: '文件夹访问',
    readOnly: '只读',
    readWrite: '读写',
    timedOut: folder => `请求已超时 — 未授予对文件夹 ${folder} 的访问权限。请让 Unitalk 重试。`,
    alwaysTitle: '始终允许此文件夹？',
    alwaysDescription: '该文件夹将加入此档案的沙盒。Unitalk 在任何对话中都不会再询问。'
  },
  network: {
    title: '网站访问',
    timedOut: site => `请求已超时 — 未授予对 ${site} 的访问权限。请让 Unitalk 重试。`,
    alwaysTitle: '始终允许此网站？',
    alwaysDescription: '该网站将加入此档案的允许网站。Unitalk 在任何对话中都不会再询问。'
  }
}
