import type { TranslationOverrides } from './define-locale'

/** Chinese copy for the Plugins tab: updating an installed plugin and the folders it may use. */
export const zhPluginUpdate = {
  capabilitiesTitle: '主机能力',
  pinInspectionFailed: (pin, reason) => `无法检查提交 ${pin}：${reason}`,
  pinInspectionMismatch: pin => `尚未检查提交 ${pin}。请重新检查后再安装。`,
  updateToPin: (sha: string) => `更新到 ${sha}`,
  updateFailed: (name: string) => `无法更新 ${name}`,
  updateDesktopHalfFailed: (name: string, reason: string) => `${name} 已在 Hermes 中更新，但此应用中的页面未更新：${reason}`,
  updated: (name: string) => `${name} 已更新到当前目录固定提交。重启网关后生效。`,
  folderAccess: {
    title: '文件夹访问',
    hint: (name: string) =>
      `${name} 可以读取和修改这些文件夹中的文件，但下方每个文件夹排除的内容除外。撤销后立即生效。`,
    revoke: '撤销',
    revokeLabel: (path: string) => `撤销对 ${path} 的访问`,
    revoked: (name: string, path: string) => `${name} 已无法再使用 ${path}。`,
    revokeFailed: (name: string) => `无法撤销 ${name} 的文件夹访问`,
    excludedLabel: '已排除：',
    excludedReasonSensitive: '密钥或凭据',
    excludedReasonProtected: '文件访问受限',
    excludedMore: (count: number) => `另有 ${count} 项`,
    excludedNone: '本次检查未发现被排除的路径。',
    excludedTruncated: '只检查了此文件夹的一部分；相同的规则仍适用于其中的所有内容。',
    excludedLoadFailed: '无法检查此文件夹排除了哪些内容。',
    enforcementScope: (name: string) =>
      `这些限制仅在 ${name} 通过其文件夹访问权限打开文件时生效。${name} 自身的代码未被沙盒隔离，不受这些限制约束。`,
    pickerTitle: (name: string) => `为 ${name} 选择文件夹`,
    pickerButton: '允许访问',
    refusedProtected: (name: string) =>
      `${name} 不能使用该文件夹：其中包含 Hermes 的设置、密钥或插件数据。请选择不包含它们的文件夹。`,
    loadFailed: (name: string) => `无法加载与 ${name} 共享的文件夹。`
  }
} satisfies NonNullable<NonNullable<TranslationOverrides['skills']>['plugins']>
