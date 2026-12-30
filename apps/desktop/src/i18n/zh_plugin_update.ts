import type { TranslationOverrides } from './define-locale'

/** Chinese copy for the Plugins tab: updating an installed plugin and the folders it may use. */
export const zhPluginUpdate = {
  capabilitiesTitle: '主机能力',
  pinInspectionFailed: (pin, reason) => `无法检查提交 ${pin}：${reason}`,
  pinInspectionMismatch: pin => `尚未检查提交 ${pin}。请重新检查后再安装。`,
  reviewTitle: (count: number) => `${count} 个插件更新需要你审核`,
  reviewUpdates: '审核更新',
  reviewLater: '稍后',
  reviewSection: '等待你处理的更新',
  reviewNeeded: '此更新需要你审核。',
  reviewFailed: '此更新无法自动应用。',
  reviewNeedsHermes: '此更新需要更新版本的 Hermes。',
  updateToPin: (sha: string) => `更新到 ${sha}`,
  updateFailed: (name: string) => `无法更新 ${name}`,
  updateDesktopHalfFailed: (name: string, reason: string) => `${name} 已在 Hermes 中更新，但此应用中的页面未更新：${reason}`,
  updated: (name: string) => `${name} 已更新到当前目录固定提交。重启网关后生效。`,
  folderAccess: {
    title: '文件夹访问',
    hint: (name: string) => `${name} 可以读取和修改这些文件夹中的文件。撤销后立即生效。`,
    revoke: '撤销',
    revokeLabel: (path: string) => `撤销对 ${path} 的访问`,
    revoked: (name: string, path: string) => `${name} 已无法再使用 ${path}。`,
    revokeFailed: (name: string) => `无法撤销 ${name} 的文件夹访问`,
    pickerTitle: (name: string) => `为 ${name} 选择文件夹`,
    pickerButton: '允许访问',
    refusedProtected: (name: string) =>
      `${name} 不能使用该文件夹：其中包含 Hermes 的设置、密钥或插件数据。请选择不包含它们的文件夹。`,
    loadFailed: (name: string) => `无法加载与 ${name} 共享的文件夹。`
  },
  leftoverAccess: {
    title: '仍有已保存的访问权限',
    message: (name: string, ids: string) =>
      `${name} 已移除，但仍保存着以下插件 ID 的文件夹或页面访问权限：${ids}。没有已知的已安装插件在使用它。`,
    uncertain: '它可能属于其他插件。',
    clear: '清除访问权限',
    cleared: '已清除保存的访问权限。',
    clearFailed: '无法清除已保存的访问权限'
  }
} satisfies NonNullable<NonNullable<TranslationOverrides['skills']>['plugins']>
