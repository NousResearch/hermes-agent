import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { confirm } from '@/store/confirm'
import { notify, notifyError } from '@/store/notifications'

interface DiagnosticsFacts {
  configPath: string
  fallbackNotice: null | string
  source: null | string
}

/**
 * The two controls that make a connection problem diagnosable without reading code:
 * copy one plain-text block (target, link type, which saved connection answered and how
 * long it took, then every candidate that failed) and reset the saved list to what the
 * installer shipped.
 *
 * Both live here rather than on each row because they describe the connection the app is
 * on, not one saved entry.
 */
export function ConnectionDiagnostics() {
  const [busy, setBusy] = useState<null | 'copy' | 'reset'>(null)
  const [facts, setFacts] = useState<DiagnosticsFacts | null>(null)

  const copy = async () => {
    const diagnose = window.hermesDesktop.connectionDiagnostics

    if (!diagnose) {
      notify({ title: '网页版不支持诊断信息', message: '请在桌面客户端里复制' })
      return
    }

    setBusy('copy')

    try {
      const result = await diagnose()
      await navigator.clipboard.writeText(result.text)
      setFacts({ configPath: result.configPath, fallbackNotice: result.fallbackNotice, source: result.source })
      notify({ title: '诊断信息已复制', message: '直接粘贴给支持同学即可' })
    } catch (error) {
      notifyError(error, '复制诊断信息失败')
    } finally {
      setBusy(null)
    }
  }

  const reset = async () => {
    const confirmed = await confirm({
      cancelLabel: '取消',
      confirmLabel: '恢复默认',
      description: '把连接列表恢复成安装包自带的那一条（默认网关），你自己新增的连接不会被删除。',
      destructive: true,
      title: '恢复默认连接？'
    })

    if (!confirmed) {
      return
    }

    const resetConnections = window.hermesDesktop.resetConnectionsToDefault

    if (!resetConnections) {
      notify({ title: '网页版不支持恢复默认', message: '请在桌面客户端里操作' })
      return
    }

    setBusy('reset')

    try {
      await resetConnections()
      notify({ title: '已恢复默认连接', message: '重启窗口后生效' })
    } catch (error) {
      notifyError(error, '恢复默认连接失败')
    } finally {
      setBusy(null)
    }
  }

  return (
    <div className='mb-3 flex flex-col gap-1.5'>
      <div className='flex flex-wrap items-center gap-2'>
        <Button disabled={busy !== null} onClick={copy} size='sm' variant='outline'>
          {busy === 'copy' ? '正在探测…' : '复制诊断信息'}
        </Button>
        <Button disabled={busy !== null} onClick={reset} size='sm' variant='ghost'>
          恢复默认连接
        </Button>
        {facts?.source ? (
          <span className='text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)'>
            当前可用：{facts.source}
          </span>
        ) : null}
      </div>
      {facts?.fallbackNotice ? (
        <p className='text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)'>{facts.fallbackNotice}</p>
      ) : null}
      {facts ? (
        <p className='break-all font-mono text-[length:var(--conversation-caption-font-size)] text-(--ui-text-quaternary)'>
          {facts.configPath}
        </p>
      ) : null}
    </div>
  )
}
