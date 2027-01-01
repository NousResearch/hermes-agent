import { Box, Text, useInput, useStdout, wrapAnsi } from '@hermes/ink'
import { useEffect, useRef, useState } from 'react'

import { noSkillsInstalled } from '../app/userMessages.js'
import type { GatewayClient } from '../gatewayClient.js'
import { useT } from '../i18n/useT.js'
import { rpcErrorMessage } from '../lib/rpc.js'
import type { Theme } from '../theme.js'

import { OverlayHint, useOverlayKeys, windowItems, windowOffset } from './overlayControls.js'
import { chipRowProps } from './overlayPrimitives.js'
import { clampOverlayWidth } from './overlayPrimitives.js'

const VISIBLE = 12
const MIN_WIDTH = 40
const MAX_WIDTH = 90

export function SkillsHub({ gw, maxWidth, onClose, onReport, t }: SkillsHubProps) {
  const { list: L, skills: T } = useT().hubs
  const [skillsByCat, setSkillsByCat] = useState<Record<string, string[]>>({})
  const [selectedCat, setSelectedCat] = useState('')
  const [catIdx, setCatIdx] = useState(0)
  const [skillIdx, setSkillIdx] = useState(0)
  const [stage, setStage] = useState<'actions' | 'category' | 'skill'>('category')
  const [info, setInfo] = useState<null | SkillInfo>(null)
  const [installing, setInstalling] = useState(false)
  const [err, setErr] = useState('')
  const [loading, setLoading] = useState(true)

  // Ctrl+C closes the hub while an install runs: its late answer must not touch what the user opened since.
  const open = useRef(true)

  const { stdout } = useStdout()
  const terminalWidth = Math.max(1, (stdout?.columns ?? 80) - 6)
  const preferredWidth = Math.max(MIN_WIDTH, Math.min(MAX_WIDTH, terminalWidth))
  const width = clampOverlayWidth(preferredWidth, maxWidth)

  useEffect(() => {
    gw.request<{ skills?: Record<string, string[]> }>('skills.manage', { action: 'list' })
      .then(r => {
        setSkillsByCat(r?.skills ?? {})
        setErr('')
        setLoading(false)
      })
      .catch((e: unknown) => {
        setErr(rpcErrorMessage(e))
        setLoading(false)
      })
  }, [gw])

  useEffect(() => {
    open.current = true

    return () => {
      open.current = false
    }
  }, [])

  const cats = Object.keys(skillsByCat).sort()
  const skills = selectedCat ? (skillsByCat[selectedCat] ?? []) : []
  const skillName = skills[skillIdx] ?? ''

  const back = () => {
    if (stage === 'actions') {
      setStage('skill')
      setInfo(null)
      setErr('')

      return
    }

    if (stage === 'skill') {
      setStage('category')
      setSkillIdx(0)

      return
    }

    onClose()
  }

  useOverlayKeys({ disabled: installing, onBack: back, onClose })

  const inspect = (name: string) => {
    setInfo(null)
    setErr('')

    gw.request<{ info?: SkillInfo }>('skills.manage', { action: 'inspect', query: name })
      .then(r => setInfo(r?.info ?? { name }))
      .catch((e: unknown) => setErr(rpcErrorMessage(e)))
  }

  const install = (name: string) => {
    setInstalling(true)
    setErr('')

    // The name is looked up again and may answer from a hub, so the installer's report is handed on, not dropped.
    gw.request<{ installed?: boolean; log?: null | string; name?: string }>('skills.manage', {
      action: 'install',
      query: name
    })
      .then(r => {
        if (!open.current) {
          return
        }

        if (!r?.log) {
          return onClose()
        }

        // The pager scrolls by line, so wrap to the screen as it is now; borders and padding take 6 cells.
        const columns = Math.max(20, (stdout?.columns ?? 80) - 6)

        onReport(r.log.split('\n').flatMap(line => wrapAnsi(line, columns, { hard: true, trim: false }).split('\n')))
      })
      .catch((e: unknown) => setErr(rpcErrorMessage(e)))
      .finally(() => setInstalling(false))
  }

  useInput((ch, key) => {
    if (installing) {
      return
    }

    if (stage === 'actions') {
      if (key.return) {
        setStage('skill')
        setInfo(null)
        setErr('')

        return
      }

      if (ch.toLowerCase() === 'x' && skillName) {
        install(skillName)

        return
      }

      if (ch.toLowerCase() === 'i' && skillName) {
        inspect(skillName)
      }

      return
    }

    const count = stage === 'category' ? cats.length : skills.length
    const sel = stage === 'category' ? catIdx : skillIdx
    const setSel = stage === 'category' ? setCatIdx : setSkillIdx

    if (key.upArrow && sel > 0) {
      setSel(v => v - 1)

      return
    }

    if (key.downArrow && sel < count - 1) {
      setSel(v => v + 1)

      return
    }

    if (key.return) {
      if (stage === 'category') {
        const cat = cats[catIdx]

        if (!cat) {
          return
        }

        setSelectedCat(cat)
        setSkillIdx(0)
        setStage('skill')

        return
      }

      const name = skills[skillIdx]

      if (name) {
        setStage('actions')
        inspect(name)
      }

      return
    }

    const n = ch === '0' ? 10 : parseInt(ch, 10)

    if (!Number.isNaN(n) && n >= 1 && n <= Math.min(10, count)) {
      const next = windowOffset(count, sel, VISIBLE) + n - 1

      if (stage === 'category') {
        const cat = cats[next]

        if (cat) {
          setSelectedCat(cat)
          setCatIdx(next)
          setSkillIdx(0)
          setStage('skill')
        }

        return
      }

      const name = skills[next]

      if (name) {
        setSkillIdx(next)
        setStage('actions')
        inspect(name)
      }
    }
  })

  if (loading) {
    return <Text color={t.color.muted}>{T.loading}</Text>
  }

  if (err && stage === 'category') {
    return (
      <Box flexDirection="column" width={width}>
        <Text color={t.color.label}>{L.errorLine(err)}</Text>
        <OverlayHint t={t}>{T.hintCancel}</OverlayHint>
      </Box>
    )
  }

  if (!cats.length) {
    return (
      <Box flexDirection="column" width={width}>
        <Text color={t.color.muted}>{noSkillsInstalled()}</Text>
        <OverlayHint t={t}>{T.hintCancel}</OverlayHint>
      </Box>
    )
  }

  if (stage === 'category') {
    const rows = cats.map(c => T.categoryRow(c, skillsByCat[c]?.length ?? 0))
    const { items, offset } = windowItems(rows, catIdx, VISIBLE)

    return (
      <Box flexDirection="column" width={width}>
        <Text bold color={t.color.accent}>
          {T.title}
        </Text>

        <Text color={t.color.muted}>{T.selectCategory}</Text>
        {offset > 0 && <Text color={t.color.muted}>{L.moreAbove(offset)}</Text>}

        {items.map((row, i) => {
          const idx = offset + i

          return (
            <Text color={t.color.muted} {...chipRowProps(t, catIdx === idx)} key={row} wrap="truncate-end">
              {catIdx === idx ? '▸ ' : '  '}
              {i + 1}. {row}
            </Text>
          )
        })}

        {offset + VISIBLE < rows.length && (
          <Text color={t.color.muted}>{L.moreBelow(rows.length - offset - VISIBLE)}</Text>
        )}
        <OverlayHint t={t}>{T.hintCategory}</OverlayHint>
      </Box>
    )
  }

  if (stage === 'skill') {
    const { items, offset } = windowItems(skills, skillIdx, VISIBLE)

    return (
      <Box flexDirection="column" width={width}>
        <Text bold color={t.color.accent}>
          {selectedCat}
        </Text>

        <Text color={t.color.muted}>{T.skillCount(skills.length)}</Text>
        {!skills.length ? <Text color={t.color.muted}>{T.emptyCategory}</Text> : null}
        {offset > 0 && <Text color={t.color.muted}>{L.moreAbove(offset)}</Text>}

        {items.map((row, i) => {
          const idx = offset + i

          return (
            <Text color={t.color.muted} {...chipRowProps(t, skillIdx === idx)} key={row} wrap="truncate-end">
              {skillIdx === idx ? '▸ ' : '  '}
              {i + 1}. {row}
            </Text>
          )
        })}

        {offset + VISIBLE < skills.length && (
          <Text color={t.color.muted}>{L.moreBelow(skills.length - offset - VISIBLE)}</Text>
        )}
        <OverlayHint t={t}>{skills.length ? T.hintSkill : T.hintSkillEmpty}</OverlayHint>
      </Box>
    )
  }

  return (
    <Box flexDirection="column" width={width}>
      <Text bold color={t.color.accent}>
        {info?.name ?? skillName}
      </Text>

      <Text color={t.color.muted}>{info?.category ?? selectedCat}</Text>
      {info?.description ? <Text color={t.color.text}>{info.description}</Text> : null}
      {info?.path ? <Text color={t.color.muted}>{T.pathLine(info.path)}</Text> : null}
      {!info && !err ? <Text color={t.color.muted}>{T.loadingOne}</Text> : null}
      {err ? <Text color={t.color.label}>{L.errorLine(err)}</Text> : null}
      {installing ? <Text color={t.color.accent}>{T.installing}</Text> : null}

      <OverlayHint t={t}>{T.hintActions}</OverlayHint>
    </Box>
  )
}

interface SkillInfo {
  category?: string
  description?: string
  name?: string
  path?: string
}

interface SkillsHubProps {
  gw: GatewayClient
  maxWidth?: number
  onClose: () => void
  /** An install succeeded and the gateway sent what the installer printed: wrapped to the screen. */
  onReport: (lines: string[]) => void
  t: Theme
}
