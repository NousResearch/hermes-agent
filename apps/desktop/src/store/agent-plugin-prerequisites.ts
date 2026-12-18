import type { PluginPrerequisitePlan } from '@hermes/shared'

import { runtimeTranslations } from '@/i18n'
import { confirm } from '@/store/confirm'

/**
 * The two questions `plugins.manage` asks before it changes a plugin other plugins depend on
 * (`hermes_cli/plugin_prerequisites.py`). The backend changes nothing until the client answers:
 * a turn-on whose required plugins are off returns their plan (retry with its `approval`), and a
 * turn-off or uninstall of a plugin others require returns those `dependents` (retry with
 * `confirm_dependents`).
 */

const copy = () => runtimeTranslations().skills.plugins

/** One line per required plugin: what happens to it, where it comes from, what it adds. */
export function prerequisitePlanLines(plan: PluginPrerequisitePlan): string[] {
  const p = copy()

  const steps = plan.steps.flatMap(step => [
    step.action === 'install'
      ? p.prerequisiteInstall(step.key, step.pin.slice(0, 8), step.required_by)
      : p.prerequisiteEnable(step.key, step.required_by),
    `  ${p.prerequisiteSource(step.source)}`,
    ...(step.adds ? [`  ${p.prerequisiteAdds(step.adds)}`] : [])
  ])

  return plan.optional.length ? [...steps, p.prerequisitesOptional(plan.optional.join(', '))] : steps
}

/** Ask before a plugin is turned on together with the plugins it requires. */
export function confirmPrerequisites(name: string, plan: PluginPrerequisitePlan): Promise<boolean> {
  const p = copy()

  return confirm({
    confirmLabel: p.prerequisitesConfirm,
    description: [p.prerequisitesBody(name, plan.profile_home), ...prerequisitePlanLines(plan)].join('\n'),
    title: p.prerequisitesTitle(name)
  })
}

/** Ask before turning off or uninstalling a plugin that plugins which are on require. */
export function confirmDependents(name: string, dependents: string[], verb: 'disable' | 'remove'): Promise<boolean> {
  const p = copy()

  return confirm({
    confirmLabel: verb === 'remove' ? p.dependentsRemoveConfirm : p.dependentsDisableConfirm,
    description: p.dependentsBody(name, dependents.join(', ')),
    destructive: true,
    title: p.dependentsTitle(name, verb)
  })
}

/** The reply fields the two questions ride on. */
export interface PrerequisiteReplyFields {
  prerequisites_required?: boolean | null
  prerequisites?: PluginPrerequisitePlan | null
  prerequisites_enabled?: string[] | null
  dependents?: string[] | null
}

/**
 * Send one `plugins.manage` action until the backend stops asking. `undefined` = the user said no
 * (nothing changed); otherwise the final reply. A plan the user already approved that comes back
 * unchanged is not asked twice; a plan that grew (a catalog prerequisite revealed its own) is.
 */
export async function withPrerequisiteAnswers<T extends PrerequisiteReplyFields>(
  name: string,
  verb: 'disable' | 'enable' | 'remove',
  send: (answers: Record<string, unknown>) => Promise<T>
): Promise<T | undefined> {
  let answers: Record<string, unknown> = {}

  for (;;) {
    const reply = await send(answers)
    const plan = reply?.prerequisites

    if (verb === 'enable' && reply?.prerequisites_required && plan) {
      if (answers.approve_prerequisites === plan.approval || !(await confirmPrerequisites(name, plan))) {
        return undefined
      }

      answers = { approve_prerequisites: plan.approval }

      continue
    }

    if (verb !== 'enable' && reply?.dependents?.length) {
      if (answers.confirm_dependents || !(await confirmDependents(name, reply.dependents, verb))) {
        return undefined
      }

      answers = { confirm_dependents: true }

      continue
    }

    return reply
  }
}
