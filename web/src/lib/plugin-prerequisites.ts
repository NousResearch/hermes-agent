import { api, type AgentPluginToggleResponse, type PluginPrerequisitePlan } from "@/lib/api";

/** The page copy this flow needs; optional keys fall back to English at the call site. */
export interface PluginPrerequisiteCopy {
  prerequisitesBody: (name: string, profileHome: string) => string;
  dependentsBody: (name: string, dependents: string, verb: "disable" | "remove") => string;
}

/** One line per required plugin: what happens to it, where it comes from and what it adds. */
export function prerequisitePlanLines(plan: PluginPrerequisitePlan): string[] {
  const steps = plan.steps.flatMap((step) => [
    step.action === "install"
      ? `• install ${step.key} @ ${step.pin.slice(0, 8)} + enable (required by ${step.required_by})`
      : `• enable ${step.key} (required by ${step.required_by})`,
    `    source: ${step.source}`,
    ...(step.adds ? [`    adds: ${step.adds}`] : []),
  ]);
  return plan.optional.length ? [...steps, `optional, left off: ${plan.optional.join(", ")}`] : steps;
}

type Verb = "enable" | "disable" | "remove";

const SENDERS: Record<Verb, (name: string, answer?: string | boolean) => Promise<AgentPluginToggleResponse>> = {
  enable: (name, answer) => api.enableAgentPlugin(name, typeof answer === "string" ? answer : undefined),
  disable: (name, answer) => api.disableAgentPlugin(name, answer === true),
  remove: (name, answer) => api.removeAgentPlugin(name, answer === true),
};

/** Turn a plugin on/off or remove it, asking each question the backend asks first: the plugins an enable
 *  also turns on (retried with that plan's approval), or the enabled plugins that require one being turned
 *  off or removed (retried confirmed). A plan that comes back changed is asked again; the same plan is not.
 *  ``undefined`` = the user said no and nothing changed. A first reply may be passed in (an install that
 *  placed the plugin but left it off until its prerequisites are approved). */
export async function runDashboardPluginToggle(
  name: string,
  verb: Verb,
  copy: PluginPrerequisiteCopy,
  ask: (message: string) => boolean = (message) => window.confirm(message),
  first?: AgentPluginToggleResponse,
): Promise<AgentPluginToggleResponse | undefined> {
  let answer: string | boolean | undefined;
  for (let reply = first ?? (await SENDERS[verb](name)); ; reply = await SENDERS[verb](name, answer)) {
    const plan = reply.prerequisites;
    if (verb === "enable" && reply.prerequisites_required && plan) {
      if (answer === plan.approval) return undefined;
      if (!ask([copy.prerequisitesBody(name, plan.profile_home), ...prerequisitePlanLines(plan)].join("\n"))) {
        return undefined;
      }
      answer = plan.approval;
      continue;
    }
    if (verb !== "enable" && reply.dependents?.length) {
      if (answer === true || !ask(copy.dependentsBody(name, reply.dependents.join(", "), verb))) return undefined;
      answer = true;
      continue;
    }
    return reply;
  }
}
