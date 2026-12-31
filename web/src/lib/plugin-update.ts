import { api, type AgentPluginScanFinding, type AgentPluginUpdateResponse } from "@/lib/api";
import type { AgentPluginUpdateOptions } from "@/lib/api-plugins";

/** The page copy this flow needs; optional keys fall back to English at the call site. */
export interface PluginUpdateCopy {
  consentBody: (name: string, sha: string) => string;
  scanBody: (name: string, count: number) => string;
  scanBlocked: (name: string) => string;
}

const SEVERITY_ORDER = ["critical", "high", "medium", "low"];
const FINDINGS_SHOWN = 8;

const severityRank = (severity: string) => {
  const rank = SEVERITY_ORDER.indexOf(severity);
  return rank === -1 ? SEVERITY_ORDER.length : rank;
};

/** One line per finding, worst first, capped so a native confirm stays readable. */
export function scanFindingLines(findings: AgentPluginScanFinding[]): string[] {
  const sorted = [...findings].sort((a, b) => severityRank(a.severity) - severityRank(b.severity));
  const lines = sorted
    .slice(0, FINDINGS_SHOWN)
    .map((f) => `${f.severity.toUpperCase()}  ${f.file}:${f.line}  ${f.description || f.category}`);
  return sorted.length > FINDINGS_SHOWN ? [...lines, `+${sorted.length - FINDINGS_SHOWN}`] : lines;
}

interface Question {
  message: string;
  /** The options for the retry once the user agreed. */
  retry: AgentPluginUpdateOptions;
}

/** What the backend asks after an attempt with `options`, or null when the answer is final. A yes covers
 *  the commit it was given for: a source that moved is a new question. */
function nextQuestion(
  name: string,
  copy: PluginUpdateCopy,
  res: AgentPluginUpdateResponse,
  options: AgentPluginUpdateOptions,
): Question | null {
  const answeredCommit = options.approval?.revision;
  if (res.consent_required && (res.update_review || !options.acceptCapabilities)) {
    const message = [copy.consentBody(name, (res.sha ?? "").slice(0, 8)), ...(res.delta_lines ?? [])].join("\n");
    if (!res.update_review) return { message, retry: { ...options, acceptCapabilities: true } };
    const { delta_lines: _shown, ...approval } = res.update_review;
    return { message, retry: { approval, force: options.force && answeredCommit === approval.revision } };
  }
  const scanAnswered = options.force && (!res.sha || res.sha === answeredCommit);
  if (res.scan_blocked && res.scan_verdict === "caution" && !scanAnswered) {
    const findings = res.scan_findings ?? [];
    return {
      message: [copy.scanBody(name, findings.length), ...scanFindingLines(findings)].join("\n"),
      retry: res.sha ? { approval: { revision: res.sha }, force: true } : { ...options, force: true },
    };
  }
  return null;
}

/** Update one plugin, asking before each override the backend asks for: what the update adds, installs or
 *  turns on, or new code the security scan rated caution. Resolves true only when the update applied, with
 *  what the user should still know passed to `warn`; throws on a refusal (a dangerous verdict included). */
export async function runDashboardPluginUpdate(
  name: string,
  copy: PluginUpdateCopy,
  ask: (message: string) => boolean = (message) => window.confirm(message),
  warn: (warnings: string[]) => void = () => undefined,
): Promise<boolean> {
  let options: AgentPluginUpdateOptions = { acceptCapabilities: false, force: false };
  for (;;) {
    const res = await api.updateAgentPlugin(name, options);
    const question = nextQuestion(name, copy, res, options);
    if (question) {
      if (!ask(question.message)) return false;
      options = question.retry;
      continue;
    }
    if (res.scan_blocked) throw new Error(copy.scanBlocked(name));
    if (!res.ok) throw new Error(res.error ?? name);
    if (res.warnings?.length) warn(res.warnings);
    return true;
  }
}
