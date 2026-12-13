import type { KanbanCardItem, MemoryEntry, SkillDescriptor, ToolDescriptor } from "@/api/types";

export const DEFAULT_TOOL_CATALOG: ToolDescriptor[] = [
  {
    name: "terminal",
    toolset: "execution",
    description: "Run shell commands inside the configured terminal or sandbox backend.",
    risk: "high",
    requiresApproval: true,
    enabled: true,
  },
  {
    name: "read_file",
    toolset: "filesystem",
    description: "Inspect repository and workspace text files with line bounds.",
    risk: "low",
    requiresApproval: false,
    enabled: true,
  },
  {
    name: "write_file",
    toolset: "filesystem",
    description: "Create or patch files inside allowed workspace boundaries.",
    risk: "medium",
    requiresApproval: true,
    enabled: true,
  },
  {
    name: "web_fetch",
    toolset: "web",
    description: "Fetch remote documents through the SSRF-guarded HTTP client.",
    risk: "medium",
    requiresApproval: false,
    enabled: true,
  },
  {
    name: "browser_navigate",
    toolset: "browser",
    description: "Drive headless Chromium via CDP with SSRF and dialog guardrails.",
    risk: "medium",
    requiresApproval: true,
    enabled: true,
  },
  {
    name: "code_exec",
    toolset: "sandbox",
    description: "Execute isolated scripts inside the Hermes sandbox kernel.",
    risk: "high",
    requiresApproval: true,
    enabled: true,
  },
];

export const DEFAULT_SKILL_CATALOG: SkillDescriptor[] = [
  {
    name: "software-development",
    category: "Engineering",
    description: "Structured Rust/TypeScript refactoring, review, and test verification workflows.",
    triggers: ["/dev", "/review"],
    installed: true,
  },
  {
    name: "devops",
    category: "Operations",
    description: "Containerfile, CI pipeline, and Kubernetes diagnostics playbooks.",
    triggers: ["/ops", "/deploy"],
    installed: true,
  },
  {
    name: "research",
    category: "Analysis",
    description: "Multi-source technical synthesis with citation tracking.",
    triggers: ["/research"],
    installed: true,
  },
  {
    name: "autonomous-ai-agents",
    category: "Orchestration",
    description: "Subagent delegation, bounded turn budgets, and approval escalation rules.",
    triggers: ["/delegate"],
    installed: true,
  },
];

export const DEFAULT_MEMORY_PREVIEW: MemoryEntry[] = [
  {
    id: "mem-runtime",
    scope: "project",
    key: "gateway.protocol",
    summary: "Hermes gateway speaks JSON-RPC 2.0 (hermes-gateway-v1) and OpenAI SSE.",
    updatedAt: "Local preview",
  },
  {
    id: "mem-security",
    scope: "user",
    key: "security.approvals",
    summary: "High-risk tool invocations require interactive Approve Once / Session / Deny.",
    updatedAt: "Local preview",
  },
];

export const DEFAULT_KANBAN_PREVIEW: KanbanCardItem[] = [
  {
    id: "kb-1",
    title: "Verify gateway /healthz and bearer auth policy",
    column: "done",
    owner: "hermes-gateway",
    priority: "high",
  },
  {
    id: "kb-2",
    title: "Stream live agent turns & reasoning traces",
    column: "in_progress",
    owner: "hermes-web",
    priority: "high",
  },
  {
    id: "kb-3",
    title: "Review pending cron schedule runs",
    column: "review",
    owner: "hermes-cron",
    priority: "medium",
  },
  {
    id: "kb-4",
    title: "Audit installed workspace skills and triggers",
    column: "backlog",
    owner: "hermes-skills",
    priority: "low",
  },
];
