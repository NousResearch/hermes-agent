import { Badge } from "@nous-research/ui/ui/components/badge";
import type { MemoryProviderConfig } from "@/lib/api-types";
import { isNotActiveYet, needsCredentials, type MemoryProviderInfo } from "@/lib/memory-provider-setup";

const MEMORY_STATUS_LABEL: Record<MemoryProviderInfo["status"], string> = {
  ready: "ready",
  needs_config: "needs setup",
  unavailable: "unavailable",
  missing: "missing",
};

const MEMORY_STATUS_TONE: Record<MemoryProviderInfo["status"], "success" | "warning" | "destructive" | "secondary"> = {
  ready: "success",
  needs_config: "warning",
  unavailable: "destructive",
  missing: "destructive",
};

export function MemoryStatusBadge({ provider }: { provider?: MemoryProviderInfo | null }) {
  if (!provider) return null;
  if (isNotActiveYet(provider)) return <Badge tone="secondary">not active yet</Badge>;
  return <Badge tone={MEMORY_STATUS_TONE[provider.status]}>{MEMORY_STATUS_LABEL[provider.status]}</Badge>;
}

export function MemoryCredentialsNote({
  config,
  provider,
  values,
}: {
  config: MemoryProviderConfig | null;
  provider?: MemoryProviderInfo | null;
  values: Record<string, unknown>;
}) {
  if (!provider || !needsCredentials(provider, config, values)) return null;
  return (
    <p className="border border-warning/50 px-3 py-2 text-xs text-warning">
      Provider dependencies are installed. Add the required credentials or self-hosted URL below, then save the provider.
    </p>
  );
}
