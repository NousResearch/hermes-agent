import type { CronDeliveryTarget } from "./api";

/** Built-in targets that are not messaging platforms (no home channel, nothing to configure). */
const BUILT_IN_TARGETS = new Set(["local", "inbox"]);

/**
 * What a cron form offers from GET /api/cron/delivery-targets. The Inbox files a run's own
 * session, which a script-only (no_agent) job never writes, so it is offered to agent jobs only;
 * a job already delivering there keeps it listed so the edit can change it. The "none
 * configured" hint counts messaging platforms only.
 */
export function cronDeliveryChoices(
  targets: CronDeliveryTarget[],
  { noAgent, deliver }: { noAgent: boolean; deliver: string },
): { targets: CronDeliveryTarget[]; noMessagingPlatform: boolean } {
  return {
    targets: targets.filter(
      (target) => target.id !== "inbox" || !noAgent || deliver === "inbox",
    ),
    noMessagingPlatform: targets.every((target) => BUILT_IN_TARGETS.has(target.id)),
  };
}
