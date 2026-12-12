import { describe, expect, it } from "vitest";

import { cronDeliveryChoices } from "./cron-delivery-targets";
import type { CronDeliveryTarget } from "./api";

const target = (id: string): CronDeliveryTarget => ({
  id,
  name: id,
  home_target_set: true,
  home_env_var: null,
});

// The route lists the Inbox right after Local (#166753). A script-only job writes no run session
// for it to file, so the backend refuses that pair; the form must not offer it, and the Inbox is
// not a messaging platform, so it must not hide the "none configured" hint.
describe("cronDeliveryChoices", () => {
  it("offers the Inbox to an agent job", () => {
    const { targets } = cronDeliveryChoices([target("local"), target("inbox")], {
      noAgent: false,
      deliver: "local",
    });

    expect(targets.map((t) => t.id)).toEqual(["local", "inbox"]);
  });

  it("does not offer the Inbox to a script-only job", () => {
    const { targets } = cronDeliveryChoices([target("local"), target("inbox")], {
      noAgent: true,
      deliver: "local",
    });

    expect(targets.map((t) => t.id)).toEqual(["local"]);
  });

  it("keeps the Inbox on a script-only job that already delivers there", () => {
    const { targets } = cronDeliveryChoices([target("local"), target("inbox")], {
      noAgent: true,
      deliver: "inbox",
    });

    expect(targets.map((t) => t.id)).toEqual(["local", "inbox"]);
  });

  it("counts only messaging platforms for the none-configured hint", () => {
    expect(
      cronDeliveryChoices([target("local"), target("inbox")], { noAgent: false, deliver: "local" })
        .noMessagingPlatform,
    ).toBe(true);
    expect(
      cronDeliveryChoices([target("local"), target("inbox"), target("telegram")], {
        noAgent: false,
        deliver: "local",
      }).noMessagingPlatform,
    ).toBe(false);
  });
});
