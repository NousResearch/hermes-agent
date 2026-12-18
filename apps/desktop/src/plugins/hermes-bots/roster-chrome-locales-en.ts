export interface RosterChromeMessages {
  title: string
  toastsOn: string
  toastsOff: string
  newMenu: string
  filter: string
  filtersActive: (count: number) => string
  allGateways: string
  currentGateway: string
  hidden: string
}

export const ROSTER_CHROME_EN: RosterChromeMessages = {
    title: "Bots",
    toastsOn: "Activity toasts on — click to silence",
    toastsOff: "Activity toasts off — click to enable",
    newMenu: "New…",
    filter: "Filter roster",
    filtersActive: count => `Filter roster, ${count} active`,
    allGateways: "All gateways",
    currentGateway: "Current gateway",
    hidden: "Hidden"
  }
