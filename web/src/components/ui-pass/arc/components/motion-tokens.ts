/** Motion presets are shared by the gallery and future registry consumers. */
export const motionTokens = {
  /** Interface motion stays under 300ms; exits are quicker than entries. `considered` is for the rare larger reveal. */
  duration: { instant: 0.1, fast: 0.15, exit: 0.14, standard: 0.2, considered: 0.36 },
  ease: {
    enter: [0.16, 1, 0.3, 1],
    exit: [0.7, 0, 0.84, 0],
    standard: [0.22, 1, 0.36, 1],
    /** For elements that move while already on screen. */
    inOut: [0.65, 0, 0.35, 1],
  },
  spring: {
    responsive: { type: "spring", stiffness: 520, damping: 44 },
    gentle: { type: "spring", stiffness: 340, damping: 34 },
    /** Presses, toggles, thumbs, and small indicators. Settles fast and never overshoots, so nothing jitters. */
    snappy: { type: "spring", visualDuration: 0.2, bounce: 0 },
    /** Panels, height changes, and layout shifts. Critically damped, never overshoots. */
    smooth: { type: "spring", visualDuration: 0.3, bounce: 0 },
    /** Shape morphs, shared layout highlights, and width changes that follow new content. No bounce: sizes and positions settle without overshoot. */
    morph: { type: "spring", visualDuration: 0.3, bounce: 0 },
    /** Measured controls settle within a pixel in about a quarter second. Physical springs keep velocity on reversal. */
    resize: { type: "spring", stiffness: 1156, damping: 68 },
    collapse: { type: "spring", stiffness: 1764, damping: 84 },
    /** Rolling digits and counters. Longer and critically damped so a wheel glides through its steps and eases into place. */
    roll: { type: "spring", visualDuration: 0.6, bounce: 0 },
  },
  /** Stagger steps in seconds. Keep total stagger under roughly 0.4s. */
  stagger: { char: 0.016, word: 0.04, line: 0.08, item: 0.035 },
  /** Blur radii in px for text and content crossfades. Keep blur small and brief. */
  blur: { subtle: 2, soft: 4, text: 8 },
} as const;

/** V2-only motion. Shared v1 paths keep motionTokens. Visual spring durations are 160ms and 240ms. */
export const motionTokensV2 = {
  ...motionTokens,
  duration: { instant: 0.08, fast: 0.14, exit: 0.12, standard: 0.18, considered: 0.28 },
  spring: {
    ...motionTokens.spring,
    snappy: { type: "spring", visualDuration: 0.16, bounce: 0 },
    smooth: { type: "spring", visualDuration: 0.24, bounce: 0 },
    morph: { type: "spring", visualDuration: 0.24, bounce: 0 },
  },
  press: { scale: 0.97, icon: 0.97, wide: 0.985 },
} as const;

/**
 * A press scale a theme can lighten. Motion resolves the CSS variable on the element when the press starts, so the v2 layer
 * (`--press-scale` and `--press-scale-icon` .97) sets the depth while v1, which defines neither, keeps the fallback.
 * Use as `whileTap={{ scale: pressScale(.97) }}`; `"icon"` reads `--press-scale-icon` for small icon-only controls.
 */
export function pressScale(fallback: number, kind: "base" | "icon" = "base"): string {
  return `var(--press-scale${kind === "icon" ? "-icon" : ""}, ${fallback})`;
}

/** Overlay the two faces in place. Let the edge move first, then bring the incoming face through the outgoing one. */
export function morphFade(reduced: boolean) {
  const { duration, ease, stagger } = motionTokens;
  return {
    initial: reduced ? false as const : { opacity: 0 },
    animate: { opacity: 1 },
    exit: { opacity: 0, transition: { duration: reduced ? 0 : duration.instant, ease: "linear" as const } },
    transition: { duration: reduced ? 0 : duration.fast, delay: reduced ? 0 : stagger.item, ease: ease.enter },
  };
}
