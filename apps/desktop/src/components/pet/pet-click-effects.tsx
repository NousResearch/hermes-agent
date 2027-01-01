/**
 * Floating pixel-art click expressions rendered directly on/beside the pet
 * sprite (outside the chat bubble). Pure inline `crispEdges` SVGs with
 * GPU-composited (`transform` + `opacity`) pixel animations and zero layout
 * impact on dragging or multi-monitor bounds.
 */

export type PetClickExpression = 'surprise' | 'attention' | 'dizzy'

export function PixelQuestionIcon() {
  return (
    <svg aria-hidden="true" height="14" shapeRendering="crispEdges" viewBox="0 0 10 14" width="10">
      <rect fill="currentColor" height="2" width="6" x="2" y="1" />
      <rect fill="currentColor" height="2" width="2" x="1" y="3" />
      <rect fill="currentColor" height="3" width="2" x="7" y="3" />
      <rect fill="currentColor" height="2" width="3" x="4" y="6" />
      <rect fill="currentColor" height="2" width="2" x="4" y="8" />
      <rect fill="currentColor" height="2" width="2" x="4" y="11" />
    </svg>
  )
}

export function PixelDizzyIcon() {
  return (
    <svg aria-hidden="true" height="14" shapeRendering="crispEdges" viewBox="0 0 14 14" width="14">
      {/* Crisp pixel spiral / swirl */}
      <rect fill="currentColor" height="2" width="8" x="3" y="1" />
      <rect fill="currentColor" height="2" width="2" x="11" y="3" />
      <rect fill="currentColor" height="6" width="2" x="11" y="5" />
      <rect fill="currentColor" height="2" width="8" x="3" y="11" />
      <rect fill="currentColor" height="6" width="2" x="1" y="5" />
      <rect fill="currentColor" height="2" width="6" x="3" y="4" />
      <rect fill="currentColor" height="4" width="2" x="7" y="6" />
      <rect fill="currentColor" height="2" width="3" x="4" y="8" />
    </svg>
  )
}

function PixelFloatingBang() {
  return (
    <svg aria-hidden="true" height="18" shapeRendering="crispEdges" viewBox="0 0 12 18" width="12">
      {/* Dark pixel outline */}
      <rect fill="var(--pet-outline, #181a26)" height="12" width="8" x="2" y="0" />
      <rect fill="var(--pet-outline, #181a26)" height="6" width="8" x="2" y="12" />
      {/* Bright yellow inner exclamation */}
      <rect fill="var(--ui-yellow, #f4c44e)" height="8" width="4" x="4" y="2" />
      <rect fill="var(--ui-yellow, #f4c44e)" height="3" width="4" x="4" y="13" />
    </svg>
  )
}

function PixelAttentionSparkle() {
  return (
    <svg aria-hidden="true" height="14" shapeRendering="crispEdges" viewBox="0 0 14 14" width="14">
      <rect fill="var(--portal-surface-brand, #4f7cff)" height="10" width="2" x="6" y="2" />
      <rect fill="var(--portal-surface-brand, #4f7cff)" height="2" width="10" x="2" y="6" />
      <rect fill="#ffffff" height="2" width="2" x="6" y="6" />
    </svg>
  )
}

function PixelDizzyStar({ color }: { color: string }) {
  return (
    <svg aria-hidden="true" height="10" shapeRendering="crispEdges" viewBox="0 0 10 10" width="10">
      <rect fill={color} height="6" width="2" x="4" y="2" />
      <rect fill={color} height="2" width="6" x="2" y="4" />
      <rect fill="#ffffff" height="2" width="2" x="4" y="4" />
    </svg>
  )
}

/** Floating expression sprites mounted directly over/beside the pet (outside the bubble). */
export function PetClickEffects({
  expression
}: {
  expression: PetClickExpression | null
}) {
  if (!expression) {
    return null
  }

  if (expression === 'surprise') {
    return (
      <div
        aria-label="Pet surprised expression"
        className="pet-fx-layer"
        data-expression="surprise"
        data-slot="pet-click-effects"
      >
        <span className="pet-fx-bang pet-anim-fx-bang">
          <PixelFloatingBang />
        </span>
      </div>
    )
  }

  if (expression === 'attention') {
    return (
      <div
        aria-label="Pet attention expression"
        className="pet-fx-layer"
        data-expression="attention"
        data-slot="pet-click-effects"
      >
        <span className="pet-fx-sparkle pet-anim-fx-sparkle">
          <PixelAttentionSparkle />
        </span>
      </div>
    )
  }

  // expression === 'dizzy' (orbiting pixel stars only; no dizzy eyes overlay)
  return (
    <div
      aria-label="Pet dizzy expression"
      className="pet-fx-layer"
      data-expression="dizzy"
      data-slot="pet-click-effects"
    >
      <div className="pet-fx-dizzy-halo">
        <span className="pet-fx-star pet-fx-star-a">
          <PixelDizzyStar color="var(--ui-yellow, #f4c44e)" />
        </span>
        <span className="pet-fx-star pet-fx-star-b">
          <PixelDizzyStar color="var(--portal-surface-brand, #4f7cff)" />
        </span>
        <span className="pet-fx-star pet-fx-star-c">
          <PixelDizzyStar color="var(--ui-yellow, #f4c44e)" />
        </span>
      </div>
    </div>
  )
}
