/** The content system (LB-08): one text edge per page, one family, two sizes. Every line here draws
 *  from the same tokens the Settings pages use — the section heading at 14px SemiBold, row labels and
 *  values at 14px Regular, descriptions at 12px Regular in tertiary ink, numbers in tabular figures —
 *  and every row pads back in by the card pad while its card or banner fill bleeds past it, so the
 *  labels, descriptions, values and banner share one left and one right edge. */

function ContentRow({ description, label, value }: { description: string; label: string; value: string }) {
  return (
    <div className="ds-content-row">
      <div className="ds-content-main">
        <span className="ds-content-label">{label}</span>
        <span className="ds-content-description">{description}</span>
      </div>
      <span className="ds-content-value">{value}</span>
    </div>
  )
}

export function ContentSystemSection() {
  return (
    <div className="ds-content">
      <h3 className="ds-content-heading">Plan &amp; credits</h3>
      <div className="ds-content-card">
        <ContentRow description="Renews on 12 December" label="Current plan" value="Pro" />
        <ContentRow description="Credits added to your balance" label="Balance" value="$10.00" />
      </div>

      <div className="ds-content-banner" role="note">
        <span className="ds-content-label">Auto-refill is off</span>
        <span className="ds-content-description">Add credits before your balance runs out.</span>
      </div>

      <h3 className="ds-content-heading">Usage</h3>
      <div className="ds-content-card">
        <div className="ds-content-row" data-usage="">
          <div className="ds-content-main">
            <span className="ds-content-label">Subscription credits</span>
            <span className="ds-content-description">Included with your plan</span>
          </div>
          <div aria-hidden className="ds-content-meter">
            <span style={{ width: '64%' }} />
          </div>
          <span className="ds-content-value">$10.00</span>
        </div>
        <div className="ds-content-row" data-usage="">
          <div className="ds-content-main">
            <span className="ds-content-label">Top-up credits</span>
            <span className="ds-content-description">Never expire while your plan is active</span>
          </div>
          <div aria-hidden className="ds-content-meter">
            <span style={{ width: '32%' }} />
          </div>
          <span className="ds-content-value">$5.00</span>
        </div>
      </div>
    </div>
  )
}
