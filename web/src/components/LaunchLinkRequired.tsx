/** What a tab without a launch-link credential shows: the page itself never carries one. */
export function LaunchLinkRequired() {
  return (
    <main style={{ fontFamily: "system-ui, sans-serif", lineHeight: 1.5, margin: "15vh auto", maxWidth: "36rem", padding: "0 1rem" }}>
      <h1>Open Hermes from your terminal</h1>
      <p>
        Run <code>hermes dashboard</code> on this computer. It prints a one-use link that signs this
        browser tab in.
      </p>
    </main>
  );
}
