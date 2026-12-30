# LLM gateways and observability

## Gateway identity and credentials

Identify the exact gateway host, database/configuration source, and client before changing keys or routes. Admin APIs and OpenAI-compatible client APIs may use different base paths; inspect the client's URL-append behavior rather than adding a guessed suffix.

Use the gateway's documented identity and policy boundaries (for example, teams or projects) and a scoped service credential per deployment when available. Resolve stable IDs from authenticated API responses, not display aliases. Client-provided user fields or tags are attribution metadata, not authorization unless the service enforces them. Store returned credentials directly in an approved secret store and never commit or print them.

Before cleanup, paginate the authoritative inventory and reconcile counts. Inspect consumers and recent usage, require an explicit keep-list, and revoke only in-scope credentials with user approval. A hash-only listing or dashboard churn does not prove a key is disposable.

## Routing and shadow experiments

Treat a second-model traffic mirror as an experiment: keep the primary response authoritative, choose a candidate with a genuinely different backend, and verify that the gateway version and exact API surface support mirroring. Check provider-required headers/auth independently on the candidate. A background mirror can still compete for CPU/GPU/memory, and silent failures may appear only in gateway logs; inspect candidate spend/trace records and compare primary latency before and after.

For database-managed routes, read the complete current record first and preserve it as a rollback snapshot. Use the supported admin API with all required fields because update endpoints may replace rather than merge objects. Read back the record and compare unrelated fields, grants, timeouts, and secret references. Do not duplicate a database-managed alias in static YAML unless the gateway documents that behavior.

A public discovery card or model list proves discovery only. Test the exact authenticated request path used by the consumer. Separate model APIs, agent/task APIs, and inbound agent protocols; a failure on one surface does not identify a token problem on another.

## Metrics and alerts

Enable telemetry using the service's documented startup configuration and restart/recreate only the authorized affected workload. Confirm actual metric names from a live scrape before writing rules. Validate rule syntax with the product's validator, inspect loaded rule health, and verify delivery through the configured alert receiver; a firing rule is not proof an alert arrived.

Use sustained conditions, recovery deduplication, and a request-volume floor for ratios. Set latency thresholds from measured baseline data. Avoid recording prompts, credentials, or full request bodies unless retention and egress are explicitly approved.

For traces, keep one agent-level tracer and complementary gateway callbacks rather than duplicate hooks. Verify callback initialization without exposing values, send separate agent and gateway test requests, and read actual trace ingestion back through the supported API/UI. Configuration and HTTP 200 alone do not prove ingestion.

## Upstream references

- [LiteLLM proxy documentation](https://docs.litellm.ai/docs/)
- [Prometheus alerting rules](https://prometheus.io/docs/prometheus/latest/configuration/alerting_rules/)
- [OpenTelemetry documentation](https://opentelemetry.io/docs/)
- [A2A protocol](https://a2a-protocol.org/latest/)
