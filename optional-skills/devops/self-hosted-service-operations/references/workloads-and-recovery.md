# Workloads, migration and recovery

## Deployment provenance

Inspect the application's documented deployment files and supported wrapper before starting or stopping anything. Compare the source revision, submodule/lock revisions, image identity, and running container creation/build evidence when asked whether a deployment is current. New source does not prove a running image was rebuilt. Confirm the runtime/context and actual host rather than copying addresses from an old deployment note.

Keep databases, caches, and object stores on private networks unless the design explicitly requires exposure. Inspect existing ingress routes before changing one. A missing health check is not itself a failure, and a running process or static frontend response is not complete application health. Verify API, workers, database, migrations, and consumer behavior separately.

## Stateful applications

For monolithic images, determine which bundled or external stores the application actually uses from supported configuration and runtime evidence. A healthy external database is irrelevant if the application still uses a bundled one. Back up the relevant configuration and data before migration. Remove stale runtime PID/socket files only after verifying the referenced process is absent; do not clear persistent volumes as a restart fix.

After recovery, verify database connectivity, dependent services, fresh migration evidence, and a real application/API request. Bound and redact logs because startup and migration output can contain credentials. Read exact configuration back after any change.

## Native daemons and user services

Distinguish a registration/relay process from a command-line model client or provider. Discover the binary, working directory, provider configuration, and supervisor separately. For user-managed services, use explicit home/path/working-directory settings and verify the user bus is available in noninteractive sessions. Enable boot persistence only when intended and authorized. Identify and stop only verified duplicate unmanaged processes before enabling a managed unit.

Store provider credentials through approved environment or secret-store references, not checked-in settings. Separate credentials by role, and verify current CLI capabilities instead of assuming a GUI feature is available in headless mode.

## Home automation and migration

Confirm the canonical endpoint and port before wiring consumers. Preserve the healthy source while taking and verifying configuration/database backups. Avoid blindly copying authentication or onboarding state into a new instance; recreate integrations selectively using current discovery and preserve the target's new authentication state.

Inspect controllable domains/services instead of treating a large sensor inventory as proof of device control. Read state/configuration back after changes. Do not bulk-enable controls or trigger real alarms/device actions for a setup test. Use authenticated APIs when a UI is unavailable, and distinguish token availability from actual device connectivity.

## Scoped cleanup

Remove only resources created for the authorized operation. Preserve data volumes and unrelated services unless explicitly included. After cleanup, verify the expected resources are gone and unrelated workloads/routes remain intact.

## Upstream references

- [Docker Compose documentation](https://docs.docker.com/compose/)
- [Kubernetes application troubleshooting](https://kubernetes.io/docs/tasks/debug/)
- [Home Assistant backup and restore](https://www.home-assistant.io/common-tasks/general/#backups)
