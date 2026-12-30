# Cluster deployment and route-aware verification

## Before deployment

Inspect the canonical chart/manifests, current cluster/context, available images, required CRDs/API versions, storage, and upstream release notes before mutation. Prefer released, pinned artifacts to an unbuilt checkout. Do not copy a kubeconfig or credentials into logs; if an export is required, use restrictive permissions and remove it when finished.

Install prerequisites in the order required by their upstream documentation. Keep controller releases and generated workload names distinct where the chart expects that separation. Use supported upgrade/repair workflows rather than broadening permissions or deleting persistent data to work around a failed install.

## Behavior checks

Inspect resource conditions, deployments/pods/services, selectors and labels, ready endpoints, events, and current/previous logs. A `Ready` or `Programmed` condition does not prove a data plane or backend is reachable. Require ready endpoints and send a disposable in-cluster request to the intended service; remove the diagnostic workload afterward.

Separate in-cluster service health from host-to-cluster reachability. Use a documented network path or narrow temporary port-forward when needed. A route-not-found response may establish listener health for an intentionally unrouted gateway, but does not prove backend routing.

## Stateful and multi-service applications

Pin chart and application image versions. Identify the actual database, cache, broker, object store, and StorageClass instead of assuming defaults. Keep generated secrets outside repository values and command arguments. Wait for dependencies, migrations, PVCs, and endpoint readiness before testing the application.

If a cold-start job races dependencies, inspect events and bounded logs, wait for the dependency, then retry using the supported migration mechanism. Interrupted deployment clients may remain active; inspect history and stop only verified stale clients before recovery. Never uninstall or delete PVCs merely to clear a wait failure.

A frontend forward does not provide API/auth/live/admin/storage paths. Discover routes from the pinned chart and verify response type/content, redirects, and auth behavior for each required path. Configure the actual external hostname, scheme, and port in generated origins, CORS/CSRF, and web URLs. Prefer chart-native values and record any workaround that future upgrades could overwrite.

Keep temporary host forwards loopback-bound. Preserve existing HTTPS exposure and unrelated routes. Check client/edition compatibility before treating a UI or native client mismatch as a network problem.

## Cleanup

Delete only authorized, task-created releases, namespaces, jobs, or temporary forwards. Preserve pre-existing services and PVCs. Remove only the listener added for the task using the installed tool's supported syntax, then verify unrelated listeners and workloads remain intact.

## Upstream references

- [Kubernetes debugging](https://kubernetes.io/docs/tasks/debug/)
- [Helm upgrade](https://helm.sh/docs/helm/helm_upgrade/)
