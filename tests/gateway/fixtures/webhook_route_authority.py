"""Real durable admission for route tests; only execution is held at scheduling."""
import asyncio
import base64
import hashlib
import hmac
import time
from contextlib import ExitStack, contextmanager, suppress
from unittest.mock import patch


@contextmanager
def earlier_webhook_build():
    """Webhook admissions committed inside this block are the ones an earlier build wrote: keyed by
    the provider's id header and without this build's ``webhook_identity`` envelope marker."""
    from gateway import session_envelope
    from gateway.platforms import webhook
    snapshot = session_envelope._snapshot_native

    def unmarked(*args, **kwargs):
        payload = snapshot(*args, **kwargs)
        payload['native_text_v1'].pop('webhook_identity', None)
        payload['native_text_v1']['event'].pop('reply_to_context_explicit', None)
        return payload
    with ExitStack() as stack:
        stack.enter_context(patch.object(session_envelope, '_snapshot_native', unmarked))
        stack.enter_context(patch.object(
            webhook, '_delivery_id', side_effect=lambda _family, headers, _body: webhook._header_delivery_id(headers)))
        yield


def standard_webhook_headers(secret: str, delivery_id: str, body: bytes) -> dict:
    """Standard Webhooks headers signing *body* under the raw *secret*. Its message id is signed, so it
    is the delivery identity a route test can name; GitHub-style deliveries are identified by their body."""
    timestamp = str(int(time.time()))
    signed = delivery_id.encode() + b"." + timestamp.encode() + b"." + body
    signature = base64.b64encode(hmac.new(secret.encode(), signed, hashlib.sha256).digest()).decode()
    return {"webhook-id": delivery_id, "webhook-timestamp": timestamp, "webhook-signature": "v1," + signature}


def mount_authority(app, adapter):
    authority = None
    async def start(app):
        nonlocal authority
        from gateway.config import Platform
        from gateway.run import GatewayRunner
        from gateway.session_authority import initialize_session_authority
        from gateway.session import SessionStore
        from hermes_constants import get_hermes_home
        runner = GatewayRunner()
        # Route tests mount ONE default-profile authority with no profile reservation; a profiles/
        # directory in the test home must not flip the runner into (unreserved) multiplex mode.
        runner.config.multiplex_profiles = False
        runner.session_store = SessionStore(sessions_dir=get_hermes_home() / "sessions", config=runner.config)
        from persistence_assembly import open_persistence, profile_scope
        authority = await initialize_session_authority(
            runner, profile_id='default', instance_id='route-test',
            persistence=open_persistence(profile_scope()))
        runner.adapters[Platform.WEBHOOK] = adapter
        runner._wire_adapter_handlers(adapter)
        # These tests inspect routing/rendering, not inference. Leave the actual
        # committed FIFO untouched; execution is covered by test_webhook_authority.
        authority._schedule = lambda ref: None
        original = authority.admit_native
        async def capture(event):
            receipt = await original(event)
            observer = adapter.__dict__.get('handle_message')
            if observer is not None:
                await observer(event)
            return receipt
        authority.admit_native = capture

    async def cleanup(app):
        from persistence_assembly import close_stores_under
        for task in list(adapter._background_tasks):
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        authority.persistence.close()
        close_stores_under(authority.persistence.scope.profile_dir)

    app.on_startup.append(start)
    app.on_cleanup.append(cleanup)
