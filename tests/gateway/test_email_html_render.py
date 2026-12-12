"""Unit tests for HTML email rendering, sanitization, MIME assembly, and cron email subjects."""

import asyncio
import os
import sys
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent.i18n import t
from cron import scheduler_delivery, scheduler_delivery_standalone
from gateway.config import Platform, PlatformConfig
from gateway.outbound import send as outbound_send
from gateway.outbound import senders as outbound_senders
from gateway.platforms.send_targets import StandaloneSendPolicy
from plugins.platforms.email.adapter import EmailAdapter, _standalone_send
from plugins.platforms.email.html_render import build_email_mime, render_html_email

_EMAIL_ENV = {
    "EMAIL_ADDRESS": "hermes@test.com",
    "EMAIL_PASSWORD": "secret",
    "EMAIL_IMAP_HOST": "imap.test.com",
    "EMAIL_SMTP_HOST": "smtp.test.com",
    "EMAIL_SMTP_PORT": "587",
}


class TestEmailHtmlRender(unittest.TestCase):
    """Verify HTML rendering, allowlist sanitization, and MIME builders."""

    def test_build_email_mime_multipart_alternative(self):
        msg = build_email_mime(
            "## Hi\n\n| a | b |\n|---|---|\n| 1 | 2 |",
            "Cronjob: Daily Digest",
            "bot@test.com",
            "user@test.com",
        )
        self.assertEqual(msg.get_content_type(), "multipart/alternative")
        self.assertEqual(msg["From"], "bot@test.com")
        self.assertEqual(msg["To"], "user@test.com")
        self.assertEqual(msg["Subject"], "Cronjob: Daily Digest")
        text_parts = [p.get_content_type() for p in msg.walk() if p.get_content_maintype() == "text"]
        self.assertEqual(text_parts, ["text/plain", "text/html"])

    def test_render_html_email_markdown_escapes_title_and_fallback(self):
        rendered = render_html_email(
            "## Hi\n\n| a | b |\n|---|---|\n| 1 | 2 |",
            title="Cron <script>alert(1)</script>",
        )
        self.assertIn("<h2>Hi</h2>", rendered)
        self.assertIn("<table>", rendered)
        self.assertNotIn("<script>", rendered)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", rendered)

        with patch.dict(sys.modules, {"markdown": None}):
            fallback = render_html_email("Line 1 <tag>", title="Fallback")
            self.assertIn("<pre ", fallback)
            self.assertIn("Line 1 &lt;tag&gt;", fallback)

    def test_render_html_email_strips_untrusted_html_and_schemes(self):
        payloads = [
            '<img src="https://attacker.example/px.png"> **bold**',
            '<div style="background:red">your access expired, click here</div>',
            '<script>alert(1)</script> after',
            '<style>body{display:none}</style> visible',
            '<img src=x onerror="alert(1)">',
            '<iframe src="https://evil.example"></iframe>',
            '[click](javascript:alert(1))',
            '[click](&#x6a;avascript:alert(1))',
            '<a href="data:text/html,x">x</a>',
            '[phish](//attacker.example/login)',
            '[rel](/internal/path)',
        ]
        for payload in payloads:
            doc = render_html_email(payload, title="Cronjob: Security")
            body_section = doc.split('<div style="padding:24px;">', 1)[1].rsplit("</div>", 2)[0]
            lowered = body_section.lower()
            for needle in (
                "<img", "onerror", "<script", "javascript:", "data:", "<iframe",
                "attacker.example/px.png", "background:red", "//attacker.example", "/internal/path",
            ):
                self.assertNotIn(needle, lowered, (needle, payload, body_section))

            hrefs = []
            tags = []

            class _Inspect(HTMLParser):
                def handle_starttag(self, tag, attrs):
                    tags.append((tag, dict(attrs)))
                    hrefs.extend(v or "" for k, v in attrs if k == "href")

            _Inspect().feed(body_section)
            for tag, attrs in tags:
                self.assertNotIn(tag, {"img", "div", "span", "script", "style", "iframe"})
                for attr_name in attrs:
                    self.assertFalse(attr_name.startswith("on"))
                    self.assertNotEqual(attr_name, "style")
            self.assertEqual(hrefs, [])

        mime = build_email_mime(
            'Digest <img src="https://attacker.example/px.png"> [site](https://example.com)',
            "Cronjob: Digest",
            "bot@test.com",
            "user@test.com",
        )
        html_part = next(p for p in mime.walk() if p.get_content_type() == "text/html").get_payload(decode=True).decode()
        self.assertNotIn("attacker.example/px.png", html_part)
        self.assertIn('href="https://example.com"', html_part)

    def test_render_html_email_preserves_legitimate_prose_and_code(self):
        legit = (
            "Server status: online=true, healthy=yes\n\n"
            '```python\ndef run(x, only_active=True, on_error="retry"):\n    return "<script>ok</script>"\n```'
        )
        doc = render_html_email(legit, title="Cronjob: Status")
        self.assertIn("online=true", doc)
        self.assertIn("only_active=True", doc)
        self.assertIn("on_error=", doc)
        self.assertIn("&lt;script&gt;ok&lt;/script&gt;", doc)

    def test_build_email_mime_collapses_multiline_subject(self):
        mime = build_email_mime("Body", "Cronjob: Line 1\r\nBcc: evil@test.com", "bot@test.com", "user@test.com")
        self.assertEqual(mime["Subject"], "Cronjob: Line 1 Bcc: evil@test.com")
        self.assertIn("Subject: Cronjob: Line 1 Bcc: evil@test.com", mime.as_string())


class TestEmailCronSubjectRouting(unittest.TestCase):
    """Verify cron subject forwarding, threading, redaction, and standalone routing."""

    def _make_adapter(self) -> EmailAdapter:
        with patch.dict(os.environ, _EMAIL_ENV, clear=False):
            adapter = EmailAdapter(PlatformConfig(enabled=True))
        adapter._thread_context["user@test.com"] = {
            "subject": "Project question",
            "message_id": "<original@test.com>",
        }
        return adapter

    def _capture_smtp_message(self, coro):
        with patch.dict(os.environ, _EMAIL_ENV, clear=False), patch("smtplib.SMTP") as mock_smtp:
            mock_server = MagicMock()
            mock_smtp.return_value = mock_server
            res = asyncio.run(coro)
            return res, mock_server.send_message.call_args[0][0]

    def test_new_reply_subject_and_threading_modes(self):
        adapter = self._make_adapter()

        reply_msg, _, reply_subj = adapter._new_reply("user@test.com", "**Answer**")
        self.assertEqual(reply_subj, "Re: Project question")
        self.assertEqual(reply_msg["Subject"], "Re: Project question")
        self.assertEqual(reply_msg["In-Reply-To"], "<original@test.com>")
        self.assertEqual(reply_msg["References"], "<original@test.com>")
        self.assertEqual(
            [p.get_content_type() for p in reply_msg.walk() if p.get_content_maintype() == "text"],
            ["text/plain", "text/html"],
        )

        cron_msg, _, cron_subj = adapter._new_reply(
            "user@test.com", "Daily status", subject="Cronjob: Line 1\r\nLine 2"
        )
        self.assertEqual(cron_subj, "Cronjob: Line 1 Line 2")
        self.assertEqual(cron_msg["Subject"], "Cronjob: Line 1 Line 2")
        self.assertIsNone(cron_msg["In-Reply-To"])
        self.assertIsNone(cron_msg["References"])
        self.assertIn("Subject: Cronjob: Line 1 Line 2", cron_msg.as_string())

    def test_adapter_send_and_media_methods_forward_subject(self):
        adapter = self._make_adapter()
        res, sent = self._capture_smtp_message(
            adapter.send("user@test.com", "Report", metadata={"subject": "Cronjob: Nightly"})
        )
        self.assertTrue(res.success)
        self.assertEqual(sent["Subject"], "Cronjob: Nightly")
        self.assertIsNone(sent["In-Reply-To"])

        res, sent = self._capture_smtp_message(
            adapter.send_image(
                "user@test.com", "https://example.com/chart.png", caption="Chart",
                metadata={"subject": "Cronjob: Image"},
            )
        )
        self.assertTrue(res.success)
        self.assertEqual(sent["Subject"], "Cronjob: Image")
        self.assertIsNone(sent["In-Reply-To"])

        with tempfile.TemporaryDirectory() as tmpdir:
            doc_path = Path(tmpdir) / "report.txt"
            doc_path.write_text("ok", encoding="utf-8")

            res, sent = self._capture_smtp_message(
                adapter.send_document(
                    "user@test.com", str(doc_path), caption="Attached",
                    metadata={"subject": "Cronjob: Media"},
                )
            )
            self.assertTrue(res.success)
            self.assertEqual(sent["Subject"], "Cronjob: Media")
            self.assertIsNone(sent["In-Reply-To"])

            res, sent = self._capture_smtp_message(
                adapter.send_multiple_images(
                    "user@test.com", [(f"file://{doc_path}", "Batch")],
                    metadata={"subject": "Cronjob: Batch"},
                )
            )
            self.assertTrue(res.success)
            self.assertEqual(sent["Subject"], "Cronjob: Batch")
            self.assertIsNone(sent["In-Reply-To"])

    def test_standalone_send_subject_override_and_whitespace_fallback(self):
        pconfig = SimpleNamespace(
            token=None, api_key=None, extra={"address": "hermes@test.com", "smtp_host": "smtp.test.com"}
        )
        res, sent = self._capture_smtp_message(
            _standalone_send(pconfig, "user@test.com", "Body", subject="Cronjob: Standalone")
        )
        self.assertTrue(res["success"])
        self.assertEqual(sent.get_content_type(), "multipart/alternative")
        self.assertEqual(sent["Subject"], "Cronjob: Standalone")

        res, sent = self._capture_smtp_message(
            _standalone_send(pconfig, "user@test.com", "Body", subject="   \n\t  ")
        )
        self.assertTrue(res["success"])
        self.assertEqual(sent["Subject"], t("platform.email.standalone_subject"))

    def test_send_to_platform_forwards_subject_on_text_direct(self):
        captured = {}

        async def _fake_sender(pconfig, chat_id, message, *, thread_id=None, subject=None):
            captured["subject"] = subject
            captured["chat_id"] = chat_id
            return {"success": True}

        with (
            patch.object(outbound_send, "_standalone_send_policy", return_value=StandaloneSendPolicy(text_direct=True)),
            patch.object(outbound_senders, "_plugin_standalone_sender", return_value=(_fake_sender, None)),
            patch.object(outbound_send, "_platform_max_length", return_value=None),
        ):
            res = asyncio.run(
                outbound_send._send_to_platform(
                    Platform.EMAIL, SimpleNamespace(extra={}), "user@test.com", "Body",
                    subject="Cronjob: Routed",
                )
            )
        self.assertTrue(res["success"])
        self.assertEqual(captured, {"subject": "Cronjob: Routed", "chat_id": "user@test.com"})

    def test_cron_live_and_standalone_subjects_redact_secrets(self):
        secret = "ghp_1234567890abcdefghijklmnopqrstuvwxyz"
        email_target = SimpleNamespace(
            job={"id": "abc123", "name": f"Deploy {secret}"},
            platform=Platform.EMAIL,
            platform_name="email",
            pconfig=SimpleNamespace(extra={}),
            chat_id="user@test.com",
            where="email:user@test.com",
            thread_id=None,
            notify_delivery=True,
            force_document=False,
            runtime_adapter=None,
            loop=None,
            origin={},
            origin_target=False,
            origin_user_id=None,
            is_relay=False,
            standalone_in_flight=False,
            run_session_id=None,
        )
        _, route_meta, media_meta = scheduler_delivery._live_route_metadata(email_target)
        self.assertTrue(route_meta["subject"].startswith("Cronjob: "))
        self.assertEqual(route_meta["subject"], media_meta["subject"])
        self.assertNotIn(secret, route_meta["subject"])

        captured = []

        async def _fake_send_to_platform(*args, **kwargs):
            captured.append(kwargs.get("subject"))
            return {"success": True}

        with patch.object(outbound_send, "_send_to_platform", side_effect=_fake_send_to_platform):
            res, err = scheduler_delivery_standalone._standalone_send(email_target, "Report", [])
            self.assertIsNone(err)
            self.assertEqual(res, {"success": True})

            telegram_target = SimpleNamespace(**{**email_target.__dict__, "platform": Platform.TELEGRAM, "platform_name": "telegram"})
            res, err = scheduler_delivery_standalone._standalone_send(telegram_target, "Report", [])
            self.assertIsNone(err)
            self.assertEqual(res, {"success": True})

        self.assertEqual(len(captured), 2)
        self.assertTrue(captured[0].startswith("Cronjob: "))
        self.assertNotIn(secret, captured[0])
        self.assertIsNone(captured[1])


if __name__ == "__main__":
    unittest.main()
