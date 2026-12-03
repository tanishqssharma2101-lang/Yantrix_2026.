from __future__ import annotations

import smtplib
import ssl
from email.message import EmailMessage
from typing import Callable, Optional

from app.core.config import AppConfig


class EmailServiceNotConfiguredError(RuntimeError):
    """Raised when SMTP settings are missing and email dispatch cannot proceed honestly."""


class EmailDeliveryError(RuntimeError):
    """Raised when sending an email over SMTP fails."""


class SMTPEmailService:
    """Real SMTP email sender for password recovery (never simulates fake email delivery)."""

    def __init__(
        self,
        config: AppConfig,
        *,
        sender_override: Optional[Callable[[str, str, str, str], None]] = None,
    ) -> None:
        self.config = config
        self._sender_override = sender_override

    def is_configured(self) -> bool:
        if self._sender_override is not None:
            return True
        return bool(
            (self.config.smtp_host or "").strip()
            and (self.config.smtp_from_email or self.config.smtp_username or "").strip()
        )

    def send_password_reset_email(
        self,
        *,
        to_email: str,
        full_name: str,
        reset_token: str,
        expires_minutes: int,
    ) -> None:
        if not self.is_configured():
            raise EmailServiceNotConfiguredError(
                "SMTP email service is not configured. Configure SMTP_HOST, SMTP_PORT, SMTP_USERNAME, "
                "SMTP_PASSWORD, and SMTP_FROM_EMAIL in Settings or backend/.env to send password reset emails."
            )

        reset_link = f"{self.config.frontend_base_url.rstrip('/')}/?reset_token={reset_token}"
        subject = "UNIVEX AI — Password Reset Request"
        plain_body = (
            f"Hello {full_name},\n\n"
            f"We received a request to reset the password for your UNIVEX AI account ({to_email}).\n\n"
            f"Use the secure link below to choose a new password (expires in {expires_minutes} minutes):\n"
            f"{reset_link}\n\n"
            f"Or enter this reset token on the Reset Password screen:\n{reset_token}\n\n"
            "If you did not request this change, you can safely ignore this email."
        )
        html_body = f"""
        <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; max-width: 560px; margin: 0 auto; padding: 24px; color: #0f172a; background: #f8fafc;">
          <div style="background: #ffffff; border: 1px solid #dbe3ef; border-radius: 12px; padding: 28px;">
            <h2 style="margin: 0 0 8px; color: #1d4ed8;">UNIVEX AI</h2>
            <p style="margin: 0 0 20px; font-size: 13px; color: #64748b;">University Intelligence System</p>
            <p style="font-size: 14px; line-height: 1.6;">Hello <strong>{full_name}</strong>,</p>
            <p style="font-size: 14px; line-height: 1.6;">
              We received a password reset request for your UNIVEX AI account (<code>{to_email}</code>).
              This link is valid for <strong>{expires_minutes} minutes</strong> and can only be used once.
            </p>
            <p style="margin: 24px 0;">
              <a href="{reset_link}" style="display: inline-block; background: #2563eb; color: #ffffff; text-decoration: none; font-weight: 600; font-size: 14px; padding: 12px 22px; border-radius: 8px;">
                Reset Password
              </a>
            </p>
            <p style="font-size: 12px; color: #64748b;">
              If the button does not work, copy and paste this URL into your browser:<br />
              <span style="word-break: break-all; color: #2563eb;">{reset_link}</span>
            </p>
            <hr style="border: none; border-top: 1px solid #e2e8f0; margin: 20px 0;" />
            <p style="font-size: 12px; color: #94a3b8; margin: 0;">
              If you did not request a password reset, please ignore this email.
            </p>
          </div>
        </div>
        """

        if self._sender_override is not None:
            self._sender_override(to_email, subject, plain_body, reset_token)
            return

        from_addr = (self.config.smtp_from_email or self.config.smtp_username or "").strip()
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = from_addr
        msg["To"] = to_email
        msg.set_content(plain_body)
        msg.add_alternative(html_body, subtype="html")

        try:
            if self.config.smtp_port == 465 and not self.config.smtp_use_tls:
                ctx = ssl.create_default_context()
                with smtplib.SMTP_SSL(self.config.smtp_host or "", self.config.smtp_port, timeout=15, context=ctx) as server:
                    if self.config.smtp_username and self.config.smtp_password:
                        server.login(self.config.smtp_username, self.config.smtp_password)
                    server.send_message(msg)
            else:
                with smtplib.SMTP(self.config.smtp_host or "", self.config.smtp_port, timeout=15) as server:
                    server.ehlo()
                    if self.config.smtp_use_tls:
                        server.starttls(context=ssl.create_default_context())
                        server.ehlo()
                    if self.config.smtp_username and self.config.smtp_password:
                        server.login(self.config.smtp_username, self.config.smtp_password)
                    server.send_message(msg)
        except Exception as exc:
            raise EmailDeliveryError(f"Failed to send password reset email: {exc}") from exc
