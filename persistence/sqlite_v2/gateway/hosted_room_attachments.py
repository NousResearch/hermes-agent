"""Stub: the sqlite-v2 ``hosted_room_attachments`` repository, ``HostedRoomAttachmentRepository``.

Every verb raises ``NotImplementedError`` until the implementation replaces this module and removes
``__stub__``; the store handle carries the attribute meanwhile, so the package's wiring is complete.
"""

from __future__ import annotations

from persistence.gateway.hosted_rooms import HostedRoomAttachmentRepository

from .._backend import register_repository, stub_repository

__stub__ = True

register_repository("hosted_room_attachments", stub_repository("hosted_room_attachments", HostedRoomAttachmentRepository))
