"""Profile-bound setup checks without legacy session execution dispatch."""
import asyncio
import logging
from pathlib import Path

from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)


async def readiness(authority, actor, params, *, runtime):
    if 'session:create' not in actor.capabilities or actor.profile_id != authority.profile_id:
        raise AuthorityRefusal('permission_denied')
    allowed = {'profile', 'provider'} if runtime else {'profile'}
    if (not isinstance(params, dict) or set(params) - allowed
            or any(not isinstance(value, str) for value in params.values())):
        raise AuthorityRefusal('invalid_params')
    if params.get('profile'):
        from fastapi import HTTPException
        from hermes_cli.web_server_profiles import _resolve_profile_dir
        try:
            home = _resolve_profile_dir(params['profile']).resolve()
        except HTTPException:
            raise AuthorityRefusal('profile_mismatch') from None
        if home != Path(authority.profile_id):
            raise AuthorityRefusal('profile_mismatch')

    def probe():
        from gateway.run import _profile_runtime_scope
        from hermes_cli.main import _has_any_provider_configured
        from hermes_cli.runtime_readiness import check_runtime_readiness, name_other_provider, readiness_failure
        requested = params.get('provider') or None
        with _profile_runtime_scope(Path(authority.profile_id)):
            try:
                if runtime:
                    answer = check_runtime_readiness(requested, strict_profile_scope=True)
                    return answer if requested else name_other_provider(answer)
                return {'provider_configured': bool(_has_any_provider_configured(strict_profile_scope=True))}
            except Exception as exc:  # a readiness probe reports, never raises
                logger.debug('readiness probe failed', exc_info=True)
                if runtime:
                    answer = readiness_failure(exc)
                    return answer if requested else name_other_provider(answer)
                return {'ok': False, 'error': str(exc)}

    return await asyncio.to_thread(probe)
