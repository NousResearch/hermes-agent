"""Select the setup pool at the turn boundary, not for background users of the same store."""

import asyncio
from contextvars import copy_context
from functools import partial


def run_pool_io(pool, func, /, *args, **kwargs):
    if kwargs:
        func = partial(func, **kwargs)
    return asyncio.get_running_loop().run_in_executor(pool, copy_context().run, func, *args)


async def run_setup_io(runner, func, /, *args, **kwargs):
    get_pool = getattr(type(runner), "_get_turn_setup_executor", None)
    if get_pool is None:
        return await asyncio.to_thread(func, *args, **kwargs)
    return await run_pool_io(get_pool(runner), func, *args, **kwargs)


async def run_store_setup(runner, operation, /, *args, **kwargs):
    from gateway.session import SessionStoreCall

    if isinstance(operation, SessionStoreCall):
        return await run_setup_io(runner, operation.sync, *args, **kwargs)
    return await operation(*args, **kwargs)
