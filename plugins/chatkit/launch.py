"""Serve the ChatKit API against a Hermes Webapp's native gateway."""

import argparse
import os
from urllib.parse import urlsplit

import uvicorn

from native import LOOPBACK, NativeGateway
from server import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--upstream", required=True)
    args = parser.parse_args()
    try:
        host = os.environ.get("CHATKIT_BIND_HOST", "127.0.0.1")
        origin = os.environ.get("CHATKIT_PUBLIC_ORIGIN", f"http://127.0.0.1:{args.port}")
        if host not in LOOPBACK and urlsplit(origin).scheme != "https":
            raise ValueError("Set CHATKIT_PUBLIC_ORIGIN to an HTTPS origin for a private network listener.")
        app = create_app(NativeGateway(args.upstream), public_origin=origin)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    config = uvicorn.Config(app, host=host, port=args.port, access_log=False, timeout_graceful_shutdown=3)
    uvicorn.Server(config).run()


if __name__ == "__main__":
    main()
