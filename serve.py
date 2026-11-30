"""Launcher for the pricing service. Use this instead of `uvicorn --workers N`.

`uvicorn --workers N` builds its listening socket with `proto = 0`, so asyncio's
`_set_nodelay` guard (`sock.proto == IPPROTO_TCP`) skips it, Nagle stays on, and
every keep-alive response waits on the peer's ~40 ms delayed ACK, the whole
latency budget. Creating the socket with IPPROTO_TCP restores it.

Mechanism, measurements, and what failed to catch it: docs/RESULTS.md,
"The 40 ms that had nothing to do with pricing".

Run:
    python serve.py                 # PRICING_WORKERS or 1
    PRICING_WORKERS=4 python serve.py
"""
import os
import shutil
import socket

import uvicorn

HOST = os.environ.get("PRICING_HOST", "127.0.0.1")
PORT = int(os.environ.get("PRICING_PORT", "5001"))
WORKERS = int(os.environ.get("PRICING_WORKERS", "1"))


def listening_socket(host, port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # inherited by accepted sockets
    sock.bind((host, port))
    sock.set_inheritable(True)
    return sock


def main():
    # Counters from a previous run's dead workers would otherwise be scraped as live.
    promdir = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
    if promdir:
        shutil.rmtree(promdir, ignore_errors=True)
        os.makedirs(promdir, exist_ok=True)

    config = uvicorn.Config("pricing_service:app", host=HOST, port=PORT, workers=WORKERS,
                            log_level="warning", access_log=False)
    sock = listening_socket(HOST, PORT)
    print(f"pricing service on {HOST}:{PORT} with {WORKERS} worker(s)", flush=True)

    if WORKERS > 1:
        from uvicorn.supervisors import Multiprocess
        Multiprocess(config, sockets=[sock]).run()
    else:
        uvicorn.Server(config).run(sockets=[sock])


if __name__ == "__main__":  # uvicorn's supervisor spawns, so this guard is required
    main()
