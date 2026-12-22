"""Message framing shared by the server and trusted local clients only."""

import pickle
import socket
import struct
from typing import Any

_MAX_MESSAGE_BYTES = 64 * 1024 * 1024


def recv_exact(conn: socket.socket, count: int) -> bytes:
    buf: list[bytes] = []
    got = 0
    while got < count:
        chunk = conn.recv(count - got)
        if not chunk:
            raise EOFError("Connection closed prematurely")
        buf.append(chunk)
        got += len(chunk)
    return b"".join(buf)


def recv_message(conn: socket.socket) -> dict[str, Any] | None:
    hdr = conn.recv(4)
    if not hdr:
        return None
    if len(hdr) < 4:
        hdr += recv_exact(conn, 4 - len(hdr))
    length = struct.unpack(">I", hdr)[0]
    if length <= 0 or length > _MAX_MESSAGE_BYTES:
        raise ValueError(f"Invalid payload length: {length}")
    obj = pickle.loads(recv_exact(conn, length))
    if not isinstance(obj, dict):
        raise TypeError(f"Expected dict request, got {type(obj).__name__}")
    return obj


def send_message(conn: socket.socket, payload: dict[str, Any]) -> None:
    raw = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    conn.sendall(struct.pack(">I", len(raw)) + raw)
