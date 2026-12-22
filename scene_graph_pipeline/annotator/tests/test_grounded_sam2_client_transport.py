"""Transport-level tests for the persistent Grounded-SAM2 client."""

import io
import pickle
import socket
import struct
import threading
import unittest

from annotator.utils.grounded_sam2_client import (
    GroundedSAM2Client,
    _NumpyCompatUnpickler,
)


def _receive_message(sock):
    header = bytearray(4)
    view = memoryview(header)
    offset = 0
    while offset < 4:
        received = sock.recv_into(view[offset:])
        if received == 0:
            raise RuntimeError("client disconnected")
        offset += received
    length = struct.unpack(">I", header)[0]
    payload = bytearray(length)
    view = memoryview(payload)
    offset = 0
    while offset < length:
        received = sock.recv_into(view[offset:])
        if received == 0:
            raise RuntimeError("client disconnected")
        offset += received
    return pickle.loads(payload)


def _send_fragmented(sock, payload, fragment_size=7):
    encoded = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    framed = struct.pack(">I", len(encoded)) + encoded
    for offset in range(0, len(framed), fragment_size):
        sock.sendall(framed[offset:offset + fragment_size])


class GroundedSAM2ClientTransportTest(unittest.TestCase):
    def make_client(self, *, max_message_bytes=1024 * 1024):
        client_socket, server_socket = socket.socketpair()
        client = GroundedSAM2Client(
            socket_path="/unused",
            timeout=2,
            max_message_bytes=max_message_bytes,
        )
        client.sock = client_socket
        client._connected = True
        return client, server_socket

    def test_fragmented_response_and_highest_protocol_roundtrip(self):
        client, server = self.make_client()

        def serve():
            request = _receive_message(server)
            _send_fragmented(server, {"echo": request, "values": list(range(50))})

        thread = threading.Thread(target=serve)
        thread.start()
        result = client._roundtrip({"command": "health"})
        thread.join(timeout=2)
        client.disconnect()
        server.close()

        self.assertEqual(result["echo"], {"command": "health"})
        self.assertEqual(result["values"], list(range(50)))

    def test_rejects_oversized_response_and_closes_connection(self):
        client, server = self.make_client(max_message_bytes=64)

        def serve():
            _receive_message(server)
            server.sendall(struct.pack(">I", 65))

        thread = threading.Thread(target=serve)
        thread.start()
        with self.assertRaisesRegex(RuntimeError, "response too large"):
            client._roundtrip({"x": 1})
        thread.join(timeout=2)
        server.close()

        self.assertFalse(client._connected)
        self.assertIsNone(client.sock)

    def test_eof_response_closes_connection(self):
        client, server = self.make_client()

        def serve():
            _receive_message(server)
            server.close()

        thread = threading.Thread(target=serve)
        thread.start()
        with self.assertRaisesRegex(RuntimeError, "No response"):
            client._roundtrip({"command": "health"})
        thread.join(timeout=2)

        self.assertFalse(client._connected)
        self.assertIsNone(client.sock)

    def test_numpy_two_private_module_is_mapped_for_numpy_one(self):
        unpickler = _NumpyCompatUnpickler(io.BytesIO())
        resolved = unpickler.find_class('numpy._core.numeric', '_frombuffer')
        from numpy.core.numeric import _frombuffer

        self.assertIs(resolved, _frombuffer)


if __name__ == "__main__":
    unittest.main()


def test_sam2_primary_routes(monkeypatch):
    from unittest.mock import Mock

    client = GroundedSAM2Client(socket_path="unused.sock")
    for name in ("detect_and_segment", "detect_and_segment_batch",
                 "segment_from_box", "segment_from_box_batch"):
        fn = Mock(return_value={"status": "ok"})
        monkeypatch.setattr(client, name, fn)
        args = ([{"image": 1}],) if name.endswith("batch") else (1, 2)
        assert getattr(client, name + "_primary")(*args) == {"status": "ok"}
        fn.assert_called_once_with(*args)
