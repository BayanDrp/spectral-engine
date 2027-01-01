import asyncio
import http.server
import threading
import websockets

from bridge.protocol import CLIENT_INFO, CONTROL, STATE, ERROR, encode, decode
from control.controller import Controller


class BridgeServer:
    def __init__(self, host: str, port: int, controller: Controller):
        self.host = host
        self.port = port
        self.controller = controller
        self.clients = set()
        self.sample_rate = 44100
        self._server = None

    async def handler(self, ws):
        self.clients.add(ws)
        try:
            async for text in ws:
                try:
                    msg = decode(text)
                    if msg.get("type") == CLIENT_INFO:
                        rate = int(msg["sample_rate"])
                        if not 8000 <= rate <= 192000:
                            raise ValueError("sample_rate out of range")
                        self.sample_rate = rate
                        await ws.send(encode({
                            "type": STATE,
                            "state": self.controller.snapshot(),
                            "sample_rate": self.sample_rate,
                        }))
                    elif msg.get("type") == CONTROL:
                        self.controller.apply(msg)
                        await ws.send(encode({"type": STATE, "state": self.controller.snapshot()}))
                except (ValueError, TypeError, KeyError) as exc:
                    await ws.send(encode({"type": ERROR, "message": str(exc)}))
        finally:
            self.clients.discard(ws)

    async def start(self):
        self._server = await websockets.serve(self.handler, self.host, self.port)

    async def broadcast(self, msg: dict) -> None:
        if not self.clients:
            return
        text = encode(msg)
        dead = []
        for ws in list(self.clients):
            try:
                await asyncio.wait_for(ws.send(text), timeout=0.5)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    async def close(self):
        if self._server:
            self._server.close()
            await self._server.wait_closed()
        for ws in list(self.clients):
            await ws.close()
        self.clients.clear()


def start_ui_server(directory: str, port: int):
    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=directory, **kwargs)

        def log_message(self, fmt, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), QuietHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd
