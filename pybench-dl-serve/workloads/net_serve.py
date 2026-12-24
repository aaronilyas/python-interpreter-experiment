"""Axis 3a/3b - pure-stdlib asyncio HTTP/1.1 server: SSE token streaming and
request framing/validation.  Driven by native/loadgen.c from other cores."""
import asyncio
import json
import os
import struct

from net_common import Engine, ValidationError, build_vocab, chat_checksum, chunk_obj, validate_chat

REASONS = {200: "OK", 404: "Not Found", 422: "Unprocessable Entity"}


async def read_request(reader):
    try:
        head = await reader.readuntil(b"\r\n\r\n")
    except (asyncio.IncompleteReadError, ConnectionResetError):
        return None
    lines = head.decode("latin-1").split("\r\n")
    method, target, version = lines[0].split(" ")
    headers = {}
    for ln in lines[1:]:
        if not ln:
            break
        k, _, v = ln.partition(":")
        k = k.lower()
        v = v.strip()
        headers[k] = headers[k] + ", " + v if k in headers else v
    n = int(headers.get("content-length", 0))
    body = await reader.readexactly(n) if n else b""
    return method, target, headers, body


def response(status, body, ctype="application/json"):
    return ("HTTP/1.1 %d %s\r\ncontent-type: %s\r\ncontent-length: %d\r\n\r\n"
            % (status, REASONS[status], ctype, len(body))).encode() + body


def chat(body):
    try:
        d = validate_chat(json.loads(body))
    except (ValidationError, ValueError) as e:
        return response(422, json.dumps({"error": {"type": "invalid_request", "message": str(e)}}).encode())
    out = {"id": d["id"], "object": "chat.completion", "model": d["model"],
           "usage": {"prompt_tokens": len(d["ids"]), "completion_tokens": 0},
           "checksum": chat_checksum(d)}
    return response(200, json.dumps(out).encode())


def binary(body):
    magic, rid, n, flags = struct.unpack_from("<4sIII", body)
    if magic != b"PBQ1" or len(body) != 16 + 4 * n:
        return response(422, b"{}")
    ids = struct.unpack_from("<%dI" % n, body, 16)
    return response(200, struct.pack("<4sIII", b"PBR1", rid, n, sum(ids) & 0x7FFFFFFF), "application/x-pb")


async def amain(cfg, ready):
    engine = Engine(asyncio, build_vocab(cfg["vseed"]) if cfg["mode"] == "sse" else [])
    tasks = [asyncio.create_task(engine.run())]

    async def stream(writer, body):
        b = json.loads(body)
        rid = b["id"]
        writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncache-control: no-cache\r\n"
                     b"transfer-encoding: chunked\r\n\r\n")
        q = engine.submit(b)
        last = False
        while not last:
            text, last = await q.get()
            data = b"data: " + json.dumps(chunk_obj(rid, text, last)).encode() + b"\n\n"
            writer.write(b"%x\r\n%b\r\n" % (len(data), data))
            await writer.drain()
        writer.write(b"e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n")
        await writer.drain()

    async def client(reader, writer):
        while True:
            req = await read_request(reader)
            if req is None:
                break
            method, target, headers, body = req
            if target == "/v1/completions":
                await stream(writer, body)
                continue
            if target == "/v1/chat":
                out = chat(body)
            elif target == "/v1/bin":
                out = binary(body)
            elif target == "/health":
                out = response(200, b"ok", "text/plain")
            else:
                out = response(404, b"{}")
            writer.write(out)
            await writer.drain()
        writer.close()

    if cfg.get("uds"):
        server = await asyncio.start_unix_server(client, cfg["uds"], backlog=4096)
        info = ""
    else:
        server = await asyncio.start_server(client, "127.0.0.1", 0, backlog=4096)
        info = str(server.sockets[0].getsockname()[1])
    ready(info)
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    loop.add_reader(3, stop.set)       # driver closes fd 3 when the run is over
    await stop.wait()
    loop.remove_reader(3)
    for t in tasks:
        t.cancel()
    server.close()


def serve(cfg, ready):
    asyncio.run(amain(cfg, ready))
    os._exit(0)
