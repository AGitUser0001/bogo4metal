"""Strict local stand-in for the bogosort server.

Usage: python3 Tests/mock_server.py [PORT]
       BOGO_UUID=0 BOGO_NICK=test BOGO_CODE=0 \
           .build/release/bogo4metal run --server http://127.0.0.1:PORT --seconds 20

It replays every report and, unlike the real server, also flags a best that was
found before the previous report. It hands out one small lease, replaces another
one midway and drops the connection once. A summary is printed after "stop".
"""
import base64, hashlib, json, socket, struct, sys, time

M64, M32, G = 2**64 - 1, 2**32 - 1, 0x9E3779B97F4A7C15
VERSION = 1780587689532


def shuffle(seed, index):
    z = (seed + index * G) & M64
    words = []
    for _ in range(2):
        z = (z + G) & M64
        v = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
        v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & M64
        v ^= v >> 31
        words += [v & M32, v >> 32]
    s = words if any(words) else [1, 0, 0, 0]
    rotl = lambda x, k: ((x << k) | (x >> (32 - k))) & M32
    deck = list(range(1, 26))
    for i in range(24, 0, -1):
        while True:
            r = (rotl((s[0] + s[3]) & M32, 7) + s[0]) & M32
            t = (s[1] << 9) & M32
            s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t
            s[3] = rotl(s[3], 11)
            if r >= 2**32 % (i + 1):
                break
        j = r % (i + 1)
        deck[i], deck[j] = deck[j], deck[i]
    return deck


class Client:
    def __init__(self, conn):
        self.conn = conn
        self.file = conn.makefile("rb")

    def send(self, message, opcode=1):
        data = message if isinstance(message, bytes) else json.dumps(message).encode()
        head = bytes([0x80 | opcode]) + (bytes([len(data)]) if len(data) < 126 else b"\x7e" + struct.pack(">H", len(data)))
        self.conn.sendall(head + data)

    def receive(self):
        while True:
            head = self.file.read(2)
            if len(head) < 2:
                return None
            size = head[1] & 127
            if size == 126:
                size = struct.unpack(">H", self.file.read(2))[0]
            mask, data = self.file.read(4), self.file.read(size)
            data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
            opcode = head[0] & 15
            if opcode == 8:
                return None
            if opcode == 9:
                self.send(data, 10)
            if opcode == 1:
                return json.loads(data)


LEASES = [(2**64 - 5, 10**14), (12345, 10**14), (777, 3 * 10**9 + 7), (99, 10**14)]
stats = dict(accepted=0, stale_seed=0, problems=[], connections=0, leases=0, bests={})


def serve(client):
    stats["connections"] += 1
    assert client.receive()["type"] == "hello"
    client.send({"type": "welcome", "lifetime_shuffles": 0, "all_time_best": 0})
    lease, total, last = None, 0, 0.0

    def assign():
        nonlocal lease, total
        lease, total = LEASES[min(stats["leases"], len(LEASES) - 1)], 0
        stats["leases"] += 1
        client.send({"type": "job", "seed": str(lease[0]), "count": lease[1]})

    assign()
    while (m := client.receive()) is not None:
        if m["type"] == "stop":
            return True
        if m["seed"] != str(lease[0]):
            stats["stale_seed"] += 1
            client.send({"type": "rejected", "reason": "unknown_seed"})
            continue
        now, deck = time.time(), shuffle(lease[0], m["best_index"])
        problem = None
        if not total < m["total_done"] <= lease[1]:
            problem = "bad_total"
        elif deck != m["best_arr"] or sum(v == i + 1 for i, v in enumerate(deck)) != m["best_correct"]:
            problem = "verify_mismatch"
        elif not total <= m["best_index"] < m["total_done"]:
            problem = "best is not from this report window"
        elif now - last < 0.5 and m["total_done"] != lease[1]:
            problem = "reporting too often"
        if problem:
            stats["problems"].append(problem)
            client.send({"type": "rejected", "reason": problem})
            continue
        client.send({"type": "credited", "credit": m["total_done"] - total})
        total, last = m["total_done"], now
        stats["accepted"] += 1
        stats["bests"][m["best_correct"]] = stats["bests"].get(m["best_correct"], 0) + 1
        if total == lease[1]:
            assign()
        elif stats["accepted"] == 3:
            assign()  # replace the lease while it is being scanned
        elif stats["accepted"] == 6 and stats["connections"] == 1:
            return False  # drop the connection


listener = socket.create_server(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 18765))
listener.settimeout(60)
finished = False
while not finished:
    conn, _ = listener.accept()
    client = Client(conn)
    request, headers = client.file.readline().decode(), {}
    while line := client.file.readline().decode().strip():
        key, value = line.split(":", 1)
        headers[key.lower()] = value.strip()
    if "sec-websocket-key" in headers:
        key = headers["sec-websocket-key"] + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
        accept = base64.b64encode(hashlib.sha1(key.encode()).digest()).decode()
        conn.sendall(f"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n".encode())
        finished = serve(client)
        conn.shutdown(socket.SHUT_RDWR)
    else:
        body = json.dumps({"version": VERSION})
        conn.sendall(f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n{body}".encode())
    client.file.close()
    conn.close()
print(json.dumps(stats))
sys.exit(bool(stats["problems"]) or stats["leases"] < 4)
