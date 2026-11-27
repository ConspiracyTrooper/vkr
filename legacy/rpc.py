"""Минимальный клиент JSON-RPC к публичному узлу Ethereum: пакетные eth_call и eth_getCode на последнем блоке."""

import json
import ssl
import time
import urllib.request

import certifi
from hypersync import signature_to_topic0

RPC     = "https://ethereum-rpc.publicnode.com"
SSL_CTX = ssl.create_default_context(cafile=certifi.where())   # у Python из uv нет системных сертификатов


# Селектор функции — первые 4 байта keccak сигнатуры
def selector(sig):
    return signature_to_topic0(sig)[:10]


# Пакетный запрос с повторами (публичный узел отвечает 429 при перегрузке)
def batch(calls, pause=0.3):
    body = json.dumps([{"jsonrpc": "2.0", "id": i, "method": m, "params": p} for i, (m, p) in enumerate(calls)]).encode()
    for attempt in range(8):
        try:
            req = urllib.request.Request(RPC, body, {"content-type": "application/json", "user-agent": "diploma-research"})
            res = json.load(urllib.request.urlopen(req, timeout=60, context=SSL_CTX))
            time.sleep(pause)
            res = sorted(res, key=lambda r: r["id"])
            return [r.get("result") for r in res]
        except Exception:
            time.sleep(2 ** attempt * 3)
    raise RuntimeError("узел не отвечает")


# eth_call без аргументов для пар (адрес, сигнатура); None, если вызов не удался
def calls(pairs, chunk=40):
    out = []
    for i in range(0, len(pairs), chunk):
        part = pairs[i:i + chunk]
        out += batch([("eth_call", [{"to": a, "data": selector(s) + extra}, "latest"]) for a, s, extra in part])
    return [None if r in (None, "0x") else r for r in out]
