"""Cliente del servicio web SW-PML de CENACE (Precios Marginales Locales).

Solo usa la biblioteca estándar, por lo que también funciona como script independiente en Python >= 3.9.

Restricciones de la API (Manual Técnico SW-PML):
  * GET https://ws01.cenace.gob.mx:8082/SWPML/SIM/{sistema}/{proceso}/{nodos}/{aaaa}/{mm}/{dd}/{aaaa}/{mm}/{dd}/{formato}
  * 1-20 NodosP por llamada (separados por coma) y 1-7 días de operación por llamada -> paginación de 7 días.
  * El MDA (día en adelanto) se publica en D-1; el MTR (tiempo real, expost) en D+7.
  * Códigos de estado: 200, 201, 204 No Content, 401 Unauthorized, 404 Not Found.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import logging
import os
import random
import ssl
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Iterable, Iterator

log = logging.getLogger("pml.extract")

BASE_URL = "https://ws01.cenace.gob.mx:8082/SWPML/SIM"
MAX_NODES_PER_CALL = 20
MAX_DAYS_PER_CALL = 7

MONCLOVA_NODES = [
    "06AEO-115", "06AHM-400", "06FRO-115", "06GRA-115", "06MON-115",
    "06MON-230", "06RGS-115", "06TKS-115", "06XOC-115",
]
FIELDS = ["proceso", "clv_nodo", "fecha", "hora", "pml", "pml_ene", "pml_per", "pml_cng"]


class ApiError(RuntimeError):
    """Error no recuperable de la API (401/404 o respuesta inválida)."""


@dataclass
class SWPMLClient:
    sistema: str = "SIN"
    base_url: str = BASE_URL
    timeout: float = 60.0
    max_retries: int = 6
    backoff_base: float = 2.0          # segundos; backoff exponencial con jitter
    min_interval: float = 1.0          # rate limit del cliente (s entre llamadas)
    verify_ssl: bool = True
    cache_dir: Path | None = None      # caché de respuestas crudas (descargas reanudables)
    _last_call: float = field(default=0.0, init=False, repr=False)

    # ------------------------------------------------------------------ URL
    def build_url(self, proceso: str, nodos: list[str], ini: date, fin: date, formato: str = "JSON") -> str:
        if not 1 <= len(nodos) <= MAX_NODES_PER_CALL:
            raise ValueError(f"La API acepta 1-{MAX_NODES_PER_CALL} nodos por llamada; se pidieron {len(nodos)}")
        ndays = (fin - ini).days + 1
        if not 1 <= ndays <= MAX_DAYS_PER_CALL:
            raise ValueError(f"La API acepta 1-{MAX_DAYS_PER_CALL} días por llamada; se pidieron {ndays}")
        return "/".join([
            self.base_url, self.sistema, proceso, ",".join(nodos),
            f"{ini:%Y}", f"{ini:%m}", f"{ini:%d}", f"{fin:%Y}", f"{fin:%m}", f"{fin:%d}", formato,
        ])

    # ------------------------------------------------------------- HTTP GET
    def _get(self, url: str) -> tuple[int, bytes]:
        ctx = ssl.create_default_context()
        if not self.verify_ssl:  # algunos equipos corporativos no reconocen la CA de CENACE
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
        req = urllib.request.Request(url, headers={"User-Agent": "pml-monclova/1.0", "Accept": "application/json"})
        for attempt in range(self.max_retries + 1):
            wait = self.min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout, context=ctx) as r:
                    return r.status, r.read()
            except urllib.error.HTTPError as e:
                if e.code in (401, 404):
                    raise ApiError(f"HTTP {e.code} en {url}") from e
                err = f"HTTP {e.code}"   # 429 / 5xx -> reintento
            except (urllib.error.URLError, TimeoutError, ConnectionError, ssl.SSLError) as e:
                err = repr(e)
            if attempt == self.max_retries:
                raise ApiError(f"Falló tras {self.max_retries} reintentos ({err}): {url}")
            sleep = self.backoff_base * 2 ** attempt + random.uniform(0, 1)
            log.warning("Intento %d fallido (%s); reintento en %.1fs", attempt + 1, err, sleep)
            time.sleep(sleep)
        raise AssertionError("unreachable")

    # -------------------------------------------------------------- parsing
    @staticmethod
    def parse(payload: bytes, proceso: str) -> list[dict]:
        text = payload.decode("utf-8-sig", errors="replace").strip()
        if not text:
            return []
        rows: list[dict] = []
        if text.startswith("{") or text.startswith("["):
            doc = json.loads(text)
            status = str(doc.get("status", "OK")) if isinstance(doc, dict) else "OK"
            if status.lower() in ("unauthorized", "not found"):
                raise ApiError(f"status={status}")
            res = doc.get("Resultados", []) if isinstance(doc, dict) else doc
            if isinstance(res, dict):
                res = [res]
            for nodo in res or []:
                vals = nodo.get("Valores", [])
                if isinstance(vals, dict):
                    vals = vals.get("Valor", [vals])
                for v in vals or []:
                    rows.append({"proceso": proceso, "clv_nodo": nodo.get("clv_nodo"), **{k: v.get(k) for k in FIELDS[2:]}})
        else:
            root = ET.fromstring(text)
            for nodo in root.iter("Nodo"):
                clv = nodo.findtext("clv_nodo")
                for v in nodo.iter("Valor"):
                    rows.append({"proceso": proceso, "clv_nodo": clv, **{k: v.findtext(k) for k in FIELDS[2:]}})
        return rows

    # -------------------------------------------------------------- fetch
    def fetch_window(self, proceso: str, nodos: list[str], ini: date, fin: date) -> list[dict]:
        cache = None
        if self.cache_dir:
            cache = Path(self.cache_dir) / proceso / f"{ini:%Y%m%d}_{fin:%Y%m%d}_{hashlib.md5(','.join(nodos).encode()).hexdigest()[:8]}.json"
            if cache.exists():
                return self.parse(cache.read_bytes(), proceso)
        status, body = self._get(self.build_url(proceso, nodos, ini, fin))
        if status == 204:
            body = b""
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(body)
        return self.parse(body, proceso)

    def fetch(self, proceso: str, nodos: list[str], start: date, end: date) -> Iterator[dict]:
        for chunk in chunks(nodos, MAX_NODES_PER_CALL):
            for ini, fin in windows(start, end, MAX_DAYS_PER_CALL):
                rows = self.fetch_window(proceso, chunk, ini, fin)
                log.info("%s %s..%s nodos=%d -> %d filas", proceso, ini, fin, len(chunk), len(rows))
                yield from rows


def windows(start: date, end: date, size: int) -> Iterator[tuple[date, date]]:
    cur = start
    while cur <= end:
        fin = min(cur + timedelta(days=size - 1), end)
        yield cur, fin
        cur = fin + timedelta(days=1)


def chunks(xs: list, n: int) -> Iterable[list]:
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def download(out_csv: Path, start: date, end: date, procesos=("MDA", "MTR"), nodos=MONCLOVA_NODES,
             cache_dir: Path | None = None, verify_ssl: bool = True) -> int:
    client = SWPMLClient(cache_dir=cache_dir, verify_ssl=verify_ssl)
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    opener = gzip.open if out_csv.suffix == ".gz" else open
    with opener(out_csv, "wt", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for proceso in procesos:
            for row in client.fetch(proceso, list(nodos), start, end):
                w.writerow(row)
                n += 1
    log.info("Listo: %d filas -> %s", n, out_csv)
    return n


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Descarga los PML de CENACE (SW-PML) de los nodos de la zona de carga Monclova")
    p.add_argument("--start", default="2024-01-01")
    p.add_argument("--end", default="2025-06-30")
    p.add_argument("--procesos", default="MDA,MTR")
    p.add_argument("--nodos", default=",".join(MONCLOVA_NODES))
    p.add_argument("--out", default="data/raw/pml_monclova.csv.gz")
    p.add_argument("--cache", default="")
    p.add_argument("--insecure", action="store_true", help="omitir la verificación del certificado TLS")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    download(Path(a.out), date.fromisoformat(a.start), date.fromisoformat(a.end),
             a.procesos.split(","), a.nodos.split(","), Path(a.cache) if a.cache else None,
             verify_ssl=not a.insecure)


if __name__ == "__main__":
    main()
