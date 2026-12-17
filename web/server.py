"""
Detector de slogans de RPP en tiempo real (visualización de resultados).

- Un hilo lee el streaming del profesor con ffmpeg y lo decodifica a PCM
  mono de 22 050 Hz.
- Cada HOP = 1 s toma la última ventana de K = 2 s, extrae las mismas
  características que en el entrenamiento (src/features.py), aplica el modelo
  (models/modelo_slogans.joblib) y guarda {t_inicio, t_fin, clase, prob}.
- Una ventana se CONFIRMA como slogan si su probabilidad es ≥ UMBRAL y la ventana
  anterior que no se solapa con ella (2 s antes) dio el mismo slogan con
  probabilidad ≥ UMBRAL. Es la misma regla de "2 bloques seguidos" que se calibró
  offline.
- Las ventanas confirmadas y seguidas del mismo slogan forman una "aparición".
  Las estadísticas son las veces y el tiempo acumulado de cada slogan.
- Historial en web/data/ventanas.csv y web/data/apariciones.csv.

Ejecutar en local:
  .venv\\Scripts\\python.exe -m uvicorn web.server:app --host 127.0.0.1 --port 8000
"""
import csv
import glob
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import soundfile as sf
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import extract_features  # noqa: E402

STREAM_URL = os.environ.get("STREAM_URL",
                            "https://mdstrm.com/audio/5fab3416b5f9ef165cfab6e9/icecast.audio")
MODEL = joblib.load(ROOT / "models" / "modelo_slogans.joblib")
PIPE, FEATS, NOMBRES = MODEL["pipeline"], MODEL["atributos"], MODEL["nombres"]
CLASES = list(PIPE.classes_)
SR = MODEL["sr"]
K = MODEL["k_segmento_s"]
HOP = MODEL.get("hop_s", 1.0)
UMBRAL = float(os.environ.get("UMBRAL", MODEL.get("umbral", 0.8)))
GAP_FUSION = 3.0          # s: confirmaciones del mismo slogan a ≤ 3 s = misma aparición
DATA = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parent / "data"))
DATA.mkdir(parents=True, exist_ok=True)
WIN_CSV, EV_CSV = DATA / "ventanas.csv", DATA / "apariciones.csv"
MAX_WINDOWS = 3600        # en memoria: última hora de ventanas
CLIPS = DATA / "clips"
CLIPS.mkdir(exist_ok=True)
RING_S = 60               # s de audio que se guardan para recortar el clip de cada aparición
MARGEN_CLIP = 4.0         # s de audio antes y después de la aparición en su clip


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    base = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet", "Packages")
    hits = sorted(glob.glob(os.path.join(base, "Gyan.FFmpeg*", "ffmpeg-*", "bin", "ffmpeg.exe")))
    if hits:
        return hits[-1]
    raise RuntimeError("No se encontró ffmpeg")


class Detector:
    def __init__(self):
        self.lock = threading.Lock()
        self.windows = deque(maxlen=MAX_WINDOWS)
        self.events = self._load_events()
        self.n = 0
        self.status = "iniciando"
        self.started = time.time()
        self.last_error = ""
        self.proc_ms = 0.0
        self.audio_t0 = None
        self._open = None          # aparición en curso
        self.ring = np.zeros(0, dtype=np.float32)
        self.ring_t_end = 0.0
        self._pend = []            # apariciones cerradas que esperan el audio posterior de su clip

    # ------------------------------------------------------------ persistencia
    def _load_events(self):
        if not EV_CSV.exists():
            return []
        with open(EV_CSV, encoding="utf-8") as f:
            return [{**r, "duracion_s": float(r["duracion_s"]), "prob_media": float(r["prob_media"]),
                     "ventanas": int(r["ventanas"])} for r in csv.DictReader(f)]

    def _append(self, path, row):
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    # ------------------------------------------------------------ captura
    def run(self):
        ffmpeg = find_ffmpeg()
        while True:
            cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
                   "-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_on_network_error", "1",
                   "-reconnect_delay_max", "30", "-rw_timeout", "30000000",
                   "-i", STREAM_URL, "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
            try:
                self.status = "conectando"
                p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
                self._consume(p)
            except Exception as e:  # noqa: BLE001
                self.last_error = f"{datetime.now():%H:%M:%S} {e}"
            self.status = "reconectando"
            time.sleep(3)

    def _consume(self, p):
        hop_bytes = int(HOP * SR) * 2
        need = int(K * SR)
        buf = np.zeros(0, dtype=np.float32)
        while True:
            chunk = b""
            while len(chunk) < hop_bytes:
                part = p.stdout.read(hop_bytes - len(chunk))
                if not part:
                    p.kill()
                    return
                chunk += part
            now = time.time()
            if self.audio_t0 is None:
                self.audio_t0 = now
            self.status = "en vivo"
            samples = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0
            buf = np.concatenate([buf, samples])[-need:]
            self.ring = np.concatenate([self.ring, samples])[-RING_S * SR:]
            self.ring_t_end = now
            if len(buf) == need:
                self._classify(buf, now)

    # ------------------------------------------------------------ clasificación
    def _classify(self, y, t_fin):
        t = time.perf_counter()
        f = extract_features(y, SR)
        x = np.array([[f[c] for c in FEATS]])
        proba = PIPE.predict_proba(x)[0]
        i = int(proba.argmax())
        clase, prob = CLASES[i], float(proba[i])
        self.proc_ms = (time.perf_counter() - t) * 1000
        top = sorted(zip(CLASES, proba), key=lambda z: -z[1])[:3]
        with self.lock:
            self.n += 1
            w = {"id": self.n, "t_inicio": t_fin - K, "t_fin": t_fin, "clase": clase,
                 "prob": round(prob, 4), "candidato": clase != "OTROS" and prob >= UMBRAL,
                 "confirmado": False, "top3": [[c, round(float(p), 3)] for c, p in top]}
            # regla de 2 bloques seguidos: la ventana que termina 2 s antes (sin solape)
            prev = self._window_ending(t_fin - K)
            if w["candidato"] and prev and prev["candidato"] and prev["clase"] == clase:
                w["confirmado"] = True
                prev["confirmado"] = True
                mid = self._window_ending(t_fin - HOP)        # la ventana intermedia
                if mid and mid["clase"] == clase:
                    mid["confirmado"] = True
                self._update_event(clase, prev["t_inicio"], t_fin, [prev["prob"], prob])
            self.windows.append(w)
            self._maybe_close()
        self._append(WIN_CSV, {"id": w["id"], "hora_inicio": self._fmt(w["t_inicio"]),
                               "hora_fin": self._fmt(t_fin), "clase": clase, "prob": w["prob"],
                               "confirmado": w["confirmado"]})

    def _window_ending(self, t):
        for w in reversed(self.windows):
            if abs(w["t_fin"] - t) < HOP / 2:
                return w
            if w["t_fin"] < t - HOP:
                break
        return None

    def _update_event(self, clase, a, b, probs):
        ev = self._open
        if ev and ev["clase"] == clase and a - ev["_t_fin"] <= GAP_FUSION:
            ev["_t_fin"] = max(ev["_t_fin"], b)
            ev["_probs"] += probs
        else:
            self._close_event()
            ev = self._open = {"clase": clase, "_t_ini": a, "_t_fin": b, "_probs": list(probs)}
        ev.update({"slogan": NOMBRES.get(clase, clase), "hora_inicio": self._fmt(ev["_t_ini"]),
                   "hora_fin": self._fmt(ev["_t_fin"]), "duracion_s": round(ev["_t_fin"] - ev["_t_ini"], 1),
                   "prob_media": round(float(np.mean(ev["_probs"])), 3), "ventanas": len(ev["_probs"])})

    def _save_clip(self, ev):
        a, b = ev["_t_ini"] - MARGEN_CLIP, ev["_t_fin"] + MARGEN_CLIP
        i0 = int(len(self.ring) - (self.ring_t_end - a) * SR)
        i1 = int(len(self.ring) - (self.ring_t_end - b) * SR)
        i0, i1 = max(0, i0), min(len(self.ring), i1)
        if i1 - i0 < SR:
            return ""
        name = f"{datetime.fromtimestamp(ev['_t_ini']):%Y%m%d_%H%M%S}_{ev['clase']}.wav"
        sf.write(str(CLIPS / name), self.ring[i0:i1], SR, subtype="PCM_16")
        return name

    def _close_event(self):
        ev = self._open
        if ev:
            row = {k: ev[k] for k in ["clase", "slogan", "hora_inicio", "hora_fin", "duracion_s",
                                      "prob_media", "ventanas"]}
            row["clip"] = ""           # se guarda cuando llegue el audio posterior (ver _maybe_close)
            self.events.append(row)
            self._pend.append((ev, row))
        self._open = None

    def _maybe_close(self):
        ev = self._open
        if ev and self.windows and self.windows[-1]["t_fin"] - ev["_t_fin"] > GAP_FUSION:
            self._close_event()
        # clips pendientes: se recortan cuando el anillo ya tiene MARGEN_CLIP s después del final
        while self._pend and self.ring_t_end >= self._pend[0][0]["_t_fin"] + MARGEN_CLIP:
            ev, row = self._pend.pop(0)
            row["clip"] = self._save_clip(ev)
            self._append(EV_CSV, row)

    @staticmethod
    def _fmt(t):
        return datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S")

    # ------------------------------------------------------------ API
    def state(self, since, minutes):
        with self.lock:
            self._maybe_close()
            horizon = time.time() - minutes * 60
            wins = [w for w in self.windows if w["id"] > since and w["t_fin"] >= horizon]
            evs = list(self.events) + ([{k: self._open[k] for k in ["clase", "slogan", "hora_inicio",
                                         "hora_fin", "duracion_s", "prob_media", "ventanas"]}
                                        | {"en_curso": True}] if self._open else [])
            stats = {c: {"clase": c, "slogan": NOMBRES.get(c, c), "veces": 0, "tiempo_s": 0.0, "ultima": ""}
                     for c in CLASES if c != "OTROS"}
            for e in evs:
                s = stats.get(e["clase"])
                if s:
                    s["veces"] += 1
                    s["tiempo_s"] = round(s["tiempo_s"] + e["duracion_s"], 1)
                    s["ultima"] = e["hora_inicio"]
            n_otros = sum(1 for w in self.windows if w["clase"] == "OTROS")
            return {
                "server_time": time.time(), "status": self.status, "stream": STREAM_URL,
                "uptime_s": round(time.time() - self.started), "ventanas": self.n,
                "audio_desde": self._fmt(self.audio_t0) if self.audio_t0 else None,
                "proc_ms": round(self.proc_ms, 1), "umbral": UMBRAL, "k": K, "hop": HOP,
                "ultimo_error": self.last_error, "clases": CLASES, "nombres": NOMBRES,
                "windows": wins, "apariciones": evs[-50:][::-1], "stats": list(stats.values()),
                "pct_otros_ultima_hora": round(100 * n_otros / max(len(self.windows), 1), 1),
            }


det = Detector()
app = FastAPI(title="Detector de slogans RPP – Grupo 5")


@app.on_event("startup")
def _start():
    threading.Thread(target=det.run, daemon=True).start()


@app.api_route("/health", methods=["GET", "HEAD"])
def health():
    """Para el monitor externo que mantiene despierto el servicio (Render gratis)."""
    return {"status": det.status, "ventanas": det.n}


@app.api_route("/", methods=["GET", "HEAD"])
def index():
    # sin caché: así el navegador siempre carga la última versión de la página
    return FileResponse(Path(__file__).resolve().parent / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/state")
def api_state(since: int = 0, minutes: float = 10):
    return JSONResponse(det.state(since, minutes))


app.mount("/clips", StaticFiles(directory=CLIPS), name="clips")


@app.get("/api/apariciones.csv")
def api_events_csv():
    return FileResponse(EV_CSV) if EV_CSV.exists() else JSONResponse({"apariciones": []})
