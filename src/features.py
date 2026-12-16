"""
Características de un bloque de audio (paso "Preparación del dataset").

extract_features(y, sr) devuelve un dict con:
  - 18 estadísticos en el DOMINIO DEL TIEMPO sobre la forma de onda
  - rasgos en el DOMINIO DE LA FRECUENCIA (FFT con np.fft.rfft y STFT de librosa):
    frecuencia dominante, centroide, ancho de banda, roll-off, planitud,
    contraste espectral (7 bandas), entropía espectral, energía por bandas,
    MFCC 1–13 (media y desviación) y croma (12 clases de altura)

La misma función se usa al entrenar (offline) y en la web (tiempo real).

Uso offline:
  .venv\\Scripts\\python.exe src\\features.py
    -> data/features/features_todos.csv   (todos los bloques etiquetados)
    -> data/features/dataset.csv          (slogans + OTROS submuestreado, para modelar)
    -> data/features/ejemplo_features.csv (valores de un bloque, para el informe)
"""
import csv
import random
from pathlib import Path

import numpy as np
import librosa
from scipy import stats

SR = 22050
N_FFT = 2048
HOP = 512
EPS = 1e-12


def _entropy(p):
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def time_features(y):
    """18 estadísticos sobre las muestras x[n] del bloque."""
    a = np.abs(y)
    rms = float(np.sqrt(np.mean(y ** 2)))
    hist, _ = np.histogram(y, bins=64, range=(-1, 1))
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP)[0]
    frame_rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)[0]
    return {
        "t_media": float(np.mean(y)),
        "t_desv": float(np.std(y)),
        "t_varianza": float(np.var(y)),
        "t_asimetria": float(stats.skew(y)),
        "t_curtosis": float(stats.kurtosis(y)),
        "t_min": float(np.min(y)),
        "t_max": float(np.max(y)),
        "t_rango": float(np.ptp(y)),
        "t_p25": float(np.percentile(y, 25)),
        "t_mediana": float(np.percentile(y, 50)),
        "t_p75": float(np.percentile(y, 75)),
        "t_rms": rms,
        "t_energia": float(np.sum(y ** 2)),
        "t_factor_cresta": float(np.max(a) / (rms + EPS)),
        "t_zcr_media": float(zcr.mean()),
        "t_zcr_desv": float(zcr.std()),
        "t_entropia_amplitud": _entropy(hist / max(hist.sum(), 1)),
        "t_rms_desv": float(frame_rms.std()),      # variación de la intensidad en el bloque
    }


def freq_features(y, sr=SR):
    # FFT de todo el bloque
    X = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    f = np.fft.rfftfreq(len(y), 1 / sr)
    P = X ** 2
    Pn = P / (P.sum() + EPS)
    out = {
        "f_frec_dominante": float(f[np.argmax(X)]),
        "f_entropia_espectral": _entropy(Pn) / np.log2(len(Pn)),
        "f_energia_graves": float(Pn[f < 250].sum()),             # < 250 Hz
        "f_energia_medios": float(Pn[(f >= 250) & (f < 4000)].sum()),
        "f_energia_agudos": float(Pn[f >= 4000].sum()),           # ≥ 4 kHz
    }
    # STFT (ventanas de 2048 muestras ≈ 93 ms) -> rasgos por ventana: media y desviación
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    per_frame = {
        "centroide": librosa.feature.spectral_centroid(S=S, sr=sr)[0],
        "ancho_banda": librosa.feature.spectral_bandwidth(S=S, sr=sr)[0],
        "rolloff": librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.85)[0],
        "planitud": librosa.feature.spectral_flatness(S=S)[0],
    }
    for k, v in per_frame.items():
        out[f"f_{k}_media"] = float(v.mean())
        out[f"f_{k}_desv"] = float(v.std())
    contrast = librosa.feature.spectral_contrast(S=S, sr=sr, n_bands=6)
    for i, v in enumerate(contrast.mean(axis=1)):
        out[f"f_contraste_{i + 1}"] = float(v)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(
        librosa.feature.melspectrogram(S=S ** 2, sr=sr, n_mels=64)), n_mfcc=13)
    for i in range(13):
        out[f"mfcc{i + 1}_media"] = float(mfcc[i].mean())
        out[f"mfcc{i + 1}_desv"] = float(mfcc[i].std())
    chroma = librosa.feature.chroma_stft(S=S ** 2, sr=sr)
    for i, nota in enumerate(["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]):
        out[f"croma_{nota}"] = float(chroma[i].mean())
    return out


def extract_features(y, sr=SR):
    y = np.asarray(y, dtype=np.float32)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return {**time_features(y), **freq_features(y, SR)}


# ------------------------------------------------------------------ offline
def _one(args):
    import soundfile as sf
    path, row = args
    y, sr = sf.read(str(path), dtype="float32")
    feats = extract_features(y, sr)
    return {**row, **{k: round(v, 6) for k, v in feats.items()}}


def main():
    from joblib import Parallel, delayed

    root = Path(__file__).resolve().parents[1]
    idx = root / "data" / "segments" / "indice_segmentos.csv"
    labeled = root / "data" / "labeled"
    out = root / "data" / "features"
    out.mkdir(parents=True, exist_ok=True)

    rows = [r for r in csv.DictReader(open(idx, encoding="utf-8-sig"))
            if r["etiqueta"] != "DESCARTADO"]
    meta = ["archivo_etiquetado", "etiqueta", "marca", "origen", "inicio_s",
            "hora_inicio", "aparicion", "texto_whisper"]
    jobs = [(labeled / r["archivo_etiquetado"], {m: r[m] for m in meta}) for r in rows]
    print(f"Extrayendo características de {len(jobs)} bloques…", flush=True)
    res = Parallel(n_jobs=-2, batch_size=64, verbose=5)(delayed(_one)(j) for j in jobs)

    cols = list(res[0])
    with open(out / "features_todos.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(res)

    # dataset para modelar: todos los slogans + OTROS submuestreado (5 × la clase mayor)
    slog = [r for r in res if r["etiqueta"] != "OTROS"]
    otros = [r for r in res if r["etiqueta"] == "OTROS"]
    from collections import Counter
    cnt = Counter(r["etiqueta"] for r in slog)
    n_otros = min(len(otros), 5 * max(cnt.values()))
    otros_s = random.Random(5).sample(otros, n_otros)
    data = sorted(slog + otros_s, key=lambda r: r["archivo_etiquetado"])
    with open(out / "dataset.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(data)

    ej = next(r for r in res if r["archivo_etiquetado"] == "S01_RPP_0001.wav")
    with open(out / "ejemplo_features.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["atributo", "valor"])
        for k in cols:
            w.writerow([k, ej[k]])

    nfeat = len([c for c in cols if c not in meta])
    print(f"{nfeat} características por bloque "
          f"({len([c for c in cols if c.startswith('t_')])} en el tiempo, "
          f"{len([c for c in cols if c.startswith(('f_', 'mfcc', 'croma'))])} en la frecuencia)")
    print(f"features_todos.csv: {len(res)} filas | dataset.csv: {len(data)} filas "
          f"(OTROS submuestreado a {n_otros})")
    print("Por clase en dataset:", dict(sorted(Counter(r['etiqueta'] for r in data).items())))


if __name__ == "__main__":
    main()
