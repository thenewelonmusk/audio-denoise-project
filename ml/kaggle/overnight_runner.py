"""Overnight Kaggle runner: GTCRN/DTLN students vs DFN3 teacher — self-contained.

Runs on a fresh Kaggle T4 slot (no repo needed). Phases:
  setup  - install deepfilternet the robust way (libdf wheel -> rust fallback,
           --no-deps, io.py patch) + deps
  data   - VIVOS + ViNeu (gdown), DEMAND 48 kHz stream (first DEMAND_TRAIN_H h =
           training noise, next DEMAND_EVAL_H h = held-out eval noise), RIRs
           (kagglehub) + DATA AUDIT (counts, hours, sr, silence, drops)
  gen    - deterministic on-the-fly mixed 3 s segments @16 kHz (float16 npy):
           noisy + clean (+ DFN3 teacher estimate when --distill). Also builds a
           frozen 20-pair eval set (VIVOS test + DEMAND beyond the training
           cache) and records the DFN3 teacher's metrics on it (baseline).
  gen48  - same at NATIVE 48 kHz for fullband students (E: gtcrn48) and the
           bandwidth-extension branch (C: bwe): stores noisy48 + clean48 +
           DFN3 teacher48 (fullband, no resample penalty) + dtln_v1 lowband48
           (the C input). Eval48 pairs + DFN3/dtln baselines included.
  train  - student training (--student gtcrn|dtln|gtcrn48|bwe, --targets
           clean|teacher, --loss default|pesq|comb), eval every epoch, JSONL
           metrics, time cap. --sr 48000 selects the gen48 data + 48k models.

Usage (one chained overnight job per slot):
  python overnight_runner.py --phase setup
  python overnight_runner.py --phase data
  python overnight_runner.py --phase gen --distill --seg-hours 6
  python overnight_runner.py --phase train --student gtcrn --targets teacher \
      --loss default --max-hours 8.5
Local training (after pulling gen48 data):
  python overnight_runner.py --work-dir D:/data/overnight --phase train \
      --sr 48000 --student gtcrn48 --targets teacher --max-hours 6
"""
import argparse
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SEED = 1234
SR = 48000
STUDENT_SR = 16000
SEG_SEC = 3.0
SEG = int(SEG_SEC * STUDENT_SR)
SNRS = [-5, 0, 5, 10, 20, 40]
P_NOISE_ONLY = 0.05
P_REVERB = 0.3
DEMAND_TRAIN_H = 4.0
DEMAND_EVAL_H = 0.5
NUM_EVAL_PAIRS = 20
GDRIVE_VIVOS_ID = "1vY4GK8ET4L2GajCyP6nZOOcIrItTWfde"
GDRIVE_VIENUE_ID = "1QQVMjHwoPYb5mYzC2nqoFwW-MnQ6-QjL"
WORK = Path(os.environ.get("KG_WORK", "/kaggle/working/overnight"))
DATA = Path(os.environ.get("KG_DATA", "/kaggle/working/data"))

# ---------------------------------------------------------------- setup phase
def phase_setup():
    import importlib
    import importlib.util
    import pathlib

    def sh(cmd, check=True):
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if check and r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-2000:])
            raise RuntimeError(f"failed: {cmd}")
        return r

    sh("pip install -q soundfile kagglehub gdown loguru appdirs icecream scipy")
    sh("pip install -q pystoi torch_pesq matplotlib", check=False)
    sh("apt-get install -y -qq p7zip-full p7zip-rar ffmpeg", check=False)   # ViNeu rar + DEMAND ogg
    import shutil as _shutil
    assert _shutil.which("7z"), "7z not available after apt install"

    def have_libdf():
        importlib.invalidate_caches()
        try:
            import libdf  # noqa
            return True
        except Exception:
            return False

    if not have_libdf():
        r = sh("pip install -q --no-deps --only-binary=:all: deepfilterlib==0.5.6", check=False)
        if r.returncode != 0 or not have_libdf():
            print("no prebuilt libdf -> building from source (~2-4 min)")
            sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
            env_path = os.path.expanduser("~/.cargo/bin")
            os.environ["PATH"] = env_path + os.pathsep + os.environ.get("PATH", "")
            os.environ["PYO3_USE_ABI3_FORWARD_COMPATIBILITY"] = "1"
            sh("pip install -q --no-deps deepfilterlib==0.5.6")
    assert have_libdf(), "libdf failed to import"
    sh("pip install -q --no-deps deepfilternet==0.5.6")
    importlib.invalidate_caches()
    io_py = pathlib.Path(importlib.util.find_spec("df").submodule_search_locations[0]) / "io.py"
    import ast
    import re as _re
    txt = io_py.read_text()
    canonical = ("try:\n"
                 "    from torchaudio.backend.common import AudioMetaData\n"
                 "except Exception:  # removed in newer torchaudio\n"
                 "    from typing import Any as AudioMetaData\n")
    # collapse ANY prior state (original / broken / double-patched) into the canonical block
    txt = _re.sub(
        r"try:\n(?:\s+try:\n)?\s*from torchaudio\.backend\.common import AudioMetaData\n"
        r"(?:\s*except Exception:[^\n]*\n\s*from typing import Any as AudioMetaData\n)+",
        canonical, txt)
    if "torchaudio.backend.common" in txt and "from typing import Any as AudioMetaData" not in txt:
        txt = txt.replace("from torchaudio.backend.common import AudioMetaData", canonical.rstrip("\n"))
    ast.parse(txt)   # never write a syntactically broken io.py
    io_py.write_text(txt)
    import df  # noqa
    from df.enhance import init_df  # noqa
    import libdf  # noqa
    print("[setup] deps ok | python", sys.version.split()[0])

# ---------------------------------------------------------------- data phase
def _load48(path):
    import soundfile as sf
    from scipy.signal import resample_poly
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = math.gcd(SR, int(sr))
        x = resample_poly(x, SR // g, int(sr) // g).astype("float32")
    return np.nan_to_num(x).astype("float32")

def phase_data():
    import glob
    import shutil
    import soundfile as sf
    import gdown
    import kagglehub

    assert shutil.which("7z"), "7z missing - run --phase setup first"
    DATA.mkdir(parents=True, exist_ok=True)
    (WORK / "models_out").mkdir(parents=True, exist_ok=True)

    # VIVOS
    vivos_zip = DATA / "vivos.zip"
    if not vivos_zip.exists():
        gdown.download(id=GDRIVE_VIVOS_ID, output=str(vivos_zip), quiet=False)
    if not glob.glob(str(DATA / "**/waves"), recursive=True):
        subprocess.run(["unzip", "-q", "-o", str(vivos_zip), "-d", str(DATA)], check=True)
    # ViNeu: EXCLUDED from the overnight pipeline - the Kaggle rar codec produced
    # 9,668 unreadable files (data audit); VIVOS multi-speaker is the primary pool.
    # (The archive itself is fine - extract locally if 48 kHz speech is ever needed.)

    # DEMAND 48 kHz: first DEMAND_TRAIN_H h -> training noise; next DEMAND_EVAL_H h -> eval
    demand_train = DATA / "demand_train"
    demand_eval = DATA / "demand_eval"
    demand_train.mkdir(exist_ok=True)
    demand_eval.mkdir(exist_ok=True)
    have_train = sum(sf.info(f).frames / sf.info(f).samplerate
                     for f in glob.glob(str(demand_train / "*.wav")))
    have_eval = sum(sf.info(f).frames / sf.info(f).samplerate
                    for f in glob.glob(str(demand_eval / "*.wav")))
    if have_train < DEMAND_TRAIN_H * 3600 or have_eval < DEMAND_EVAL_H * 3600:
        subprocess.run(["pip", "-q", "install", "datasets"], check=True)
        from datasets import load_dataset, Features, Value
        ds = load_dataset("philgzl/demand", split="48k", streaming=True,
                          features=Features({"audio": Value("binary"), "name": Value("string")}))
        train_s = eval_s = 0.0
        for item in ds:
            name = os.path.basename(item["name"]).replace(".ogg", "")
            if train_s < DEMAND_TRAIN_H * 3600:
                out_dir = demand_train
                train_s += _decode_ogg(item["audio"], name, out_dir)
            elif eval_s < DEMAND_EVAL_H * 3600:
                out_dir = demand_eval
                eval_s += _decode_ogg(item["audio"], name, out_dir)
            else:
                break
    # RIRs
    rir_dir = None
    try:
        rir_dir = kagglehub.dataset_download("tunguz/bird-big-impulse-response-dataset")
    except Exception as e:
        print("[data] RIR download failed:", str(e)[:120])

    # ESC-50 environmental noise (supplement: DEMAND mirror is smaller than documented)
    esc_dir = DATA / "esc50"
    if not glob.glob(str(esc_dir / "**/*.wav"), recursive=True):
        try:
            esc_zip = DATA / "esc50.zip"
            if not esc_zip.exists():
                subprocess.run(["wget", "-q", "-O", str(esc_zip),
                                "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"],
                               check=True)
            subprocess.run(["unzip", "-q", "-o", str(esc_zip), "-d", str(esc_dir)], check=True)
        except Exception as e:
            print("[data] ESC-50 download failed:", str(e)[:120])
    audit = {"vivos_train": len(glob.glob(str(DATA / "**/train/**/*.wav"), recursive=True)),
             "vivos_test": len(glob.glob(str(DATA / "**/test/**/*.wav"), recursive=True)),
             "vieneu": len(glob.glob(str(DATA / "**/*vieneu*.wav"), recursive=True)),
             "demand_train_clips": len(glob.glob(str(demand_train / "*.wav"))),
             "demand_eval_clips": len(glob.glob(str(demand_eval / "*.wav")))}
    # quality audit: validate EVERY pool file (tolerate corrupt/partial extracts),
    # record sr/hours/silence stats; gen only uses the validated lists
    pools_all = {"vivos_train": glob.glob(str(DATA / "**/train/**/*.wav"), recursive=True),
                 "vieneu": glob.glob(str(DATA / "**/*vieneu*.wav"), recursive=True),
                 "demand_train": glob.glob(str(demand_train / "*.wav")),
                 "demand_eval": glob.glob(str(demand_eval / "*.wav")),
                 "esc50": glob.glob(str(esc_dir / "**/*.wav"), recursive=True)}
    valid, dropped = {}, {}
    sample_check = []
    for pool, files in pools_all.items():
        ok = []
        for f in files:
            try:
                i = sf.info(f)
                if i.frames <= 0:
                    raise ValueError("empty")
                ok.append(f)
            except Exception:
                dropped.setdefault(pool, []).append(os.path.basename(f))
        valid[pool] = ok
    audit["valid_counts"] = {k: len(v) for k, v in valid.items()}
    audit["dropped_counts"] = {k: len(v) for k, v in dropped.items() if v}
    audit["dropped_examples"] = {k: v[:5] for k, v in dropped.items() if v}
    audit["demand_train_hours"] = round(sum(sf.info(f).frames / sf.info(f).samplerate
                                            for f in valid["demand_train"]) / 3600, 2)
    audit["demand_eval_hours"] = round(sum(sf.info(f).frames / sf.info(f).samplerate
                                           for f in valid["demand_eval"]) / 3600, 2)
    audit["rir_dir"] = str(rir_dir) if rir_dir else None
    for f in (valid["vivos_train"][:3] + valid["vieneu"][:3]):
        try:
            i = sf.info(f)
            x, _ = sf.read(f, dtype="float32")
            sample_check.append({"file": os.path.basename(f), "sr": i.samplerate,
                                 "dur_s": round(i.frames / i.samplerate, 2),
                                 "silence_frac": round(float((np.abs(x) < 1e-4).mean()), 3)})
        except Exception as e:
            sample_check.append({"file": os.path.basename(f), "error": str(e)[:80]})
    audit["spot_checks"] = sample_check
    (WORK / "valid_files.json").write_text(json.dumps(valid, indent=2))
    (WORK / "data_audit.json").write_text(json.dumps(audit, indent=2))
    print("[data] audit:", json.dumps(audit, indent=2))
    assert audit["valid_counts"]["vivos_train"] > 1000, "corpus download failed"
    # ViNeu: rar codec on the Kaggle image produced unreadable files -> excluded
    # (students are 16 kHz anyway; VIVOS real multi-speaker speech is the primary pool)
    assert audit["demand_train_hours"] >= 1.0, "DEMAND training cache incomplete"

def _load_dtln_student(weights_path, device):
    """Load the trained dtln_v1 student (16 kHz) for lowband precompute."""
    import torch.nn as nn

    class DTLN16(nn.Module):
        def __init__(s, n_fft=512, hop=128, hidden=196):
            super().__init__()
            s.n_fft, s.hop = n_fft, hop
            s.register_buffer("window", torch.hann_window(n_fft), persistent=False)
            s.rnn1 = nn.LSTM(n_fft // 2 + 1, hidden, batch_first=True)
            s.mask1 = nn.Linear(hidden, n_fft // 2 + 1)
            s.rnn2 = nn.LSTM((n_fft // 2 + 1) * 2, hidden, batch_first=True)
            s.mask2 = nn.Linear(hidden, n_fft // 2 + 1)
        def forward(s, x):
            spec = torch.stft(x, s.n_fft, s.hop, window=s.window.to(x.device),
                              return_complex=True).transpose(1, 2)
            mag = spec.abs()
            m1 = torch.sigmoid(s.mask1(torch.relu(s.rnn1(mag)[0])))
            enh1 = spec * m1
            m2 = torch.sigmoid(s.mask2(torch.relu(s.rnn2(torch.cat([mag, enh1.abs()], -1))[0])))
            return torch.istft((enh1 * m2).transpose(1, 2), n_fft=s.n_fft,
                               hop_length=s.hop, window=s.window.to(x.device),
                               length=x.shape[-1])

    dtln = DTLN16().to(device)
    sd = torch.load(weights_path, map_location="cpu", weights_only=True)
    missing, unexpected = dtln.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    return dtln.eval()


def phase_gen48(args):
    """48 kHz triples for fullband students (D) and the BWE branch (C):
    noisy48 + clean48 + DFN3 teacher48 (native fullband) + dtln_v1 lowband48.
    Eval48 pairs + DFN3/dtln baselines included."""
    import soundfile as sf
    from scipy.signal import resample_poly
    from df.enhance import init_df

    out = WORK / "data48"
    out.mkdir(parents=True, exist_ok=True)
    eval_dir = WORK / "eval48"
    eval_dir.mkdir(exist_ok=True)
    pools = _pools()
    assert pools["vivos"] and pools["noise"], "corpora missing - run --phase data"
    n_segs = int(args.seg_hours * 3600 / SEG_SEC)
    print(f"[gen48] {n_segs} segments ({args.seg_hours} h) at 48 kHz")

    teacher, df_state, _ = init_df(model_base_dir="DeepFilterNet3")
    teacher.eval()
    dtln = _load_dtln_student(args.dtln_weights, DEV)

    def to16(x48):
        return _resample(x48, SR, STUDENT_SR)

    def from16(x16):
        return _resample(x16.astype("float32"), STUDENT_SR, SR)

    manifest = []
    t0 = time.time()
    for i in range(n_segs):
        rng = np.random.default_rng(SEED + 31_000 + i)
        noisy48, clean48 = _mix(pools, rng, rir_on=False)   # reverb handled by fullband student later
        noisy16 = _resample(noisy48, SR, STUDENT_SR)
        with torch.no_grad():
            low16 = dtln(torch.from_numpy(noisy16)[None].to(DEV)).cpu().numpy()[0]
            teacher48 = enhance48(teacher, df_state, torch.from_numpy(noisy48)[None]).numpy()[0]
        lowband48 = _resample(low16, STUDENT_SR, SR)
        np.save(out / f"noisy_{i:05d}.npy", noisy48.astype("float16"))
        np.save(out / f"clean_{i:05d}.npy", clean48.astype("float16"))
        np.save(out / f"teacher_{i:05d}.npy", teacher48.astype("float16"))
        np.save(out / f"lowband_{i:05d}.npy", lowband48.astype("float16"))
        manifest.append({"i": i})
        if i % 250 == 0:
            rate = (i + 1) / max(time.time() - t0, 1e-9)
            print(f"[gen48] {i+1}/{n_segs} ({rate:.1f} seg/s, eta "
                  f"{(n_segs - i - 1) / max(rate, 1e-9) / 60:.0f} min)", flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest))
    print(f"[gen48] done: {n_segs} segments in {(time.time()-t0)/60:.1f} min")

    # eval48 pairs: VIVOS test + DEMAND eval noise (disjoint from training pools)
    import glob as _g
    vivos_test = sorted(_g.glob(str(DATA / "**/test/**/*.wav"), recursive=True))
    eval_noise = sorted(_g.glob(str(DATA / "demand_eval/*.wav")))
    assert vivos_test and eval_noise, "eval sources missing"
    baselines = {"dfn3_teacher": [], "dtln_lowband": [], "noisy": []}
    for i in range(NUM_EVAL_PAIRS):
        rng = np.random.default_rng(SEED + 55_000 + i)
        clean_f = vivos_test[i % len(vivos_test)]
        noise_f = eval_noise[int(rng.integers(0, len(eval_noise)))]
        pools_eval = {"vivos": vivos_test, "vieneu": [], "noise": eval_noise, "rirs": []}
        noisy48, clean48 = _mix(pools_eval, rng, rir_on=False)
        noisy16 = _resample(noisy48, SR, STUDENT_SR)
        with torch.no_grad():
            low16 = dtln(torch.from_numpy(noisy16)[None].to(DEV)).cpu().numpy()[0]
            teacher_est = enhance48(teacher, df_state, torch.from_numpy(noisy48)[None]).numpy()[0]
        lowband48 = _resample(low16, STUDENT_SR, SR)
        np.save(eval_dir / f"noisy_{i:02d}.npy", noisy48.astype("float16"))
        np.save(eval_dir / f"clean_{i:02d}.npy", clean48.astype("float16"))
        np.save(eval_dir / f"lowband_{i:02d}.npy", lowband48.astype("float16"))
        n = min(len(clean48), len(noisy48))
        baselines["noisy"].append(round(si_sdr(clean48[:n], noisy48[:n]), 3))
        baselines["dfn3_teacher"].append(round(si_sdr(clean48[:n], teacher_est[:n]), 3))
        baselines["dtln_lowband"].append(round(si_sdr(clean48[:n], lowband48[:n]), 3))
    eval_meta = {"pairs": NUM_EVAL_PAIRS,
                 "baselines_mean": {k: round(float(np.mean(v)), 3) for k, v in baselines.items()},
                 "baselines_per_pair": baselines}
    (eval_dir / "meta.json").write_text(json.dumps(eval_meta, indent=2))
    print(f"[gen48] eval48 baselines: {eval_meta['baselines_mean']}")

def _decode_ogg(audio_bytes, name, out_dir) -> float:
    import soundfile as sf
    out = out_dir / (name + ".wav")
    if out.exists():
        return sf.info(str(out)).frames / sf.info(str(out)).samplerate
    raw = out_dir / (name + ".part.ogg")
    with open(raw, "wb") as f:
        f.write(audio_bytes)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-ar", "48000",
                    "-ac", "1", str(out)], check=True)
    os.remove(raw)
    i = sf.info(str(out))
    if i.samplerate != 48000:
        os.remove(out)
        raise RuntimeError(f"DEMAND segment failed 48 kHz decode: {name}")
    return i.frames / i.samplerate

# ---------------------------------------------------------------- gen phase
def _pools():
    """Pools restricted to files that passed the data-quality validation."""
    import glob
    valid_file = WORK / "valid_files.json"
    if valid_file.exists():
        v = json.loads(valid_file.read_text())
        return {"vivos": v["vivos_train"], "vieneu": v["vieneu"],
                "noise": v["demand_train"] + v.get("esc50", []), "rirs": []}
    return {"vivos": sorted(glob.glob(str(DATA / "**/train/**/*.wav"), recursive=True)),
            "vieneu": sorted(glob.glob(str(DATA / "**/*vieneu*.wav"), recursive=True)),
            "noise": sorted(glob.glob(str(DATA / "demand_train/*.wav"))
                            + glob.glob(str(DATA / "esc50/**/*.wav"), recursive=True)),
            "rirs": []}

def _mix(pools, rng, rir_on):
    import soundfile as sf
    from scipy.signal import resample_poly, fftconvolve

    def load48(path):
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        if sr != SR:
            g = math.gcd(SR, int(sr))
            x = resample_poly(x, SR // g, int(sr) // g).astype("float32")
        return np.nan_to_num(x).astype("float32")

    def rand_seg(x, n):
        if x.size <= n:
            return x.copy()
        s = int(rng.integers(0, x.size - n + 1))
        return x[s : s + n].copy()

    SEG48 = SEG_SEC * SR
    # clean: VIVOS primary; ViNeu (if available) with 0.4 weight; concat-fill segment
    clean = np.zeros(0, dtype="float32")
    while clean.size < SEG48:
        pool = pools["vivos"]
        if pools.get("vieneu") and rng.random() < 0.4:
            pool = pools["vieneu"]
        f = pool[int(rng.integers(0, len(pool)))]
        clean = np.concatenate([clean, load48(f)])
    s = int(rng.integers(0, clean.size - int(SEG48) + 1))
    clean = clean[s : s + int(SEG48)]
    if rir_on and pools["rirs"] and rng.random() < P_REVERB:
        rir = load48(pools["rirs"][int(rng.integers(0, len(pools["rirs"])))])[: SR // 2]
        rev = fftconvolve(clean, rir)[: clean.size].astype("float32")
        peak = float(np.abs(rev).max()) + 1e-10
        if peak > 0.9:
            clean = (rev * (0.9 / peak)).astype("float32")
        else:
            clean = rev
    noise = load48(pools["noise"][int(rng.integers(0, len(pools["noise"])))])
    noise = rand_seg(noise, int(SEG48))
    if rng.random() < P_NOISE_ONLY:
        clean = np.zeros(int(SEG48), dtype="float32")
    snr = float(SNRS[int(rng.integers(0, len(SNRS)))])
    c_rms = float(np.sqrt(np.mean(clean ** 2))) + 1e-10
    n_rms = float(np.sqrt(np.mean(noise ** 2))) + 1e-10
    noise = noise * (c_rms * 10 ** (-snr / 20) / n_rms)
    noisy = np.clip(clean + noise, -1, 1).astype("float32")
    return noisy, clean

def phase_gen(args):
    import numpy as np
    import soundfile as sf
    from df.enhance import init_df

    out = WORK / ("data_distill" if args.distill else "data_scratch")
    out.mkdir(parents=True, exist_ok=True)
    eval_dir = WORK / "eval_pairs"
    eval_dir.mkdir(exist_ok=True)
    pools = _pools()
    assert pools["vivos"] and pools["noise"], "corpora missing - run --phase data"
    print(f"[gen] pools: vivos={len(pools['vivos'])} vieneu={len(pools['vieneu'])} "
          f"noise={len(pools['noise'])}")
    n_segs = int(args.seg_hours * 3600 / SEG_SEC)
    print(f"[gen] {n_segs} segments ({args.seg_hours} h), distill={args.distill}")

    teacher = None
    if args.distill:
        teacher, df_state, _ = init_df(model_base_dir="DeepFilterNet3")
        teacher.eval()

    from scipy.signal import resample_poly

    def to16k(x):
        g = math.gcd(STUDENT_SR, SR)
        return resample_poly(x, STUDENT_SR // g, SR // g).astype("float16")

    manifest = []
    t0 = time.time()
    for i in range(n_segs):
        rng = np.random.default_rng(SEED + i)
        noisy, clean = _mix(pools, rng, rir_on=True)
        rec = {"i": i}
        if args.distill:
            with torch.no_grad():
                est = enhance48(teacher, df_state, torch.from_numpy(noisy)[None]).numpy()[0]
            np.save(out / f"teacher_{i:05d}.npy", to16k(est))
            rec["teacher"] = f"teacher_{i:05d}.npy"
        np.save(out / f"noisy_{i:05d}.npy", to16k(noisy))
        np.save(out / f"clean_{i:05d}.npy", to16k(clean))
        manifest.append(rec)
        if i % 500 == 0:
            rate = (i + 1) / max(time.time() - t0, 1e-9)
            eta = (n_segs - i - 1) / max(rate, 1e-9) / 60
            print(f"[gen] {i+1}/{n_segs} ({rate:.1f} seg/s, eta {eta:.0f} min)", flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest))
    print(f"[gen] done: {n_segs} segments in {(time.time()-t0)/60:.1f} min")

    # frozen 20-pair eval set: VIVOS TEST speakers + DEMAND noise beyond the train cache
    import glob as _g
    vivos_test = sorted(_g.glob(str(DATA / "**/test/**/*.wav"), recursive=True))
    eval_noise = sorted(_g.glob(str(DATA / "demand_eval/*.wav")))
    assert vivos_test and eval_noise, "eval sources missing"
    eval_meta = {"pairs": [], "teacher_metrics": []}
    eval_rng = np.random.default_rng(SEED + 777)
    for i in range(NUM_EVAL_PAIRS):
        rng = np.random.default_rng(SEED + 777 + i)
        clean_f = vivos_test[i % len(vivos_test)]
        noise_f = eval_noise[int(rng.integers(0, len(eval_noise)))]
        pools_eval = {"vivos": vivos_test, "vieneu": [], "noise": eval_noise,
                      "rirs": pools["rirs"]}
        noisy, clean = _mix(pools_eval, rng, rir_on=False)
        np.save(eval_dir / f"noisy_{i:02d}.npy", to16k(noisy))
        np.save(eval_dir / f"clean_{i:02d}.npy", to16k(clean))
        eval_meta["pairs"].append(i)
    (eval_dir / "meta.json").write_text(json.dumps(eval_meta))

    # DFN3 teacher baseline on the same eval pairs (the reference for the report)
    if teacher is not None:
        t_rows = []
        for i in range(NUM_EVAL_PAIRS):
            noisy = np.load(eval_dir / f"noisy_{i:02d}.npy").astype("float32")
            clean = np.load(eval_dir / f"clean_{i:02d}.npy").astype("float32")
            noisy48 = _upsample48(noisy)
            with torch.no_grad():
                est = enhance48(teacher, df_state, torch.from_numpy(noisy48)[None]).numpy()[0]
            est16 = _resample(est, SR, STUDENT_SR)
            t_rows.append({"i": i,
                           "si_sdr_noisy": round(si_sdr(clean, noisy), 3),
                           "si_sdr_teacher": round(si_sdr(clean, est16), 3)})
        m_noisy = round(float(np.mean([r["si_sdr_noisy"] for r in t_rows])), 3)
        m_teacher = round(float(np.mean([r["si_sdr_teacher"] for r in t_rows])), 3)
        eval_meta["teacher_baseline"] = {"si_sdr_noisy": m_noisy, "si_sdr_teacher": m_teacher}
        (eval_dir / "meta.json").write_text(json.dumps(eval_meta))
        print(f"[gen] DFN3 teacher baseline on eval pairs: noisy {m_noisy} -> teacher {m_teacher} dB")

# ---------------------------------------------------------------- train phase
def _models(sr=16000):
    """Inline copies of ml/training/archs_tiny.py (slot has no repo).
    sr=48000 returns the fullband variants: gtcrn48 (n_fft 2048) + bwe."""
    import torch.nn as nn

    def erb_groups(n_freq, n_bands):
        edges = torch.linspace(0, n_freq, n_bands + 1).round().long()
        mat = torch.zeros(n_bands, n_freq)
        for b in range(n_bands):
            lo, hi = int(edges[b]), int(max(edges[b + 1], edges[b] + 1))
            mat[b, lo:hi] = 1.0 / max(hi - lo, 1)
        return mat

    class ConvBlock(nn.Module):
        def __init__(s, ci, co):
            super().__init__()
            s.t = nn.Conv2d(ci, co, (3, 1), padding=(1, 0))
            s.s = nn.Conv2d(co, co, (1, 5), padding=(0, 2))
            s.act = nn.GELU()
        def forward(s, x):
            return s.act(s.s(s.act(s.t(x))))

    class UpBlock(nn.Module):
        def __init__(s, ci, csk, co):
            super().__init__()
            s.t = nn.ConvTranspose2d(ci, co, (3, 1), padding=(1, 0))
            s.s = nn.Conv2d(co + csk, co, (1, 5), padding=(0, 2))
            s.act = nn.GELU()
        def forward(s, x, skip):
            x = s.act(s.t(x))
            x = F.interpolate(x, size=(x.shape[2], skip.shape[-1]), mode="nearest")
            x = torch.cat([x, skip], dim=1)
            return s.act(s.s(x))

    if sr == 48000:
        class GTCRN48(nn.Module):
            """GTCRN-tiny at native 48 kHz: n_fft 2048, 72 ERB bands."""
            def __init__(s, width=12, rnn_hidden=64, n_fft=2048, hop=512, n_erb=72):
                super().__init__()
                s.n_fft, s.hop = n_fft, hop
                s.register_buffer("window", torch.hann_window(n_fft), persistent=False)
                n_freq = n_fft // 2 + 1
                s.register_buffer("erb_mat", erb_groups(n_freq, n_erb), persistent=False)
                chs = [width, width * 2, width * 4, width * 8]
                s.inp = nn.Conv2d(2, chs[0], (1, 5), padding=(0, 2))
                s.enc = nn.ModuleList([ConvBlock(chs[i], chs[i]) for i in range(4)])
                s.down = nn.ModuleList([nn.Conv2d(chs[i], chs[i + 1], (1, 2), stride=(1, 2))
                                        for i in range(3)])
                s.norm = nn.GroupNorm(1, chs[3])
                s.rnn = nn.GRU(chs[3], rnn_hidden, batch_first=True)
                s.rnn_proj = nn.Linear(rnn_hidden, chs[3])
                s.dec = nn.ModuleList([UpBlock(chs[i], chs[i - 1], chs[i - 1])
                                       for i in range(3, 0, -1)])
                s.mask = nn.Conv2d(chs[0], 1, (1, 5), padding=(0, 2))
            def forward(s, x):
                spec = torch.stft(x, s.n_fft, s.hop, window=s.window.to(x.device),
                                  return_complex=True).transpose(1, 2)
                mag = spec.abs()
                erb = torch.einsum("btf,ef->bte", mag, s.erb_mat.to(x.dtype))
                feat = torch.stack([torch.log1p(mag),
                                    torch.einsum("bte,ef->btf", erb, s.erb_mat.to(x.dtype))], dim=1)
                h = s.inp(feat)
                skips = []
                for i in range(4):
                    h = s.enc[i](h); skips.append(h)
                    if i < 3: h = s.down[i](h)
                b, c, t, f = h.shape
                y = s.norm(h.mean(dim=-1)).permute(0, 2, 1)
                y, _ = s.rnn(y)
                y = s.rnn_proj(y).permute(0, 2, 1)
                h = h + y.unsqueeze(-1)
                for i, up in enumerate(s.dec):
                    h = up(h, skips[2 - i])
                mask = torch.sigmoid(s.mask(h)).squeeze(1)       # [B, T', F] full res
                enh = spec * mask                                 # spec [B, T', F]
                return torch.istft(enh.transpose(1, 2), n_fft=s.n_fft, hop_length=s.hop,
                                   window=s.window.to(x.device), length=x.shape[-1])

        class BWENet(nn.Module):
            """Bandwidth extension: predicts a gain mask on the noisy 48 kHz
            spectrogram, conditioned on the dtln_v1 lowband (0-8 kHz) — the
            lowband content is rebuilt from the mask, HF is synthesized."""
            def __init__(s, width=16, rnn_hidden=64, n_fft=2048, hop=512, n_erb=72):
                super().__init__()
                s.n_fft, s.hop = n_fft, hop
                s.register_buffer("window", torch.hann_window(n_fft), persistent=False)
                n_freq = n_fft // 2 + 1
                s.register_buffer("erb_mat", erb_groups(n_freq, n_erb), persistent=False)
                chs = [width, width * 2, width * 4]
                s.inp = nn.Conv2d(2, chs[0], (1, 5), padding=(0, 2))
                s.enc = nn.ModuleList([ConvBlock(chs[i], chs[i]) for i in range(3)])
                s.down = nn.ModuleList([nn.Conv2d(chs[i], chs[i + 1], (1, 2), stride=(1, 2))
                                        for i in range(2)])
                s.norm = nn.GroupNorm(1, chs[2])
                s.rnn = nn.GRU(chs[2], rnn_hidden, batch_first=True)
                s.rnn_proj = nn.Linear(rnn_hidden, chs[2])
                s.dec = nn.ModuleList([UpBlock(chs[i], chs[i - 1], chs[i - 1])
                                       for i in range(2, 0, -1)])
                s.mask = nn.Conv2d(chs[0], 1, (1, 5), padding=(0, 2))
            def forward(s, x, low):
                spec_n = torch.stft(x, s.n_fft, s.hop, window=s.window.to(x.device),
                                    return_complex=True).transpose(1, 2)
                spec_l = torch.stft(low, s.n_fft, s.hop, window=s.window.to(x.device),
                                    return_complex=True).transpose(1, 2)
                mag_n, mag_l = spec_n.abs(), spec_l.abs()
                erb_n = torch.einsum("btf,ef->bte", mag_n, s.erb_mat.to(x.dtype))
                erb_l = torch.einsum("btf,ef->bte", mag_l, s.erb_mat.to(x.dtype))
                feat = torch.stack([torch.log1p(erb_n), torch.log1p(erb_l)], dim=1)
                h = s.inp(feat)
                skips = []
                for i in range(3):
                    h = s.enc[i](h); skips.append(h)
                    if i < 2: h = s.down[i](h)
                b, c, t, f = h.shape
                y = s.norm(h.mean(dim=-1)).permute(0, 2, 1)
                y, _ = s.rnn(y)
                y = s.rnn_proj(y).permute(0, 2, 1)
                h = h + y.unsqueeze(-1)
                for i, up in enumerate(s.dec):
                    h = up(h, skips[1 - i])
                mask = torch.sigmoid(s.mask(h)).squeeze(1)              # [B, T', E] ERB-res
                mask_bins = torch.einsum("bte,ef->btf", mask, s.erb_mat.to(x.dtype))
                enh = spec_n * mask_bins                                # [B, T', F]
                return torch.istft(enh.transpose(1, 2), n_fft=s.n_fft, hop_length=s.hop,
                                   window=s.window.to(x.device), length=x.shape[-1])

        return {"gtcrn48": GTCRN48, "bwe": BWENet}

    class GTCRNTiny(nn.Module):
        def __init__(s, width=12, rnn_hidden=64, n_fft=512, hop=256, n_erb=56):
            super().__init__()
            s.n_fft, s.hop = n_fft, hop
            s.register_buffer("window", torch.hann_window(n_fft), persistent=False)
            n_freq = n_fft // 2 + 1
            s.register_buffer("erb_mat", erb_groups(n_freq, n_erb), persistent=False)
            chs = [width, width * 2, width * 4, width * 8]
            s.inp = nn.Conv2d(2, chs[0], (1, 5), padding=(0, 2))
            s.enc = nn.ModuleList([ConvBlock(chs[i], chs[i]) for i in range(4)])
            s.down = nn.ModuleList([nn.Conv2d(chs[i], chs[i + 1], (1, 2), stride=(1, 2))
                                    for i in range(3)])
            s.norm = nn.GroupNorm(1, chs[3])
            s.rnn = nn.GRU(chs[3], rnn_hidden, batch_first=True)
            s.rnn_proj = nn.Linear(rnn_hidden, chs[3])
            s.dec = nn.ModuleList([UpBlock(chs[i], chs[i - 1], chs[i - 1])
                                   for i in range(3, 0, -1)])
            s.mask = nn.Conv2d(chs[0], 1, (1, 5), padding=(0, 2))
        def forward(s, x):
            spec = torch.stft(x, s.n_fft, s.hop, window=s.window.to(x.device),
                              return_complex=True).transpose(1, 2)
            mag = spec.abs()
            log_mag = torch.log1p(mag)
            erb = torch.einsum("btf,ef->bte", mag, s.erb_mat.to(x.dtype))
            erb_bins = torch.einsum("bte,ef->btf", erb, s.erb_mat.to(x.dtype))
            feat = torch.stack([log_mag, erb_bins], dim=1)
            h = s.inp(feat)
            skips = []
            for i in range(4):
                h = s.enc[i](h); skips.append(h)
                if i < 3: h = s.down[i](h)
            b, c, t, f = h.shape
            y = s.norm(h.mean(dim=-1)).permute(0, 2, 1)
            y, _ = s.rnn(y)
            y = s.rnn_proj(y).permute(0, 2, 1)
            h = h + y.unsqueeze(-1)
            for i, up in enumerate(s.dec):
                h = up(h, skips[2 - i])
            mask = torch.sigmoid(s.mask(h)).squeeze(1)
            enh = spec * mask
            return torch.istft(enh.transpose(1, 2), n_fft=s.n_fft, hop_length=s.hop,
                               window=s.window.to(x.device), length=x.shape[-1])

    class DTLN(nn.Module):
        def __init__(s, n_fft=512, hop=128, hidden=196):
            super().__init__()
            s.n_fft, s.hop = n_fft, hop
            n_freq = n_fft // 2 + 1
            s.register_buffer("window", torch.hann_window(n_fft), persistent=False)
            s.rnn1 = nn.LSTM(n_freq, hidden, batch_first=True)
            s.mask1 = nn.Linear(hidden, n_freq)
            s.rnn2 = nn.LSTM(n_freq * 2, hidden, batch_first=True)
            s.mask2 = nn.Linear(hidden, n_freq)
        def forward(s, x):
            spec = torch.stft(x, s.n_fft, s.hop, window=s.window.to(x.device),
                              return_complex=True).transpose(1, 2)
            mag = spec.abs()
            m1 = torch.sigmoid(s.mask1(torch.relu(s.rnn1(mag)[0])))
            enh1 = spec * m1
            mag1 = enh1.abs()
            m2 = torch.sigmoid(s.mask2(torch.relu(s.rnn2(torch.cat([mag, mag1], -1))[0])))
            enh2 = enh1 * m2
            return torch.istft(enh2.transpose(1, 2), n_fft=s.n_fft, hop_length=s.hop,
                               window=s.window.to(x.device), length=x.shape[-1])

    return {"gtcrn": GTCRNTiny, "dtln": DTLN}

def _resample(x, sr_from, sr_to):
    from scipy.signal import resample_poly
    if sr_from == sr_to:
        return x.astype("float32")
    g = math.gcd(sr_to, sr_from)
    return resample_poly(x, sr_to // g, sr_from // g).astype("float32")

def _upsample48(x16):
    return _resample(x16.astype("float32"), STUDENT_SR, SR)

def _resample16(x48):
    return _resample(x48, SR, STUDENT_SR)

def enhance48(m, dfs, audio):
    """Device-correct mirror of df.enhance.enhance (verified bit-identical)."""
    import torch.nn.functional as F
    with torch.no_grad():
        from df.enhance import df_features
        from df.utils import as_complex
        mdev = next(m.parameters()).device
        m.eval()
        if hasattr(m, "reset_h0"):
            m.reset_h0(batch_size=audio.shape[0], device=mdev)
        orig = audio.shape[-1]
        n_fft, hop = dfs.fft_size(), dfs.hop_size()
        audio = F.pad(audio, (0, n_fft))
        nb_df = getattr(m, "nb_df", getattr(m, "df_bins", 96))
        spec, erb_f, spec_f = df_features(audio, dfs, nb_df, device=mdev)
        enh = m(spec.clone(), erb_f, spec_f)[0].cpu()
        wav = torch.as_tensor(dfs.synthesis(as_complex(enh.squeeze(1)).numpy()))
        d = n_fft - hop
        return wav[:, d : orig + d]

def si_sdr(ref, est):
    ref = ref - ref.mean(); est = est - est.mean()
    alpha = np.dot(ref, est) / (np.dot(ref, ref) + 1e-10)
    proj, noise = alpha * ref, est - alpha * ref
    return float(10 * np.log10((proj @ proj + 1e-10) / (noise @ noise + 1e-10)))

def phase_train(args):
    from df.enhance import init_df

    sr = args.sr
    if sr == 48000:
        data_dir = WORK / "data48"
        eval_dir = WORK / "eval48"
        seg = int(SEG_SEC * 48000)
    else:
        data_dir = WORK / ("data_distill" if args.targets == "teacher" else "data_scratch")
        eval_dir = WORK / "eval_pairs"
        seg = SEG
    run_name = args.run_name or f"{args.student}_{args.targets}_{args.loss}"
    run_dir = WORK / "models_out" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"

    models = _models(sr)
    assert args.student in models, \
        f"student '{args.student}' not available at sr={sr}: {sorted(models)}"
    if args.student in ("gtcrn", "gtcrn48"):
        student = models[args.student](width=args.width).to(DEV)
    elif args.student == "bwe":
        student = models[args.student]().to(DEV)
    else:
        student = models[args.student](hidden=args.hidden).to(DEV)
    n_params = sum(p.numel() for p in student.parameters())
    print(f"[train] {run_name}: params={n_params/1e3:.1f}K device={DEV}")
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-12)

    manifest = json.loads((data_dir / "manifest.json").read_text())
    n_segs = len(manifest)
    is_bwe = args.student == "bwe"

    def get_target(rec, i):
        if args.targets == "teacher" and "teacher" in rec:
            return np.load(data_dir / rec["teacher"]).astype("float32")
        return np.load(data_dir / f"clean_{i:05d}.npy").astype("float32")

    _pesq_fn = None

    def get_pesq():
        # PesqLoss holds internal filter tensors: must live on the target device
        nonlocal _pesq_fn
        if _pesq_fn is None:
            from torch_pesq import PesqLoss
            _pesq_fn = PesqLoss(factor=1.0, sample_rate=sr).to(DEV)
        return _pesq_fn

    def get_loss(est, tgt):
        if args.loss == "pesq":
            return get_pesq()(tgt, est).mean()
        if args.loss == "comb":
            mr = mrstft(est, tgt)
            pe = get_pesq()(tgt, est).mean()
            return si_sdr_loss(est, tgt) + 0.3 * mr + args.pesq_weight * pe
        # default: -SI-SDR + 0.3*mrstft
        return si_sdr_loss(est, tgt) + 0.3 * mrstft(est, tgt)

    def si_sdr_loss(est, tgt):
        ref = tgt - tgt.mean(dim=-1, keepdim=True)
        e = est - est.mean(dim=-1, keepdim=True)
        alpha = (ref * e).sum(-1, keepdim=True) / ((ref * ref).sum(-1, keepdim=True) + 1e-8)
        proj, noise = alpha * ref, e - alpha * ref
        return -(10 * torch.log10((proj * proj).sum(-1) + 1e-8)
                 - 10 * torch.log10((noise * noise).sum(-1) + 1e-8)).mean()

    def mrstft(est, tgt):
        sizes = (512, 1024, 2048) if sr == 48000 else (256, 512, 1024)
        out = est.new_tensor(0.0)
        for n_fft in sizes:
            w = torch.hann_window(n_fft, device=est.device)
            e_s = torch.stft(est, n_fft, n_fft // 4, window=w, return_complex=True).abs()
            t_s = torch.stft(tgt, n_fft, n_fft // 4, window=w, return_complex=True).abs()
            out = out + F.l1_loss(e_s, t_s) + F.l1_loss(torch.log1p(e_s), torch.log1p(t_s))
        return out / len(sizes)

    def eval_student():
        s_noisy, s_enh = [], []
        per = []
        for i in range(NUM_EVAL_PAIRS):
            noisy = np.load(eval_dir / f"noisy_{i:02d}.npy").astype("float32")
            clean = np.load(eval_dir / f"clean_{i:02d}.npy").astype("float32")
            with torch.no_grad():
                if is_bwe:
                    low = np.load(eval_dir / f"lowband_{i:02d}.npy").astype("float32")
                    est = student(torch.from_numpy(noisy)[None].to(DEV),
                                  torch.from_numpy(low)[None].to(DEV)).cpu().numpy()[0]
                else:
                    est = student(torch.from_numpy(noisy)[None].to(DEV)).cpu().numpy()[0]
            s_noisy.append(si_sdr(clean, noisy)); s_enh.append(si_sdr(clean, est))
            per.append({"i": i, "si_sdr_noisy": round(s_noisy[-1], 3),
                        "si_sdr_enh": round(s_enh[-1], 3)})
        return (float(np.mean(s_noisy)), float(np.mean(s_enh)), per)

    t_start = time.time()
    order_rng = np.random.default_rng(SEED)
    epoch = 0
    best = -1e9
    epochs_no_improve = 0
    steps_per_epoch = max(n_segs // args.batch, 1)
    while (epoch < args.epochs
           and (time.time() - t_start) < args.max_hours * 3600
           and epochs_no_improve < args.patience):
        order = list(range(n_segs))
        order_rng.shuffle(order)
        student.train()
        running = []
        t_ep = time.time()
        for it in range(0, n_segs - args.batch + 1, args.batch):
            idx = order[it : it + args.batch]
            batch_n = np.stack([np.load(data_dir / f"noisy_{i:05d}.npy").astype("float32")
                                for i in idx])
            batch_t = np.stack([get_target(manifest[i], i) for i in idx])
            x = torch.from_numpy(batch_n).to(DEV)
            t = torch.from_numpy(batch_t).to(DEV)
            opt.zero_grad()
            if is_bwe:
                batch_l = np.stack([np.load(data_dir / f"lowband_{i:05d}.npy").astype("float32")
                                    for i in idx])
                low = torch.from_numpy(batch_l).to(DEV)
                est = student(x, low)
            else:
                est = student(x)
            loss = get_loss(est, t)
            if not torch.isfinite(loss):
                opt.zero_grad()
                continue          # skip diverged batch (pesq term can spike)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            running.append(loss.item())
        noisy_s, enh_s, per = eval_student()
        rec = {"epoch": epoch, "train_loss": round(float(np.mean(running)), 4),
               "eval_si_sdr_noisy": round(noisy_s, 3), "eval_si_sdr_enh": round(enh_s, 3),
               "epoch_min": round((time.time() - t_ep) / 60, 2)}
        with open(metrics_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[train:{run_name}] epoch {epoch}: loss={rec['train_loss']} "
              f"eval {noisy_s:.2f} -> {enh_s:.2f} dB", flush=True)
        torch.save({k: v.detach().cpu() for k, v in student.state_dict().items()},
                   run_dir / f"model_{epoch}.ckpt")
        if enh_s > best:
            best = enh_s
            epochs_no_improve = 0
            torch.save({k: v.detach().cpu() for k, v in student.state_dict().items()},
                       run_dir / f"model_best.ckpt")
            (run_dir / "eval_per_file.json").write_text(json.dumps(per, indent=2))
        else:
            epochs_no_improve += 1
        epoch += 1
    (run_dir / "result.json").write_text(json.dumps(
        {"run": run_name, "student": args.student, "targets": args.targets, "loss": args.loss,
         "params_K": round(n_params / 1e3, 1), "epochs_done": epoch,
         "best_eval_si_sdr": round(best, 3),
         "hours_trained": round((time.time() - t_start) / 3600, 2)}, indent=2))
    print(f"[train:{run_name}] DONE: best eval si_sdr {best:.2f} dB over {epoch} epochs")

# ---------------------------------------------------------------- main
NB_DF_GLOBAL = None
as_complex = None
DEV = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True,
                    choices=["setup", "data", "gen", "gen48", "train", "all"])
    ap.add_argument("--sr", type=int, default=16000, choices=[16000, 48000],
                    help="train: sample rate of the dataset (16000 -> gen data, "
                         "48000 -> gen48 data + fullband models)")
    ap.add_argument("--distill", action="store_true", help="gen: also store DFN3 teacher labels")
    ap.add_argument("--seg-hours", type=float, default=6.0)
    ap.add_argument("--student", default="gtcrn",
                    help="gtcrn|dtln (16 kHz) or gtcrn48|bwe (48 kHz)")
    ap.add_argument("--targets", default="clean", choices=["clean", "teacher"])
    ap.add_argument("--loss", default="default", choices=["default", "pesq", "comb"])
    ap.add_argument("--pesq-weight", type=float, default=0.5)
    ap.add_argument("--width", type=int, default=12, help="gtcrn base width")
    ap.add_argument("--hidden", type=int, default=196, help="dtln hidden units")
    ap.add_argument("--patience", type=int, default=12,
                    help="early stop: epochs without eval SI-SDR improvement")
    ap.add_argument("--run-name", default="", help="override run dir name")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--max-hours", type=float, default=8.5)
    ap.add_argument("--dtln-weights", default="",
                    help="gen48: path to dtln_v1 weights.pt for the lowband precompute")
    args = ap.parse_args()

    phases = {"setup": phase_setup, "data": phase_data,
              "gen": lambda: phase_gen(args), "gen48": lambda: phase_gen48(args),
              "train": lambda: phase_train(args)}
    if args.phase == "all":
        for p in ("setup", "data", "gen", "train"):
            print(f"===== PHASE {p} =====", flush=True)
            phases[p]()
    else:
        phases[args.phase]()

if __name__ == "__main__":
    main()
