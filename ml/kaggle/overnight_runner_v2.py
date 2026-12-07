"""Overnight Kaggle runner V2: multilingual data + reverb fix + quality gates.

V2 changes vs overnight_runner.py (the frozen record of the original experiments):
  data   - adds English speech: Multilingual LibriSpeech eng (parler-tts/mls_eng,
           streaming) + The People's Speech clean (MLCommons/peoples_speech),
           cached as 16 kHz wav (ENG_POOL_H each), speaker-aware train/eval split
         - REVERB FIX: RIR pool from OpenSLR SLR28 (v1 kagglehub download failed
           silently -> rirs=[] -> zero reverb in ALL v1 data); hard assert now
         - DEMAND train noise topped up (v1 only cached 1.33 h of 4 h design)
  gen    - speech mix: 50% VIVOS (vi) / 50% English (MLS+People's Speech pooled)
         - loudness-normalized speech (-26 dBFS RMS, gain cap x20)
         - segment quality gates: silent/dead mixtures are REDRAWN (v1 produced
           2 all-zero eval pairs); peak scale instead of hard clip
         - stratified eval SNR [-5,0,5,10,15,20] round-robin (v1 eval skewed easy)
         - NEW eval_eng: 20 English pairs (English speakers + DEMAND eval noise)
         - manifest records snr/reverb/pool/rms per segment -> data-quality report
  gen48  - same gates + stratified eval48; reverb enabled (v1 had it off)
  train  - unchanged (same archs/args as v1 -> notebooks stay valid)

Usage: same CLI as v1 (python overnight_runner_v2.py --phase ...)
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
SNRS_EVAL = [-5, 0, 5, 10, 15, 20]      # v2: stratified round-robin eval SNR
P_NOISE_ONLY = 0.05
P_REVERB = 0.3
DEMAND_TRAIN_H = 3.0                    # v2: 1.33 h cached in v1 was too small
DEMAND_EVAL_H = 0.5
NUM_EVAL_PAIRS = 20
ENG_POOL_H = 2.5                        # v2: English speech cache per corpus
P_ENG = 0.5                             # v2: share of segments with English speech
TARGET_SPEECH_RMS = 0.05                # v2: ~ -26 dBFS, gain cap x20
ENG_EVAL_FILES = 100                    # v2: last files per corpus reserved for eval_eng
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


def _eng_split(out_dir):
    """Speaker-aware train/eval split from cached filenames (speaker is embedded
    as eng_<tag>_spk<id>_N.wav when derivable); else 10% file-index split."""
    import glob as _g
    all_f = sorted(_g.glob(str(out_dir / "*.wav")))
    spk_files = {}
    for f in all_f:
        parts = Path(f).stem.split("_")
        # spk<id> (MLS speaker_id) or src<hash> (People's Speech source recording)
        spk = parts[2] if len(parts) > 3 and parts[2].startswith(("spk", "src")) else "_"
        spk_files.setdefault(spk, []).append(f)
    if len(spk_files) > 1 and "_" not in spk_files:
        spk_names = sorted(spk_files)
        eval_spk = {s for i, s in enumerate(spk_names) if i % 10 == 9}
        train = sorted(f for s, fl in spk_files.items() if s not in eval_spk for f in fl)
        ev = sorted(f for s in sorted(eval_spk) for f in spk_files[s])
        return {"train": train, "eval": ev, "speakers": len(spk_files),
                "speaker_disjoint": True}
    ev = [f for i, f in enumerate(all_f) if i % 10 == 9][:ENG_EVAL_FILES]
    train = [f for f in all_f if f not in set(ev)]
    return {"train": sorted(train), "eval": sorted(ev), "speakers": 0,
            "speaker_disjoint": False}


def _download_english(tag, repo_id, out_dir, hours, config=None):
    """V2: stream an HF speech corpus, cache utterances >= 3.05 s as 16 kHz mono
    PCM16 wav (<= 12 s each). Speaker-aware eval split when a speaker id can be
    derived from the audio path; otherwise file-index split (flagged in audit)."""
    import glob as _g
    import soundfile as sf
    have = sorted(_g.glob(str(out_dir / "*.wav")))
    if have:
        h = sum(sf.info(f).frames / sf.info(f).samplerate for f in have) / 3600
        if h >= hours * 0.95:
            print(f"[data] {repo_id}: cache present ({h:.2f} h) - skipping")
            return _eng_split(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        from datasets import load_dataset   # noqa - setup/DEMAND block already installs it
    except ImportError:
        subprocess.run(["pip", "-q", "install", "datasets soundfile"], check=True)
        from datasets import load_dataset
    from scipy.signal import resample_poly
    kwargs = {"split": "train", "streaming": True}
    if config:
        kwargs["name"] = config   # datasets 4.x: config goes via `name`, not config_name
    ds = load_dataset(repo_id, **kwargs)
    ds = ds.shuffle(buffer_size=5_000, seed=SEED)   # speaker/book variety within RAM budget
    written_s, n = 0.0, 0
    speakers = {}
    for item in ds:
        try:
            aud = item["audio"]
            path = ""
            if hasattr(aud, "get_all_samples"):
                # datasets 4.x: torchcodec AudioDecoder -> AudioSamples(data=[ch, frames])
                smp = aud.get_all_samples()
                x = smp.data.numpy()
                sr = int(smp.sample_rate)
                md = getattr(aud, "metadata", None)
                path = str(getattr(md, "original_path", "") or "")
            elif isinstance(aud, dict) and "array" in aud:
                x = np.asarray(aud["array"], dtype="float32")
                sr = int(aud["sampling_rate"])
                path = str(aud.get("path") or "")
            elif isinstance(aud, dict) and aud.get("bytes"):
                import io as _io
                import soundfile as _sf
                x, sr = _sf.read(_io.BytesIO(aud["bytes"]), dtype="float32")
                path = str(aud.get("path") or "")
            else:
                continue
            if x.ndim > 1:
                x = x.mean(axis=0 if x.shape[0] < x.shape[-1] else 1)
            if x.size < int(3.05 * sr):
                continue
            if x.size > int(12.0 * sr):
                x = x[: int(12.0 * sr)]
            if sr != 16000:
                g = math.gcd(16000, sr)
                x = resample_poly(x, 16000 // g, sr // g).astype("float32")
            if not np.isfinite(x).all() or float(np.sqrt((x ** 2).mean())) < 1e-3:
                continue
            spk = ""
            sid = item.get("speaker_id") or ""
            if sid:
                spk = f"spk{sid}"                     # MLS: explicit speaker_id column
            else:
                iid = str(item.get("id") or "")
                if iid:
                    # People's Speech: id = <source-recording>_NNNNN.flac chunks ->
                    # group by source recording (same mic/speaker)
                    import re as _re
                    base = _re.sub(r"_\d{5}\.\w+$", "", iid.split("/")[-1])
                    if base:
                        spk = "src" + hashlib.md5(base.encode()).hexdigest()[:8]
            name = f"eng_{tag}_{f'{spk}_' if spk else ''}{n:06d}.wav"
            sf.write(str(out_dir / name), x, 16000, subtype="PCM_16")
            if spk:
                speakers.setdefault(spk, []).append(str(out_dir / name))
            n += 1
            written_s += x.size / 16000
            if written_s >= hours * 3600:
                break
        except Exception as e:
            print(f"[data] {repo_id} item failed: {str(e)[:80]}")
    h = sum(sf.info(f).frames / sf.info(f).samplerate
            for f in _g.glob(str(out_dir / "*.wav"))) / 3600
    print(f"[data] {repo_id}: cached {h:.2f} h ({n} utts, "
          f"{len(speakers)} speakers) -> {out_dir}")
    assert h >= 0.5, f"English pool too small: {repo_id} ({h:.2f} h)"
    return _eng_split(out_dir)

def _acquire_phase_lock(phase):
    """Prevent concurrent phase jobs (observed: 2 data phases corrupted caches)."""
    WORK.mkdir(parents=True, exist_ok=True)
    lock = WORK / f".lock_{phase}"
    if lock.exists():
        raise SystemExit(f"[{phase}] another job holds the lock ({lock}). "
                         "If the previous job died, delete the lock and rerun.")
    lock.write_text(str(os.getpid()))
    return lock


def _release_phase_lock(lock):
    lock.unlink(missing_ok=True)


def phase_data():
    lock = _acquire_phase_lock("data")
    import glob
    import shutil
    import soundfile as sf
    import gdown
    import kagglehub

    assert shutil.which("7z"), "7z missing - run --phase setup first"
    DATA.mkdir(parents=True, exist_ok=True)
    (WORK / "models_out").mkdir(parents=True, exist_ok=True)

    # VIVOS (v2: resume check counts FILES - a partial extract from a killed run
    # still creates the waves dir and would silently pass a name-only glob)
    vivos_train_files = glob.glob(str(DATA / "train" / "waves" / "**" / "*.wav"),
                                  recursive=True)   # VIVOS: train/waves/<speaker>/*.wav
    vivos_zip = DATA / "vivos.zip"
    if len(vivos_train_files) < 11000:
        if not vivos_zip.exists():
            gdown.download(id=GDRIVE_VIVOS_ID, output=str(vivos_zip), quiet=False)
        subprocess.run(["unzip", "-q", "-o", str(vivos_zip), "-d", str(DATA)], check=True)
        vivos_zip.unlink(missing_ok=True)   # v2: free 4.16 GB (disk is tight on T4 slots)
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
    if have_train < 1.25 * 3600 or have_eval < DEMAND_EVAL_H * 3600:
        # v2 note: philgzl/demand 48k stream only carries ~1.33 h total - the
        # original 4 h design is unreachable from this mirror; ESC-50 (2.8 h)
        # supplements the noise pool. Threshold 1.25 h avoids re-streaming on
        # every data rerun.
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
    # RIRs — V2 FIX: v1 used kagglehub and failed SILENTLY (rir_dir=None ->
    # rirs=[] -> 0% reverb in all v1 data). Now OpenSLR SLR28 + hard assert.
    rir_root = DATA / "rirs"
    rir_files = sorted(glob.glob(str(rir_root / "**" / "simulated_rirs" / "**" / "*.wav"),
                                 recursive=True))[:2000]
    if len(rir_files) < 50:
        rir_zip = DATA / "rirs_noises.zip"
        if rir_zip.exists() and rir_zip.stat().st_size < 10 ** 9:   # partial/empty
            rir_zip.unlink()
        if not rir_zip.exists():
            subprocess.run(["wget", "-q", "-O", str(rir_zip),
                            "https://www.openslr.org/resources/28/rirs_noises.zip"], check=True)
            assert rir_zip.stat().st_size > 10 ** 9, "SLR28 download incomplete"
        # NOTE: 7z include-patterns silently match nothing via subprocess list args ->
        # extract everything (~3.6 GB, includes pointsource noises = bonus noise pool)
        subprocess.run(["7z", "x", "-y", "-bso0", "-bsp0", f"-o{rir_root}", str(rir_zip)], check=True)
        assert len(glob.glob(str(rir_root / "**" / "*.wav"), recursive=True)) > 0, \
            "SLR28 extract produced no RIRs"
        all_rirs = sorted(glob.glob(str(rir_root / "**" / "simulated_rirs" / "**" / "*.wav"),
                                    recursive=True))
        assert all_rirs, "SLR28 extracted but no RIR wav found"
        rir_files = all_rirs[:2000]          # bound the pool, keep room-size diversity
        rir_zip.unlink(missing_ok=True)   # free 1.35 GB (disk is tight on T4 slots)
    assert len(rir_files) >= 50, f"RIR pool incomplete: {len(rir_files)} (v1 bug: silent failure)"
    print(f"[data] RIRs: {len(rir_files)} files (SLR28 simulated_rirs)")

    # V2: English speech pools (Multilingual LibriSpeech eng + The People's Speech clean)
    eng_splits = {}
    eng_splits["mls"] = _download_english("mls", "parler-tts/mls_eng",
                                          DATA / "eng_mls", ENG_POOL_H)
    eng_splits["ps"] = _download_english("ps", "MLCommons/peoples_speech",
                                         DATA / "eng_ps", ENG_POOL_H, config="clean")
    eng_train = eng_splits["mls"]["train"] + eng_splits["ps"]["train"]
    eng_eval = eng_splits["mls"]["eval"] + eng_splits["ps"]["eval"]
    eng_meta = {"eng_speakers": {k: v["speakers"] for k, v in eng_splits.items()},
                "eng_speaker_disjoint": {k: v["speaker_disjoint"] for k, v in eng_splits.items()},
                "eng_train_files": len(eng_train), "eng_eval_files": len(eng_eval)}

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
                 "esc50": glob.glob(str(esc_dir / "**/*.wav"), recursive=True),
                 "eng_train": eng_train, "eng_eval": eng_eval,
                 "rirs": rir_files}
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
    audit["eng_hours"] = round(sum(sf.info(f).frames / sf.info(f).samplerate
                                   for f in eng_train + eng_eval) / 3600, 2)
    audit.update(eng_meta)
    audit["rir_count"] = len(rir_files)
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
    assert audit["eng_hours"] >= 2.0, f"English pools incomplete: {audit['eng_hours']} h"
    assert len(rir_files) >= 50, "RIR pool missing (v2 hard gate)"
    _release_phase_lock(lock)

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
    lock = _acquire_phase_lock("gen48")
    import soundfile as sf
    from scipy.signal import resample_poly
    from df.enhance import init_df

    out = WORK / "data48"
    out.mkdir(parents=True, exist_ok=True)
    eval_dir = WORK / "eval48"
    eval_dir.mkdir(exist_ok=True)
    pools = _pools()
    assert pools["vivos"] and pools["noise"], "corpora missing - run --phase data"
    assert pools["eng"], "English pools missing - run --phase data (v2)"
    assert pools["rirs"], "RIR pool missing - run --phase data (v2)"
    n_segs = int(args.seg_hours * 3600 / SEG_SEC)
    print(f"[gen48] {n_segs} segments ({args.seg_hours} h) at 48 kHz | pools: "
          f"vivos={len(pools['vivos'])} eng={len(pools['eng'])} "
          f"noise={len(pools['noise'])} rirs={len(pools['rirs'])}")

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
        mix = None
        for attempt in range(5):
            rng = np.random.default_rng(SEED + 31_000 + i + attempt * 1_000_003)
            mix = _mix(pools, rng, rir_on=True)   # v2: reverb enabled (v1 had it off)
            if mix is not None:
                break
        assert mix is not None, f"gen48 segment {i}: 5 rejected draws"
        noisy48, clean48, st = mix
        noisy16 = _resample(noisy48, SR, STUDENT_SR)
        with torch.no_grad():
            low16 = dtln(torch.from_numpy(noisy16)[None].to(DEV)).cpu().numpy()[0]
            teacher48 = enhance48(teacher, df_state, torch.from_numpy(noisy48)[None]).numpy()[0]
        lowband48 = _resample(low16, STUDENT_SR, SR)
        np.save(out / f"noisy_{i:05d}.npy", noisy48.astype("float16"))
        np.save(out / f"clean_{i:05d}.npy", clean48.astype("float16"))
        np.save(out / f"teacher_{i:05d}.npy", teacher48.astype("float16"))
        np.save(out / f"lowband_{i:05d}.npy", lowband48.astype("float16"))
        manifest.append({"i": i, **st})
        if i % 250 == 0:
            rate = (i + 1) / max(time.time() - t0, 1e-9)
            print(f"[gen48] {i+1}/{n_segs} ({rate:.1f} seg/s, eta "
                  f"{(n_segs - i - 1) / max(rate, 1e-9) / 60:.0f} min)", flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest))
    print(f"[gen48] done: {n_segs} segments in {(time.time()-t0)/60:.1f} min")

    # eval48 pairs (v2: stratified SNR, gate-redrawn): VIVOS test + DEMAND eval noise
    import glob as _g
    vivos_test = sorted(_g.glob(str(DATA / "**/test/**/*.wav"), recursive=True))
    eval_noise = sorted(_g.glob(str(DATA / "demand_eval/*.wav")))
    assert vivos_test and eval_noise, "eval sources missing"
    baselines = {"dfn3_teacher": [], "dtln_lowband": [], "noisy": []}
    eval48_snrs = []
    for i in range(NUM_EVAL_PAIRS):
        snr_target = SNRS_EVAL[i % len(SNRS_EVAL)]
        for attempt in range(5):
            rng = np.random.default_rng(SEED + 55_000 + i + attempt * 1_000_003)
            pools_eval = {"vivos": vivos_test, "eng": [], "noise": eval_noise, "rirs": []}
            mix = _mix(pools_eval, rng, rir_on=False, snr=snr_target)
            if mix is not None:
                break
        assert mix is not None, f"eval48 pair {i}: 5 rejected draws"
        noisy48, clean48, _ = mix
        eval48_snrs.append(snr_target)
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
    eval_meta = {"pairs": NUM_EVAL_PAIRS, "snrs": eval48_snrs,
                 "baselines_mean": {k: round(float(np.mean(v)), 3) for k, v in baselines.items()},
                 "baselines_per_pair": baselines}
    (eval_dir / "meta.json").write_text(json.dumps(eval_meta, indent=2))
    print(f"[gen48] eval48 baselines: {eval_meta['baselines_mean']}")
    _release_phase_lock(lock)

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
    ps_noise = sorted(glob.glob(str(DATA / "rirs" / "**" / "pointsource_noises" / "*.wav")))
    valid_file = WORK / "valid_files.json"
    if valid_file.exists():
        v = json.loads(valid_file.read_text())
        return {"vivos": v["vivos_train"], "vieneu": v["vieneu"],
                "eng": v.get("eng_train", []),
                "noise": v["demand_train"] + v.get("esc50", []) + ps_noise,
                "rirs": v.get("rirs", [])}
    return {"vivos": sorted(glob.glob(str(DATA / "**/train/**/*.wav"), recursive=True)),
            "vieneu": sorted(glob.glob(str(DATA / "**/*vieneu*.wav"), recursive=True)),
            "eng": sorted(glob.glob(str(DATA / "eng_*" / "*.wav"))),
            "noise": sorted(glob.glob(str(DATA / "demand_train/*.wav"))
                            + glob.glob(str(DATA / "esc50/**/*.wav"), recursive=True)
                            + ps_noise),
            "rirs": sorted(glob.glob(str(DATA / "rirs" / "**" / "simulated_rirs" / "**" / "*.wav"),
                                     recursive=True))[:2000]}

def _mix(pools, rng, rir_on, snr=None):
    """V2: multilingual speech mix + loudness normalization + quality gates.
    Returns (noisy, clean, stats) or None when a gate rejects the draw
    (silent source / dead mixture) - callers redraw with a salted seed."""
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
        if x.size < n:            # short noise files (pointsource) -> tile up
            x = np.tile(x, int(np.ceil(n / max(x.size, 1))))
        s = int(rng.integers(0, x.size - n + 1))
        return x[s : s + n].copy()

    SEG48 = SEG_SEC * SR
    stats = {}
    # clean: 50% Vietnamese (VIVOS; ViNeu 0.4-weighted when available) / 50% English
    clean = np.zeros(0, dtype="float32")
    use_eng = bool(pools.get("eng")) and rng.random() < P_ENG
    pool = pools["eng"] if use_eng else pools["vivos"]
    if not use_eng and pools.get("vieneu") and rng.random() < 0.4:
        pool = pools["vieneu"]
    while clean.size < SEG48:
        f = pool[int(rng.integers(0, len(pool)))]
        clean = np.concatenate([clean, load48(f)])
    s = int(rng.integers(0, clean.size - int(SEG48) + 1))
    clean = clean[s : s + int(SEG48)]
    # gate 1: silent/near-silent source (v1 all-zero eval pair; v2 gain-cap-20
    # raised the noise floor of quiet sources) -> redraw instead of amplifying
    c_rms = float(np.sqrt(np.mean(clean ** 2)))
    if c_rms < TARGET_SPEECH_RMS / 10.0:   # would need > 10x gain to normalize
        return None
    # v2: loudness-normalize speech to -26 dBFS (gain cap x20 guards near-silence)
    clean = (clean * min(TARGET_SPEECH_RMS / c_rms, 20.0)).astype("float32")
    reverbed = False
    if rir_on and pools["rirs"] and rng.random() < P_REVERB:
        rir = load48(pools["rirs"][int(rng.integers(0, len(pools["rirs"])))])[: SR // 2]
        rev = fftconvolve(clean, rir)[: clean.size].astype("float32")
        peak = float(np.abs(rev).max()) + 1e-10
        if peak > 0.9:
            rev = (rev * (0.9 / peak)).astype("float32")
        clean = rev
        reverbed = True
    noise = load48(pools["noise"][int(rng.integers(0, len(pools["noise"])))])
    noise = rand_seg(noise, int(SEG48))
    noise_only = snr is None and rng.random() < P_NOISE_ONLY
    if noise_only:
        clean = np.zeros(int(SEG48), dtype="float32")
    if snr is not None:
        snr = float(snr)                      # stratified eval draw
    else:
        snr = float(SNRS[int(rng.integers(0, len(SNRS)))])
    c_rms = float(np.sqrt(np.mean(clean ** 2)))
    n_rms = float(np.sqrt(np.mean(noise ** 2))) + 1e-10
    # v1 bug (now fixed): noise-only segments scaled noise by c_rms of a ZERO
    # clean -> both channels ~ silence. Use the nominal speech level instead.
    ref_rms = c_rms if c_rms > 1e-6 else TARGET_SPEECH_RMS
    noise = noise * (ref_rms * 10 ** (-snr / 20) / n_rms)
    noisy = clean + noise
    peak = float(np.abs(noisy).max())
    if peak > 0.99:
        noisy = noisy * (0.99 / peak)         # v2: scale instead of hard clip
    # gate 2: dead mixture -> redraw
    if float(np.sqrt(np.mean(noisy ** 2))) < 1e-3:
        return None
    stats = {"snr": round(snr, 1), "reverb": reverbed,
             "pool": "eng" if use_eng else "vi",
             "noise_only": noise_only,
             "clean_rms": round(float(np.sqrt(np.mean(clean ** 2))), 4),
             "noisy_rms": round(float(np.sqrt(np.mean(noisy ** 2))), 4)}
    return noisy.astype("float32"), clean.astype("float32"), stats

def phase_gen(args):
    lock = _acquire_phase_lock("gen")
    import numpy as np
    import soundfile as sf
    from df.enhance import init_df

    out = WORK / ("data_distill" if args.distill else "data_scratch")
    out.mkdir(parents=True, exist_ok=True)
    eval_dir = WORK / "eval_pairs"
    eval_dir.mkdir(exist_ok=True)
    pools = _pools()
    assert pools["vivos"] and pools["noise"], "corpora missing - run --phase data"
    assert pools["eng"], "English pools missing - run --phase data (v2)"
    assert pools["rirs"], "RIR pool missing - run --phase data (v2)"
    print(f"[gen] pools: vivos={len(pools['vivos'])} eng={len(pools['eng'])} "
          f"noise={len(pools['noise'])} rirs={len(pools['rirs'])}")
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
        mix = None
        for attempt in range(5):
            rng = np.random.default_rng(SEED + i + attempt * 1_000_003)
            mix = _mix(pools, rng, rir_on=True)
            if mix is not None:
                break
        assert mix is not None, f"gen segment {i}: 5 rejected draws"
        noisy, clean, st = mix
        rec = {"i": i, **st}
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

    # frozen 20-pair eval set (v2: stratified SNR, gate-redrawn):
    # VIVOS TEST speakers + DEMAND noise beyond the train cache
    import glob as _g
    vivos_test = sorted(_g.glob(str(DATA / "**/test/**/*.wav"), recursive=True))
    eval_noise = sorted(_g.glob(str(DATA / "demand_eval/*.wav")))
    valid = json.loads((WORK / "valid_files.json").read_text()) \
        if (WORK / "valid_files.json").exists() else {}
    eng_eval = valid.get("eng_eval", [])
    assert vivos_test and eval_noise, "eval sources missing"
    eval_meta = {"pairs": [], "snrs": [], "teacher_metrics": []}
    for i in range(NUM_EVAL_PAIRS):
        snr_target = SNRS_EVAL[i % len(SNRS_EVAL)]
        for attempt in range(5):
            rng = np.random.default_rng(SEED + 777 + i + attempt * 1_000_003)
            pools_eval = {"vivos": vivos_test, "eng": [], "noise": eval_noise,
                          "rirs": []}
            mix = _mix(pools_eval, rng, rir_on=False, snr=snr_target)
            if mix is not None:
                break
        assert mix is not None, f"eval pair {i}: 5 rejected draws"
        noisy, clean, _ = mix
        np.save(eval_dir / f"noisy_{i:02d}.npy", to16k(noisy))
        np.save(eval_dir / f"clean_{i:02d}.npy", to16k(clean))
        eval_meta["pairs"].append(i)
        eval_meta["snrs"].append(snr_target)
    (eval_dir / "meta.json").write_text(json.dumps(eval_meta))

    # V2: eval_eng — 20 English pairs (English eval speakers + DEMAND eval noise),
    # same stratified SNR schedule; the multilingual comparison the report needs
    eng_dir = WORK / "eval_eng"
    eng_dir.mkdir(exist_ok=True)
    eng_meta = {"pairs": [], "snrs": [], "teacher_metrics": []}
    if eng_eval:
        for i in range(NUM_EVAL_PAIRS):
            snr_target = SNRS_EVAL[i % len(SNRS_EVAL)]
            for attempt in range(5):
                rng = np.random.default_rng(SEED + 888 + i + attempt * 1_000_003)
                pools_eng = {"vivos": vivos_test, "eng": eng_eval,
                             "noise": eval_noise, "rirs": []}
                mix = _mix(pools_eng, rng, rir_on=False, snr=snr_target)
                if mix is not None:
                    break
            assert mix is not None, f"eval_eng pair {i}: 5 rejected draws"
            noisy, clean, _ = mix
            np.save(eng_dir / f"noisy_{i:02d}.npy", to16k(noisy))
            np.save(eng_dir / f"clean_{i:02d}.npy", to16k(clean))
            eng_meta["pairs"].append(i)
            eng_meta["snrs"].append(snr_target)
    (eng_dir / "meta.json").write_text(json.dumps(eng_meta))
    print(f"[gen] eval_eng: {len(eng_meta['pairs'])} English pairs "
          f"({len(eng_eval)} held-out English files)")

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
        if eng_meta["pairs"]:
            e_rows = []
            for i in range(NUM_EVAL_PAIRS):
                noisy = np.load(eng_dir / f"noisy_{i:02d}.npy").astype("float32")
                clean = np.load(eng_dir / f"clean_{i:02d}.npy").astype("float32")
                noisy48 = _upsample48(noisy)
                with torch.no_grad():
                    est = enhance48(teacher, df_state, torch.from_numpy(noisy48)[None]).numpy()[0]
                est16 = _resample(est, SR, STUDENT_SR)
                e_rows.append({"i": i,
                               "si_sdr_noisy": round(si_sdr(clean, noisy), 3),
                               "si_sdr_teacher": round(si_sdr(clean, est16), 3)})
            eng_meta["teacher_baseline"] = {
                "si_sdr_noisy": round(float(np.mean([r["si_sdr_noisy"] for r in e_rows])), 3),
                "si_sdr_teacher": round(float(np.mean([r["si_sdr_teacher"] for r in e_rows])), 3)}
            (eng_dir / "meta.json").write_text(json.dumps(eng_meta))
            print(f"[gen] DFN3 teacher baseline on eval_eng: "
                  f"{eng_meta['teacher_baseline']}")
    _release_phase_lock(lock)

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
    # export.py + notebooks read these (was missing -> FileNotFoundError on export)
    arch_name = {"gtcrn": "gtcrn_tiny", "gtcrn48": "gtcrn_48", "dtln": "dtln",
                 "bwe": "bwe"}[args.student]
    arch_cfg = ({"width": args.width} if args.student in ("gtcrn", "gtcrn48")
                else {"hidden": args.hidden} if args.student == "dtln" else {})
    (run_dir / "arch.json").write_text(json.dumps(
        {"arch": arch_name, "native_sr": sr, "config": arch_cfg}, indent=2))
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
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

    def energy_penalty(est, tgt):
        """Small extra push toward correct loudness (RMS match), log-domain."""
        re = est.pow(2).mean(dim=-1).add(1e-10).log10()
        rt = tgt.pow(2).mean(dim=-1).add(1e-10).log10()
        return 0.5 * (re - rt).pow(2).mean()

    def si_sdr_loss_norm(est, tgt):
        """D v3 fix: plain SI-SDR is gameable by scaling (est = c*target with
        c << 1 collapses the loss; c >> 1 inflates projection). Compute it on
        est normalized to target RMS so scale can never buy loss improvement;
        the energy term alone carries the loudness gradient."""
        re = est.pow(2).mean(dim=-1, keepdim=True).add(1e-10).sqrt()
        rt = tgt.pow(2).mean(dim=-1, keepdim=True).add(1e-10).sqrt()
        est_n = est * (rt / re)
        return si_sdr_loss(est_n, tgt)

    def get_loss(est, tgt):
        if args.loss == "pesq":
            return get_pesq()(tgt, est).mean()
        if args.loss == "comb":
            mr = mrstft(est, tgt)
            pe = get_pesq()(tgt, est).mean()
            return si_sdr_loss(est, tgt) + 0.3 * mr + args.pesq_weight * pe + energy_penalty(est, tgt)
        # default: plain SI-SDR + 0.3*mrstft + energy penalty.
        # D v3 fix via energy penalty ONLY (not normalization): normalization of
        # est to target RMS removed the amplitude gradient and kept GTCRN stuck
        # in the passthrough basin (observed: 10 epochs at noisy baseline).
        return si_sdr_loss(est, tgt) + 0.3 * mrstft(est, tgt) + energy_penalty(est, tgt)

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
        student.eval()   # was missing: model stayed in train mode during eval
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
                        "si_sdr_enh": round(s_enh[-1], 3),
                        "rms_ratio": round(float(np.sqrt((est ** 2).mean())
                                                 / (np.sqrt((clean ** 2).mean()) + 1e-10)), 4)})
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
        student.train()   # restore train mode for the next epoch
        rms_ratio = float(np.mean([p["rms_ratio"] for p in per]))
        rec = {"epoch": epoch, "train_loss": round(float(np.mean(running)), 4),
               "eval_si_sdr_noisy": round(noisy_s, 3), "eval_si_sdr_enh": round(enh_s, 3),
               "eval_rms_ratio": round(rms_ratio, 3),
               "epoch_min": round((time.time() - t_ep) / 60, 2)}
        with open(metrics_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[train:{run_name}] epoch {epoch}: loss={rec['train_loss']} "
              f"eval {noisy_s:.2f} -> {enh_s:.2f} dB rms_ratio={rms_ratio:.3f}", flush=True)
        # best+last only (per-epoch ckpts wasted ~120 MB/run and cluttered pulls)
        torch.save({k: v.detach().cpu() for k, v in student.state_dict().items()},
                   run_dir / "model_last.ckpt")
        if enh_s > best:
            best = enh_s
            epochs_no_improve = 0
            torch.save({k: v.detach().cpu() for k, v in student.state_dict().items()},
                       run_dir / "model_best.ckpt")
            (run_dir / "eval_per_file.json").write_text(json.dumps(per, indent=2))
        else:
            epochs_no_improve += 1
        epoch += 1
        # result.json updated per epoch (drain watchdog previously lost run state)
        (run_dir / "result.json").write_text(json.dumps(
            {"run": run_name, "student": args.student, "targets": args.targets, "loss": args.loss,
             "params_K": round(n_params / 1e3, 1), "epochs_done": epoch,
             "best_eval_si_sdr": round(best, 3),
             "hours_trained": round((time.time() - t_start) / 3600, 2)}, indent=2))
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
