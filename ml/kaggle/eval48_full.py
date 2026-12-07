"""Full-metric evaluation on Kaggle: SI-SDR + STOI + PESQ (ITU P.862 wb).

Runs on the slot where eval48 pairs already exist. Evaluates DFN3 teacher +
all completed student runs from models_out/.

Usage: python eval48_full.py [--models-out /kaggle/working/overnight/models_out]
"""
import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import soundfile as sf
from scipy.signal import resample_poly

WORK = Path("/kaggle/working/overnight")
EVAL_DIR = WORK / "eval48"
MODELS_OUT = WORK / "models_out"
SR = 48000
DEV = "cuda" if torch.cuda.is_available() else "cpu"

def si_sdr(ref, est):
    ref = ref - ref.mean(); est = est - est.mean()
    alpha = np.dot(ref, est) / (np.dot(ref, ref) + 1e-10)
    proj, noise = alpha * ref, est - alpha * ref
    return float(10 * np.log10((proj @ proj + 1e-10) / (noise @ noise + 1e-10)))

def stoi_score(ref, est, fs):
    from pystoi import stoi
    if fs != 16000:
        g = math.gcd(16000, fs)
        ref = resample_poly(ref, 16000 // g, fs // g)
        est = resample_poly(est, 16000 // g, fs // g)
    return float(stoi(ref, est, 16000, extended=False))

def pesq_score(ref, est, fs):
    from pesq import pesq as pesq_fn
    if fs != 16000:
        g = math.gcd(16000, fs)
        ref16 = resample_poly(ref, 16000 // g, fs // g)
        est16 = resample_poly(est, 16000 // g, fs // g)
    else:
        ref16, est16 = ref, est
    try:
        return float(pesq_fn(16000, ref16, est16, mode="wb"))
    except Exception:
        return None

def resample(x, sr_from, sr_to):
    if sr_from == sr_to:
        return x.astype("float32")
    g = math.gcd(sr_to, sr_from)
    return resample_poly(x, sr_to // g, sr_from // g).astype("float32")

def main():
    import soundfile as sf
    from df.enhance import init_df, df_features, enhance
    from df.utils import as_complex

    # load eval pairs
    pairs = []
    for f in sorted(glob.glob(str(EVAL_DIR / "noisy_*.npy"))):
        i = int(Path(f).stem.split("_")[1])
        noisy = np.load(f).astype("float32")
        clean_f = EVAL_DIR / f"clean_{i:02d}.npy"
        low_f = EVAL_DIR / f"lowband_{i:02d}.npy"
        clean = np.load(clean_f).astype("float32") if clean_f.exists() else None
        low = np.load(low_f).astype("float32") if low_f.exists() else None
        pairs.append({"noisy": noisy, "clean": clean, "lowband": low, "i": i})
    print(f"eval pairs: {len(pairs)}")

    # DFN3 teacher
    teacher, df_state, _ = init_df(model_base_dir="DeepFilterNet3")
    teacher.eval()

    def enhance_df3(noisy48):
        import torch.nn.functional as FF
        from df.enhance import df_features
        from df.utils import as_complex
        with torch.no_grad():
            mdev = next(teacher.parameters()).device
            n_fft, hop = df_state.fft_size(), df_state.hop_size()
            audio = FF.pad(torch.from_numpy(noisy48)[None], (0, n_fft))
            nb_df = getattr(teacher, "nb_df", getattr(teacher, "df_bins", 96))
            spec, erb_f, spec_f = df_features(audio, df_state, nb_df, device=mdev)
            enh = teacher(spec.clone(), erb_f, spec_f)[0].cpu()
            wav = torch.as_tensor(df_state.synthesis(as_complex(enh.squeeze(1)).numpy()))
            d = n_fft - hop
            return wav[:, d : noisy48.shape[-1] + d].numpy()[0]

    # evaluate DFN3 teacher
    results = {"dfn3_teacher": []}
    for i, p in enumerate(pairs):
        clean48 = p["clean"]; noisy48 = p["noisy"]
        n = min(len(clean48), len(noisy48))
        est48 = enhance_df3(noisy48)
        n2 = min(len(est48), len(clean48))
        row = {"i": i, "si_sdr": round(si_sdr(clean48[:n], est48[:n2]), 3),
               "stoi": round(stoi_score(clean48[:n], est48[:n2], SR), 4)}
        ps = pesq_score(clean48[:n2], est48[:n2], SR)
        row["pesq"] = round(ps, 3) if ps is not None else None
        results["dfn3_teacher"].append(row)
        if i % 5 == 0:
            print(f"[dfn3] {i+1}/{len(pairs)} si_sdr={row['si_sdr']}", flush=True)

    t_agg = {m: round(float(np.mean([r[m] for r in results["dfn3_teacher"]])), 3)
             for m in ("si_sdr", "stoi", "pesq") if results["dfn3_teacher"][0].get(m) is not None}
    print(f"DFN3 teacher: {t_agg}")

    # student models (models_out)
    model_dirs = sorted(glob.glob(str(MODELS_OUT / "*")))
    for model_dir in model_dirs:
        name = Path(model_dir).name
        best = Path(model_dir) / "model_best.ckpt"
        if not best.exists():
            continue
        # registry build (single source of truth): training/archs_tiny matches the
        # runner for both 16 kHz and 48 kHz. arch.json is written by phase_train;
        # fall back to name-based mapping for older runs without it.
        sys.path.insert(0, str(WORK))   # training/ package sits next to models_out
        from training.archs import build
        arch_file = Path(model_dir) / "arch.json"
        if arch_file.exists():
            info = json.loads(arch_file.read_text())
        else:
            info = {"arch": "gtcrn_48" if "48" in name else
                           ("dtln" if "dtln" in name else "gtcrn_tiny"),
                    "native_sr": 48000 if "48" in name else 16000,
                    "config": {"width": 24} if "w24" in name else {}}
        net = build(info["arch"], **info.get("config", {})).to(DEV)
        native_sr = info["native_sr"]

        sd = torch.load(best, map_location="cpu", weights_only=True)
        missing, unexpected = net.load_state_dict(sd, strict=False)
        bad = [k for k in missing if ".h0" not in k and "erb_comp" not in k]
        if bad or unexpected:
            print(f"[{name}] SKIP: state_dict mismatch (missing={len(missing)} unexpected={len(unexpected)})")
            continue
        net.eval()
        print(f"[{name}] loaded ({sum(p.numel() for p in net.parameters())/1e3:.1f}K params)")

        s_rows = []
        for i, p in enumerate(pairs):
            clean48 = p["clean"]; noisy48 = p["noisy"]
            n = min(len(clean48), len(noisy48))
            with torch.no_grad():
                if native_sr == SR:
                    est48 = net(torch.from_numpy(noisy48)[None].to(DEV)).cpu().numpy()[0]
                else:
                    x16 = resample(noisy48, SR, native_sr)
                    est16 = net(torch.from_numpy(x16)[None].to(DEV)).cpu().numpy()[0]
                    est48 = resample(est16, native_sr, SR)
            n2 = min(len(clean48), len(est48))
            s_rows.append({"i": i, "si_sdr": round(si_sdr(clean48[:n], est48[:n2]), 3),
                           "stoi": round(stoi_score(clean48[:n], est48[:n2], SR), 4)})
            ps = pesq_score(clean48[:n2], est48[:n2], SR)
            s_rows[-1]["pesq"] = round(ps, 3) if ps is not None else None
        agg = {m: round(float(np.mean([r[m] for r in s_rows if r.get(m) is not None])), 3)
               for m in ("si_sdr", "stoi") if any(r.get(m) is not None for r in s_rows)}
        ps_agg = round(float(np.mean([r["pesq"] for r in s_rows if r.get("pesq") is not None])), 3) \
                 if any(r.get("pesq") is not None for r in s_rows) else None
        if ps_agg is not None:
            agg["pesq"] = ps_agg
        results[name] = {"per_pair": s_rows, "aggregate": agg}
        print(f"[{name}] aggregate: {agg}")

    # save
    out_file = WORK / "eval48_full_results.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nsaved -> {out_file}")

if __name__ == "__main__":
    main()
