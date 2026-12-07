"""Full-metric eval on Kaggle: SI-SDR + STOI + PESQ-wb for noisy/DFN3/5 students.

Run from /kaggle/working/overnight after eval48 pairs exist (gen48 --seg-hours 0).
Outputs eval48_all_results.json with per-pair rows + summary table.
"""
import collections
import glob
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, "/kaggle/working/overnight")  # for training/ package

import numpy as np
import torch
from scipy.signal import resample_poly

WORK = Path("/kaggle/working/overnight")
EVAL_DIR = WORK / "eval48"
MODELS_DIR = WORK / "eval_models"
SR = 48000
DEV = "cuda" if torch.cuda.is_available() else "cpu"

from training.archs import build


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
        return None  # segment too short/odd for PESQ


def resample(x, sr_from, sr_to):
    if sr_from == sr_to:
        return x.astype("float32")
    g = math.gcd(sr_to, sr_from)
    return resample_poly(x, sr_to // g, sr_from // g).astype("float32")


def main():
    # eval pairs
    pairs = []
    for f in sorted(glob.glob(str(EVAL_DIR / "noisy_*.npy"))):
        i = int(Path(f).stem.split("_")[1])
        clean_f = EVAL_DIR / f"clean_{i:02d}.npy"
        if clean_f.exists():
            pairs.append({"noisy": np.load(f).astype("float32"),
                          "clean": np.load(clean_f).astype("float32"), "i": i})
    print(f"eval pairs: {len(pairs)}", flush=True)

    rows = []  # {model, i, si_sdr, stoi, pesq}

    # ---- noisy baseline
    for p in pairs:
        clean, noisy = p["clean"], p["noisy"]
        n = min(len(clean), len(noisy))
        rows.append({"model": "noisy", "i": p["i"],
                     "si_sdr": round(si_sdr(clean[:n], noisy[:n]), 3),
                     "stoi": round(stoi_score(clean[:n], noisy[:n], SR), 4),
                     "pesq": pesq_score(clean[:n], noisy[:n], SR)})
    print("[noisy] done", flush=True)

    # ---- DFN3 teacher
    from df.enhance import init_df, df_features
    from df.utils import as_complex
    import torch.nn.functional as FF
    teacher, df_state, _ = init_df(model_base_dir="DeepFilterNet3")
    teacher.eval()

    def enhance_df3(noisy48):
        with torch.no_grad():
            mdev = next(teacher.parameters()).device
            n_fft, hop = df_state.fft_size(), df_state.hop_size()
            audio = FF.pad(torch.from_numpy(noisy48)[None], (0, n_fft))
            nb_df = getattr(teacher, "nb_df", getattr(teacher, "df_bins", 96))
            spec, erb_f, spec_f = df_features(audio, df_state, nb_df, device=mdev)
            enh = teacher(spec.clone(), erb_f, spec_f)[0].cpu()
            wav = torch.as_tensor(df_state.synthesis(as_complex(enh.squeeze(1)).numpy()))
            d = n_fft - hop
            return wav[:, d: noisy48.shape[-1] + d].numpy()[0]

    for p in pairs:
        clean, noisy = p["clean"], p["noisy"]
        n = min(len(clean), len(noisy))
        est = enhance_df3(noisy)
        n2 = min(len(clean), len(est))
        rows.append({"model": "dfn3_teacher", "i": p["i"],
                     "si_sdr": round(si_sdr(clean[:n], est[:n2]), 3),
                     "stoi": round(stoi_score(clean[:n], est[:n2], SR), 4),
                     "pesq": pesq_score(clean[:n], est[:n2], SR)})
    print("[dfn3_teacher] done", flush=True)

    # ---- students (app-registry archs, exact same code path as local eval)
    MODELS = [
        ("dtln_v1", "dtln", {}),
        ("dtln_distilled_v1", "dtln", {}),
        ("gtcrn48_distilled_v1", "gtcrn_48", {}),
        ("gtcrn_distilled_v1", "gtcrn_tiny", {}),
        ("gtcrn_distilled_w24_v1", "gtcrn_tiny", {"width": 24}),
    ]
    for name, arch, cfg in MODELS:
        w = MODELS_DIR / name / "weights.pt"
        if not w.exists():
            print(f"[{name}] SKIP: no weights", flush=True)
            continue
        net = build(arch, **cfg).to(DEV)
        sd = torch.load(w, map_location="cpu", weights_only=True)
        missing, unexpected = net.load_state_dict(sd, strict=False)
        bad = [k for k in missing if ".h0" not in k and "erb_comp" not in k]
        if bad or unexpected:
            print(f"[{name}] SKIP: state_dict mismatch missing={missing[:2]} unexpected={unexpected[:2]}", flush=True)
            continue
        net.eval()
        n_params = sum(q.numel() for q in net.parameters()) / 1e3
        print(f"[{name}] loaded ({n_params:.1f}K params, arch={arch})", flush=True)
        native_sr = 16000 if arch != "gtcrn_48" else 48000
        for p in pairs:
            clean, noisy = p["clean"], p["noisy"]
            n = min(len(clean), len(noisy))
            with torch.no_grad():
                if native_sr != SR:
                    x = resample(noisy, SR, native_sr)
                    est = net(torch.from_numpy(x)[None].to(DEV)).cpu().numpy()[0]
                    est = resample(est, native_sr, SR)
                else:
                    est = net(torch.from_numpy(noisy)[None].to(DEV)).cpu().numpy()[0]
            n2 = min(len(clean), len(est))
            rows.append({"model": name, "i": p["i"],
                         "si_sdr": round(si_sdr(clean[:n], est[:n2]), 3),
                         "stoi": round(stoi_score(clean[:n], est[:n2], SR), 4),
                         "pesq": pesq_score(clean[:n], est[:n2], SR)})
        print(f"[{name}] done ({len(pairs)} pairs)", flush=True)

    # ---- aggregate
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        for m in ("si_sdr", "stoi", "pesq"):
            if r.get(m) is not None:
                agg[r["model"]][m].append(r[m])

    print("\n=== FULL METRICS (eval48, 48 kHz, VIVOS test + DEMAND) ===")
    print(f"{'model':<26s} {'SI-SDR':>8s} {'STOI':>8s} {'PESQ':>8s}")
    print("-" * 54)
    summary = {}
    for name in ("noisy", "dfn3_teacher", "dtln_v1", "dtln_distilled_v1",
                 "gtcrn48_distilled_v1", "gtcrn_distilled_v1", "gtcrn_distilled_w24_v1"):
        if name not in agg:
            continue
        a = agg[name]
        s = {
            "si_sdr": round(float(np.mean(a["si_sdr"])), 2),
            "stoi": round(float(np.mean(a["stoi"])), 4) if a["stoi"] else None,
            "pesq": round(float(np.mean(a["pesq"])), 3) if a["pesq"] else None,
        }
        summary[name] = s
        fmt = lambda v, p: f"{v:>{8}.{p}f}" if v is not None else "     ---"
        print(f"{name:<26s} {fmt(s['si_sdr'],2)} {fmt(s['stoi'],4)} {fmt(s['pesq'],3)}")

    out = WORK / "eval48_all_results.json"
    out.write_text(json.dumps({"protocol": "eval48 (VIVOS test + DEMAND, 20 pairs, 48 kHz)",
                               "summary": summary, "per_pair": rows}, indent=2), encoding="utf-8")
    print(f"\nsaved -> {out}", flush=True)


if __name__ == "__main__":
    main()
