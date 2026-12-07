"""Full evaluation: SI-SDR + STOI + PESQ (ITU P.862 wideband) for all models.

Usage:
  python -m eval.eval_full --eval-dir runs/overnight/eval48 --models-dir models --out runs/overnight/report

Reads eval pairs (noisy_XX.npy + clean_XX.npy) and evaluates every model found
in --models-dir (metadata.json + weights.pt) plus the DFN3 teacher baseline.

Requires: pesq (pip install pesq) — ITU P.862 wideband PESQ, works on
Windows + Linux. Falls back to skipping PESQ if the package is missing.
"""
import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import soundfile as sf
from scipy.signal import resample_poly

def si_sdr(ref, est):
    ref = ref - ref.mean(); est = est - est.mean()
    alpha = np.dot(ref, est) / (np.dot(ref, ref) + 1e-10)
    proj, noise = alpha * ref, est - alpha * ref
    return float(10 * np.log10((proj @ proj + 1e-10) / (noise @ noise + 1e-10)))

def stoi_score(ref, est, fs):
    try:
        from pystoi import stoi
    except ImportError:
        return None
    if fs != 16000:
        g = math.gcd(16000, fs)
        ref = resample_poly(ref, 16000 // g, fs // g)
        est = resample_poly(est, 16000 // g, fs // g)
    return float(stoi(ref, est, 16000, extended=False))

def pesq_score(ref, est, fs):
    """ITU P.862 wideband PESQ. Resamples to 16 kHz (PESQ wideband mode)."""
    try:
        from pesq import pesq as pesq_fn
    except ImportError:
        return None
    if fs != 16000:
        g = math.gcd(16000, fs)
        ref16 = resample_poly(ref, 16000 // g, fs // g)
        est16 = resample_poly(est, 16000 // g, fs // g)
    else:
        ref16, est16 = ref, est
    try:
        return float(pesq_fn(16000, ref16, est16, mode="wb"))
    except Exception:
        return None  # some segments are too short or too noisy for PESQ

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True, help="dir with noisy_XX.npy + clean_XX.npy")
    ap.add_argument("--models-dir", default="models", help="dir with <name>/{metadata.json, weights.pt}")
    ap.add_argument("--out", default="runs/overnight/report", help="output dir for report")
    ap.add_argument("--teacher-dir", default="", help="path to DFN3 model dir for teacher baseline")
    ap.add_argument("--max-pairs", type=int, default=0, help="0 = all pairs")
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir)
    models_dir = Path(args.models_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # discover eval pairs
    noisy_files = sorted(eval_dir.glob("noisy_*.npy"))
    clean_files = sorted(eval_dir.glob("clean_*.npy"))
    assert noisy_files, f"no noisy_*.npy in {eval_dir}"
    pairs = []
    for nf in noisy_files:
        idx = nf.stem.split("_")[1]
        cf = eval_dir / f"clean_{idx}.npy"
        if cf.exists():
            pairs.append({"noisy": np.load(nf).astype("float32"),
                          "clean": np.load(cf).astype("float32"),
                          "idx": idx})
    if args.max_pairs > 0:
        pairs = pairs[:args.max_pairs]
    print(f"eval pairs: {len(pairs)}")

    # discover models
    import importlib
    sys.path.insert(0, ".")
    from training.archs import build

    models = {}
    for model_dir in sorted(models_dir.iterdir()):
        meta = model_dir / "metadata.json"
        weights = model_dir / "weights.pt"
        if not meta.exists() or not weights.exists():
            continue
        m = json.loads(meta.read_text(encoding="utf-8"))
        arch_name = m.get("arch", "")
        native_sr = m.get("native_sr", 48000)
        config = m.get("config", {})
        try:
            model = build(arch_name, **config).to(DEV)
            sd = torch.load(weights, map_location="cpu", weights_only=True)
            missing, unexpected = model.load_state_dict(sd, strict=False)
            if missing or unexpected:
                print(f"  [warn] {model_dir.name}: missing={missing[:2]} unexpected={unexpected[:2]}")
            models[model_dir.name] = {"model": model, "native_sr": native_sr}
            print(f"  loaded {model_dir.name} (arch={arch_name}, sr={native_sr})")
        except Exception as e:
            print(f"  [skip] {model_dir.name}: {str(e)[:80]}")

    print(f"models: {sorted(models.keys())}")

    # DFN3 teacher baseline
    if args.teacher_dir:
        from df.enhance import init_df, df_features
        from df.utils import as_complex
        teacher, df_state, _ = init_df(model_base_dir=args.teacher_dir)
        teacher.eval()
        models["dfn3_teacher"] = {"model": teacher, "native_sr": 48000, "is_dfn3": True}
        print("DFN3 teacher loaded")

    def enhance_df3(model, df_state, noisy48):
        import torch.nn.functional as FF
        from df.enhance import df_features
        from df.utils import as_complex
        with torch.no_grad():
            mdev = next(model.parameters()).device
            n_fft, hop = df_state.fft_size(), df_state.hop_size()
            audio = FF.pad(torch.from_numpy(noisy48)[None], (0, n_fft))
            nb_df = getattr(model, "nb_df", getattr(model, "df_bins", 96))
            spec, erb_f, spec_f = df_features(audio, df_state, nb_df, device=mdev)
            enh = model(spec.clone(), erb_f, spec_f)[0].cpu()
            wav = torch.as_tensor(df_state.synthesis(as_complex(enh.squeeze(1)).numpy()))
            d = n_fft - hop
            return wav[:, d : noisy48.shape[-1] + d].numpy()[0]

    # run evaluation
    all_rows = []
    for model_name, minfo in models.items():
        model = minfo["model"]
        native_sr = minfo.get("native_sr", 48000)
        is_dfn3 = minfo.get("is_dfn3", False)
        model.eval()
        for p in pairs:
            noisy48 = p["noisy"]; clean48 = p["clean"]
            n = min(len(clean48), len(noisy48))
            with torch.no_grad():
                if is_dfn3:
                    est48 = enhance_df3(model, df_state, noisy48)
                else:
                    noisy_in = resample(noisy48, SR, native_sr)
                    est_nat = model(torch.from_numpy(noisy_in)[None].to(DEV)).cpu().numpy()[0]
                    est48 = resample(est_nat, native_sr, SR)
            n2 = min(len(clean48), len(est48))
            row = {"model": model_name, "pair": p["idx"],
                   "si_sdr": round(si_sdr(clean48[:n], est48[:n2]), 3),
                   "stoi": None, "pesq": None}
            s = stoi_score(clean48[:n], est48[:n2], SR)
            if s is not None: row["stoi"] = round(s, 4)
            ps = pesq_score(clean48[:n], est48[:n2], SR)
            if ps is not None: row["pesq"] = round(ps, 3)
            all_rows.append(row)
        print(f"[{model_name}] done ({len(pairs)} pairs)", flush=True)

    # aggregate
    import collections
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for row in all_rows:
        for metric in ("si_sdr", "stoi", "pesq"):
            if row[metric] is not None:
                agg[row["model"]][metric].append(row[metric])

    print("\n=== COMPARISON TABLE ===")
    header = f"{'model':<30s} {'params':>8s} {'SI-SDR':>8s} {'STOI':>8s} {'PESQ':>8s}"
    print(header)
    print("-" * len(header))
    table = []
    def fmt(v, w, prec):
        return f"{v:>{w}.{prec}f}" if v is not None else "—".rjust(w)
    for name in sorted(agg.keys()):
        m = agg[name]
        si = round(float(np.mean(m["si_sdr"])), 2) if m["si_sdr"] else None
        st = round(float(np.mean(m["stoi"])), 4) if m["stoi"] else None
        pe = round(float(np.mean(m["pesq"])), 3) if m["pesq"] else None
        params = "?"
        for row in all_rows:
            if row["model"] == name:
                for mn, mi in models.items():
                    if mn == name:
                        params = f"{sum(p_.numel() for p_ in mi['model'].parameters())/1e3:.1f}K"
                        break
        table.append({"model": name, "params": params, "si_sdr": si, "stoi": st, "pesq": pe})
        print(f"{name:<30s} {params:>8s} {fmt(si, 8, 2)} {fmt(st, 8, 4)} {fmt(pe, 8, 3)}")

    # save
    results = {"protocol": "full-metrics (SI-SDR + STOI + PESQ wideband)",
               "num_pairs": len(pairs),
               "table": table, "per_file": all_rows}
    (out / "eval_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # markdown table
    md = ["# Evaluation results", "",
          f"Eval pairs: {len(pairs)} | Protocol: SI-SDR + STOI@16k + PESQ-wb@16k", "",
          "| model | params | SI-SDR ↑ | STOI ↑ | PESQ ↑ |", "|---|---|---|---|---|"]
    for row in table:
        md.append(f"| {row['model']} | {row['params']} | "
                  f"{row['si_sdr'] if row['si_sdr'] is not None else '—'} | "
                  f"{row['stoi'] if row['stoi'] is not None else '—'} | "
                  f"{row['pesq'] if row['pesq'] is not None else '—'} |")
    (out / "EVAL_TABLE.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nresults -> {out / 'eval_results.json'}")
    print(f"table -> {out / 'EVAL_TABLE.md'}")

if __name__ == "__main__":
    main()
