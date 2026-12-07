"""Listening test package: WAVs + mel spectrograms + HTML player for eval48 pairs.

Selects 3 eval pairs spanning the SNR range, enhances them with DFN3 teacher +
3 student models, writes WAVs (48 kHz PCM16) and per-pair mel-spectrogram PNGs,
plus a self-contained index.html with players and a MOS rating table (CSV export).

Usage: python -m eval.listening_samples [--pairs 0,1,2] [--out runs/overnight/report/listening]
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torchaudio
from scipy.signal import resample_poly

ML = Path(__file__).resolve().parents[1]
EVAL_DIR = ML / "runs" / "overnight" / "eval48"
SR = 48000
DEV = "cuda" if torch.cuda.is_available() else "cpu"

SYSTEMS = [
    ("noisy", "Noisy input"),
    ("dfn3_teacher", "DFN3 teacher"),
    ("dtln_v1", "DTLN-scratch (E4)"),
    ("gtcrn48_distilled_v1", "GTCRN48-distilled (D)"),
    ("dtln_distilled_v1", "DTLN-distilled (E7)"),
]


def resample(x, sr_from, sr_to):
    if sr_from == sr_to:
        return x.astype("float32")
    g = math.gcd(sr_to, sr_from)
    return resample_poly(x, sr_to // g, sr_from // g).astype("float32")


def estimate_snr(clean, noisy):
    noise = noisy - clean
    return 10 * math.log10((clean @ clean + 1e-10) / (noise @ noise + 1e-10))


def load_students():
    from training.archs import build
    students = {}
    for name, arch in [("dtln_v1", "dtln"), ("gtcrn48_distilled_v1", "gtcrn_48"),
                       ("dtln_distilled_v1", "dtln")]:
        sd = torch.load(ML / "models" / name / "weights.pt", map_location="cpu", weights_only=True)
        net = build(arch).to(DEV)
        missing, unexpected = net.load_state_dict(sd, strict=False)
        assert not missing and not unexpected, (name, missing[:2], unexpected[:2])
        students[name] = net.eval()
    return students


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="", help="comma-separated pair ids; default auto-select 3 by SNR spread")
    ap.add_argument("--out", default="runs/overnight/report/listening")
    args = ap.parse_args()
    out = ML / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # load all pairs + estimate SNR
    pairs = {}
    for f in sorted(EVAL_DIR.glob("noisy_*.npy")):
        i = int(f.stem.split("_")[1])
        cf = EVAL_DIR / f"clean_{i:02d}.npy"
        if cf.exists():
            noisy = np.load(f).astype("float32")
            clean = np.load(cf).astype("float32")
            n = min(len(clean), len(noisy))
            if float(np.sqrt((clean[:n] ** 2).mean())) < 1e-4:
                print(f"pair {i:02d}: SILENT (all-zero segment) — skipped")
                continue
            pairs[i] = {"noisy": noisy[:n], "clean": clean[:n],
                        "snr": round(estimate_snr(clean[:n], noisy[:n]), 1)}
    print("pair SNRs:", {i: p["snr"] for i, p in sorted(pairs.items())})

    if args.pairs:
        sel = [int(x) for x in args.pairs.split(",")]
    else:
        # listening test needs audibly noisy clips: take the 3 lowest SNRs (distinct values)
        by_snr = sorted(pairs, key=lambda i: pairs[i]["snr"])
        sel, seen = [], set()
        for i in by_snr:
            s = round(pairs[i]["snr"])
            if s not in seen:
                sel.append(i)
                seen.add(s)
            if len(sel) == 3:
                break
    print("selected pairs:", sel)

    students = load_students()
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

    # mel transform (shared for plots)
    mel = torchaudio.transforms.MelSpectrogram(SR, n_fft=2048, hop_length=512,
                                               n_mels=128, f_min=50, f_max=24000)
    to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    index_rows = []
    for i in sel:
        p = pairs[i]
        tag = f"pair{i:02d}_snr{int(round(p['snr'])):+d}dB"
        pdir = out / f"pair{i:02d}"
        pdir.mkdir(exist_ok=True)

        # enhance all systems
        ests = {}
        for name, _label in SYSTEMS:
            if name == "noisy":
                ests[name] = p["noisy"]
            elif name == "dfn3_teacher":
                ests[name] = enhance_df3(p["noisy"])[: len(p["clean"])]
            else:
                native_sr = 16000 if students[name].__class__.__name__ != "GTCRN48" else 48000
                with torch.no_grad():
                    if native_sr != SR:
                        x = resample(p["noisy"], SR, native_sr)
                        e = students[name](torch.from_numpy(x)[None].to(DEV)).cpu().numpy()[0]
                        ests[name] = resample(e, native_sr, SR)
                    else:
                        ests[name] = students[name](torch.from_numpy(p["noisy"])[None].to(DEV)).cpu().numpy()[0]
        ests["clean"] = p["clean"]

        # write WAVs (clean included for reference)
        for name, wav in ests.items():
            w = np.clip(wav, -1.0, 1.0)
            torchaudio.save(str(pdir / f"{name}.wav"), torch.from_numpy(w)[None], SR, encoding="PCM_S", bits_per_sample=16)

        # mel figure: shared color scale, dB range from clean
        fig, axes = plt.subplots(len(ests), 1, figsize=(10, 2.0 * len(ests)), sharex=True)
        ref_db = to_db(mel(torch.from_numpy(p["clean"])[None] ** 2))
        vmin, vmax = float(ref_db.max()) - 70, float(ref_db.max())
        for ax, (name, label) in zip(axes, list(SYSTEMS) + [("clean", "Clean reference")]):
            db = to_db(mel(torch.from_numpy(ests[name])[None] ** 2))
            ax.imshow(db[0].numpy(), origin="lower", aspect="auto", cmap="magma",
                      vmin=vmin, vmax=vmax, extent=[0, len(ests[name]) / SR, 0, SR / 1000])
            ax.set_ylabel(f"{label}\n{SR//1000}kHz", fontsize=8)
            ax.tick_params(labelsize=7)
        axes[-1].set_xlabel("time (s)", fontsize=8)
        fig.suptitle(f"{tag}  |  eval48 mel spectrograms (shared dB scale)", fontsize=10)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(out / f"{tag}_mel.png", dpi=130)
        plt.close(fig)
        print(f"pair {i} (SNR {p['snr']:+.1f} dB): wavs + mel done", flush=True)

        index_rows.append({"tag": tag, "pair": i, "snr": p["snr"], "dir": f"pair{i:02d}"})

    # self-contained index.html: players + MOS table + CSV export
    def esc(s):
        return s.replace("&", "&amp;").replace("<", "&lt;")
    html = ["<!DOCTYPE html><html><head><meta charset='utf-8'><title>Listening test — eval48</title>",
            "<style>body{font-family:system-ui;max-width:860px;margin:24px auto;padding:0 16px}",
            "table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:6px 8px;font-size:13px}",
            "audio{width:220px;height:28px}td.rate{text-align:center}.mel{width:100%;margin:12px 0}",
            "button{margin:8px 0;padding:8px 14px}h2{margin:28px 0 6px}</style></head><body>",
            "<h1>Listening test — speech enhancement (eval48)</h1>",
            "<p>Rate each system <b>1–5</b> (5 = noise fully removed & speech natural, 1 = unusable). "
            "Random order per pair; clean reference included at the end. Click <i>Export CSV</i> when done.</p>",
            "<button onclick='exportCSV()'>Export CSV</button> <span id='progress'></span>",
            "<table id='tbl'><tr><th>pair</th><th>system (blind)</th><th>audio</th><th>score 1–5</th></tr>"]

    import random
    random.seed(7)  # fixed blind order, reproducible
    js_rows = []
    for r in index_rows:
        html.append(f"<h2>{esc(r['tag'])}</h2>")
        order = [(n, l) for n, l in SYSTEMS]
        random.shuffle(order)
        for n, label in order:
            blind = f"System {chr(65 + len(js_rows) % 5)}"
            html.append(f"<tr><td>{r['tag']}</td><td>{blind}</td>"
                        f"<td><audio controls preload='none' src='{r['dir']}/{n}.wav'></audio></td>"
                        f"<td class='rate'><input type='number' min='1' max='5' style='width:44px'></td></tr>")
            js_rows.append([r["tag"], n, label, blind])
        html.append(f"<tr><td>{r['tag']}</td><td><b>Clean reference</b></td>"
                    f"<td><audio controls preload='none' src='{r['dir']}/clean.wav'></audio></td><td></td></tr>")
        html.append(f"<img class='mel' src='{r['tag']}_mel.png'>")

    html.append("</table>")
    html.append("""<script>
const rows = %s;
function exportCSV(){
  const inputs = document.querySelectorAll('#tbl input');
  let csv = 'pair,system_key,system_label,blind_name,score\\n';
  let filled = 0;
  rows.forEach((r, i) => {
    const v = inputs[i].value;
    if (v) filled++;
    csv += [r[0], r[1], '"' + r[2] + '"', r[3], v].join(',') + '\\n';
  });
  document.getElementById('progress').textContent = filled + '/' + rows.length + ' rated';
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], {type: 'text/csv'}));
  a.download = 'listening_scores.csv'; a.click();
}
</script></body></html>""" % json.dumps(js_rows))
    (out / "index.html").write_text("\n".join(html), encoding="utf-8")
    print(f"\nlistening test -> {out / 'index.html'}")
    print("systems are blinded (System A–E); key: " + json.dumps({r[3]: r[2] for r in js_rows}))


if __name__ == "__main__":
    main()
