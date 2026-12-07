"""Re-cache English pools WITH speaker ids + rebuild eval_eng (speaker-disjoint, 16 kHz).

Safe to run while training is in progress: only touches eng_*/ caches and
eval_eng/ (never the data_* training npys).
Run on the slot: python3 recache_eng.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/kaggle/working")
import overnight_runner_v2 as v2

import numpy as np

mls = v2._download_english("mls", "parler-tts/mls_eng",
                           v2.DATA / "eng_mls", v2.ENG_POOL_H)
ps = v2._download_english("ps", "MLCommons/peoples_speech",
                          v2.DATA / "eng_ps", v2.ENG_POOL_H, config="clean")
eng_train = mls["train"] + ps["train"]
eng_eval = mls["eval"] + ps["eval"]

# refresh valid_files.json eng entries
vf_path = v2.WORK / "valid_files.json"
vf = json.loads(vf_path.read_text())
vf["eng_train"] = eng_train
vf["eng_eval"] = eng_eval
vf_path.write_text(json.dumps(vf, indent=2))
print(f"[recache] eng_train={len(eng_train)} eng_eval={len(eng_eval)} "
      f"speakers: mls={mls['speakers']} ps={ps['speakers']} "
      f"disjoint: mls={mls['speaker_disjoint']} ps={ps['speaker_disjoint']}")

# rebuild eval_eng: 20 stratified pairs from English eval speakers + DEMAND eval noise
import glob as _g
import math
import soundfile as sf
from scipy.signal import resample_poly

vivos_test = sorted(_g.glob(str(v2.DATA / "**/test/**/*.wav"), recursive=True))
eval_noise = sorted(_g.glob(str(v2.DATA / "demand_eval/*.wav")))
eng_dir = v2.WORK / "eval_eng"
eng_dir.mkdir(exist_ok=True)

meta = {"pairs": [], "snrs": []}
for i in range(v2.NUM_EVAL_PAIRS):
    snr_target = v2.SNRS_EVAL[i % len(v2.SNRS_EVAL)]
    mix = None
    for attempt in range(5):
        rng = np.random.default_rng(v2.SEED + 888 + i + attempt * 1_000_003)
        pools = {"vivos": vivos_test, "eng": eng_eval, "noise": eval_noise, "rirs": []}
        mix = v2._mix(pools, rng, rir_on=False, snr=snr_target)
        if mix is not None:
            break
    assert mix is not None, f"eval_eng pair {i}"
    noisy, clean, _ = mix
    # audit #12: eval_eng is 16 kHz (was saved at 48 kHz by mistake)
    noisy = resample_poly(noisy, 1, 3).astype("float32")
    clean = resample_poly(clean, 1, 3).astype("float32")
    np.save(eng_dir / f"noisy_{i:02d}.npy", noisy.astype("float16"))
    np.save(eng_dir / f"clean_{i:02d}.npy", clean.astype("float16"))
    meta["pairs"].append(i)
    meta["snrs"].append(snr_target)
(eng_dir / "meta.json").write_text(json.dumps(meta, indent=2))
print(f"[recache] eval_eng rebuilt: {len(meta['pairs'])} pairs @16 kHz from "
      f"{len(eng_eval)} speaker-disjoint English files")
