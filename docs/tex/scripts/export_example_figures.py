"""Copy recorded GPU trajectory plots into the paper.

Run from any directory. The two trajectory figures require the gitignored
December 19--20 consumer-GPU results. Current reconstruction illustrations
are generated separately by regenerate_example_figures.py.
"""

import hashlib
import json
from pathlib import Path
import shutil


PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parents[1]
RUN = ROOT / "results/eval_scene_from_views_2026_12_19_consumer_gpu"


def main():
    examples = {}
    manifest_path = PAPER / "images_tex/example_figures.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for mode, name in (("SOLV3R", "sfv_office64_solv3r_xy.png"),
                       ("SOLV3R_streaming", "sfv_office64_streaming_xy.png")):
        job = RUN / "fr3_long_office_household/start30_n64_end2430" / mode
        examples[name] = job / "plot/evo_2dplot_final_xy.png"
        metrics = json.loads((job / "metrics.json").read_text())
        assert metrics["status"] == "ok" and metrics["num_views"] == 64
        manifest[name] = {
            "dataset": metrics["dataset"], "frame_ids": metrics["frame_ids"],
            "method_label": metrics["method_label"], "ate_rmse_m": metrics["ate_rmse"],
            "alignment": "Sim(3), final camera centres", "projection": "xy",
        }
    # Check every source before writing any output.
    for source in examples.values():
        if not source.is_file():
            raise FileNotFoundError(source)
    destination = PAPER / "images_tex"
    destination.mkdir(exist_ok=True)
    for name, source in examples.items():
        shutil.copyfile(source, destination / name)
        manifest.setdefault(name, {"role": "qualitative example; configuration unavailable"})
        manifest[name].update(source=str(source.relative_to(ROOT)),
                              sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                              processing="byte-for-byte copy; no image modification")
    (destination / "example_figures.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Copied {len(examples)} figures; provenance: {destination / 'example_figures.json'}")


if __name__ == "__main__":
    main()
