"""One-shot local figure regeneration, gated on sustained low CPU and GPU load.

Uses only the standard library while waiting. Does not install packages, download
weights, or send messages. Status and logs are written beneath the output folder.
"""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from idle_resources import LIMITS, observe

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "docs/tex"
SCRIPTS = PAPER / "scripts"
GENERATOR = SCRIPTS / "regenerate_example_figures.py"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


class Job:
    def __init__(self, args):
        self.args = args
        self.output = args.output.resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.source_paths = {p.name: p for p in (GENERATOR, Path(__file__), SCRIPTS / "idle_resources.py", SCRIPTS / "pangolin_paper_renderer.py", ROOT / "pyslam/viz/viewer3D.py")}
        self.sources = {name: digest(path) for name, path in self.source_paths.items()}
        self.state = dict(status="waiting_for_idle", limits=LIMITS, stable_samples=args.stable_samples,
                          poll_seconds=args.poll_seconds, sources=self.sources, automatic_restart=True)
        self.child = None

    def status(self, **fields):
        self.state.update(fields, updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        save(self.output / "status.json", self.state)

    def stop_child(self):
        if self.child is not None and self.child.poll() is None:
            os.killpg(self.child.pid, signal.SIGINT)
            try:
                self.child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(self.child.pid, signal.SIGKILL)
                self.child.wait()

    def check_sources(self):
        for name, sha in self.sources.items():
            if digest(self.source_paths[name]) != sha:
                raise RuntimeError(f"Generator source changed while queued: {name}; re-arm after review")

    def wait_idle(self, stage):
        stable = 0
        while stable < self.args.stable_samples:
            self.check_sources()
            sample = observe()
            stable = stable + 1 if sample["idle"] else 0
            self.status(status="waiting_for_idle", next_stage=stage, resources=sample, consecutive_idle=stable)
            print(json.dumps({"stage": stage, "idle_samples": stable, "resources": sample}), flush=True)
            if stable < self.args.stable_samples:
                time.sleep(self.args.poll_seconds)

    def run_process(self, stage, command, cwd=ROOT, wait=True):
        while True:
            if wait:
                self.wait_idle(stage)
            self.status(status="running", stage=stage, command=[str(x) for x in command])
            env = dict(os.environ, HF_HUB_OFFLINE="1", MPLBACKEND="Agg", OMP_NUM_THREADS="2",
                       OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
                       PYSLAM_USE_CPP="1" if stage == "slam" else "0")
            paused = False
            with (self.output / (stage + ".log")).open("a") as log:
                self.child = subprocess.Popen([str(x) for x in command], cwd=cwd, env=env,
                                              stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                high_samples = 0
                while self.child.poll() is None:
                    try:
                        self.child.wait(timeout=10)
                        break
                    except subprocess.TimeoutExpired:
                        sample = observe()
                        # The job itself uses GPU compute and up to 1.5 CPU cores.
                        # Stop for another compute process, lost telemetry, or sustained
                        # substantial CPU pressure, rather than counting our own GPU use.
                        foreign = []
                        for pid in sample.get("gpu_compute_pids", []):
                            try:
                                if os.getpgid(pid) != self.child.pid:
                                    foreign.append(pid)
                            except ProcessLookupError:
                                pass
                        high = ("gpu_error" in sample or bool(foreign) or
                                sample["cpu_busy_percent"] > 35 or sample["cpu_pressure_avg10"] > 15)
                        high_samples = high_samples + 1 if high else 0
                        self.status(resources=sample, foreign_gpu_compute_pids=foreign)
                        if foreign or "gpu_error" in sample or high_samples >= 2:
                            self.stop_child()
                            paused = True
                            self.status(status="paused_for_load", stage=stage)
                            break
                code = self.child.returncode
                self.child = None
            if paused or code == 75:
                wait = True
                continue
            if code:
                raise RuntimeError(f"{stage} failed with exit {code}; see {stage}.log")
            return

    def complete(self, stage):
        try:
            meta = json.loads((self.output / (stage + ".json")).read_text())
            raw = self.output / (stage + ".npz")
            if not raw.is_file() or raw.stat().st_size < 1024:
                return False
            if stage == "slam":
                return (meta.get("processed_frames") == 301 and meta.get("num_points", 0) >= 100
                        and meta.get("core") == "cpp" and meta.get("loop_closure") is False)
            if stage == "dense":
                return meta.get("num_points", 0) >= 1000 and len(meta.get("frame_ids", [])) == 55
            return (meta.get("method") == "SOLV3R" and meta.get("num_views") == 16
                    and meta.get("device") == "cuda" and meta.get("calls") == 16)
        except (OSError, ValueError):
            return False

    def run(self):
        lock = (self.output / "idle-worker.lock").open("w")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if not (getattr(self.args, "figure3", False) or getattr(self.args, "dense_and_sfv", False)):
                # All three example figures are repository screenshots: nothing to regenerate.
                self.status(status="completed", automatic_restart=False, note="nothing selected")
                return
            # Figure 3 must not wait on dense fusion or learned reconstruction.
            if not self.complete("slam"):
                self.run_process("slam", [sys.executable, GENERATOR, "slam", "--base-path", self.args.base_path,
                                          "--output", self.output])
            if not self.complete("slam"):
                raise RuntimeError("Missing valid SLAM capture for Figure 3")
            self.run_process("sparse", [sys.executable, GENERATOR, "sparse", "--base-path", self.args.base_path,
                                       "--output", self.output])
            if getattr(self.args, "figure3", False):
                self.wait_idle("publish_figure3")
                self.publish_sparse()
            if not getattr(self.args, "dense_and_sfv", False):
                # The dense and Scene from Views figures keep the repository screenshots.
                self.status(status="completed", automatic_restart=False, pdf=str(PAPER / "document.pdf"))
                return
            for stage in ("slam", "dense", "sfv"):
                if self.complete(stage):
                    print(f"Reusing valid {stage} capture", flush=True)
                    continue
                self.run_process(stage, [sys.executable, GENERATOR, stage, "--base-path", self.args.base_path,
                                        "--output", self.output, "--device", "cuda"])
                if not self.complete(stage):
                    raise RuntimeError(f"{stage} returned without a valid capture")
            self.run_process("render", [sys.executable, GENERATOR, "render", "--base-path", self.args.base_path,
                                        "--output", self.output])
            self.wait_idle("publish_and_build")
            self.publish()
            self.status(status="completed", automatic_restart=False, pdf=str(PAPER / "document.pdf"))
        except BaseException as error:
            self.stop_child()
            self.status(status="failed" if not isinstance(error, KeyboardInterrupt) else "cancelled",
                        error=str(error), automatic_restart=False)
            raise
        finally:
            lock.close()

    def publish_sparse(self):
        staged = self.output / "sparse_rendered"
        names = ["example_sparse_map.png", "example_figures.json", "sparse_capture_summary.json"]
        manifest = json.loads((staged / "example_figures.json").read_text())
        record = manifest["example_sparse_map.png"]
        if digest(staged / "example_sparse_map.png") != record["sha256"]:
            raise RuntimeError("Sparse figure checksum mismatch")
        meta = json.loads((staged / "sparse_capture_summary.json").read_text())
        if record["point_count"] != meta["num_points"] or meta["num_points"] < 100:
            raise RuntimeError("Sparse figure/capture metadata mismatch")
        document = PAPER / "document.tex"
        original = document.read_text()
        label = "fig:example-sparse-map"
        position = original.index("\\label{" + label + "}")
        start = original.rindex(r"\caption{", 0, position)
        end = original.index("\n", start)
        caption = (r"\caption{Current indirect-SLAM example on TUM \texttt{fr1\_desk}, associated RGB-D frames 0--300. "
                   r"(a) RGB input at frame 150. (b) Pangolin-based Viewer3D rendering of the final sparse map from ORB2 tracking with the Python orchestrator, "
                   r"C++ core, synchronous local mapping, and no loop closure: "
                   + f"{meta['num_points']:,} landmarks and {meta['num_keyframes']} keyframes. "
                   + r"Blue: landmarks; orange: estimated camera path; teal: a subset of keyframe frustums "
                   r"(10\,cm display length). All landmarks are displayed in the native SLAM world frame, with metric scale "
                   r"from RGB-D; no ground-truth alignment or point-cloud crop is applied. "
                   r"This captured run is an illustration, separate from the benchmark tables.}")
        updated = original[:start] + caption + original[end:]
        backup = self.output / ("figure3-backup-" + time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 10**9:09d}")
        backup.mkdir()
        targets = [(document, backup / "document.tex"), (PAPER / "document.pdf", backup / "document.pdf")]
        targets += [(PAPER / "images_tex" / name, backup / name) for name in names]
        for target, saved in targets:
            if target.exists():
                shutil.copyfile(target, saved)
        if document.read_text() != original:
            raise RuntimeError("Document changed before Figure 3 publication")
        try:
            for name in names:
                shutil.copyfile(staged / name, PAPER / "images_tex" / name)
            document.write_text(updated)
            self.run_process("latex_sparse", ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
                                              "document.tex"], cwd=PAPER, wait=False)
            images = subprocess.check_output(["pdfimages", "-f", "1", "-l", "1", "-list", PAPER / "document.pdf"], text=True)
            if not any("1077" in line and "1615" in line for line in images.splitlines()):
                raise RuntimeError("Figure 3 publication moved the first-page teaser")
        except BaseException:
            if document.read_text() == updated:
                for target, saved in targets:
                    if saved.exists():
                        shutil.copyfile(saved, target)
                    elif target.exists():
                        target.unlink()
            raise
        self.status(figure3_published=True, figure3_points=meta["num_points"])
        (self.output / "FIGURE3_COMPLETED.md").write_text(
            "Figure 3 replaced with the current TUM RGB-D sparse-map capture; PDF rebuilt.\n"
            "See images_tex/sparse_capture_summary.json for the run configuration.\n")

    def publish(self):
        """Publish the dense and Scene from Views figures. Figure 3 belongs to publish_sparse()."""
        staged = self.output / "rendered"
        names = ["example_dense_mapping.png", "example_scene_from_views.png",
                 "example_reference_rgb.png", "example_reference_geometry.png", "example_figures.json",
                 "fresh_run_summary.json"]
        for name in names:
            if not (staged / name).is_file() or (staged / name).stat().st_size == 0:
                raise RuntimeError(f"Missing staged asset: {name}")
        manifest = json.loads((staged / "example_figures.json").read_text())
        published = json.loads((PAPER / "images_tex/example_figures.json").read_text())
        key = "example_sparse_map.png"
        if manifest.get(key) != published.get(key):
            raise RuntimeError("The staged manifest does not describe the published Figure 3")
        for name in names[:4]:
            if digest(staged / name) != manifest[name]["sha256"]:
                raise RuntimeError(f"Asset checksum mismatch: {name}")
        summary = json.loads((staged / "fresh_run_summary.json").read_text())
        if summary["dense"]["num_points"] < 1000:
            raise RuntimeError("Invalid dense reconstruction")
        document = PAPER / "document.tex"
        original = document.read_text()
        updated = original
        captions = {
            "fig:example-dense-mapping": r"""Fresh dense reconstruction from measured RGB-D on TUM \texttt{fr1\_desk}. Every fifth associated frame in 30--300 is fused with an Open3D tensor TSDF at the final poses of the ORB2 run in Fig.~\ref{fig:example-sparse-map}; ground-truth poses are not used in fusion. Images and depth are undistorted with the TUM calibration, with 1\,cm voxels, 4\,cm TSDF truncation, and a 4\,m depth limit; the displayed points are extracted mesh vertices. For display, the reconstruction and the estimated camera path (orange) are rigidly aligned to ground truth and cropped to the reference region of Fig.~\ref{fig:example-scene-from-views}; Fig.~\ref{fig:example-sparse-map} instead shows the native SLAM frame. This illustrates reconstruction and is not a measured comparison of integrators.""",
            "fig:example-scene-from-views": r"""Fresh reconstruction on 16 evenly spaced views of TUM \texttt{fr1\_desk}, associated frames 30--300. Top: first undistorted RGB input. (a) Reference geometry from measured depth and motion-capture poses, limited to 0.1--4\,m. (b) SOLV3R with released weights, 16 solver calls, long side 504, a 3rd-percentile confidence filter, and CUDA bf16 autocast with fp32 weights. Only RGB images are supplied to the model. The predicted cloud and poses receive a single Sim(3) display alignment, with no ICP. Both clouds use identical Pangolin viewpoints and display bounds, the reference bounding box plus a 10\,cm margin, and at most 120,000 displayed points. Orange: reference path in (a), estimated path in (b). This illustration uses a different frame range from the benchmark tables.""",
        }
        for label, caption in captions.items():
            position = updated.index("\\label{" + label + "}")
            start = updated.rindex(r"\begin{figure}", 0, position)
            end = updated.index(r"\end{figure}", position) + len(r"\end{figure}")
            if label == "fig:example-scene-from-views":
                graphic = r"""\includegraphics[width=0.36\textwidth]{images_tex/example_reference_rgb.png}

\begin{minipage}{0.49\textwidth}
\includegraphics[width=\linewidth]{images_tex/example_reference_geometry.png}
\centering\small (a) Measured RGB-D reference
\end{minipage}\hfill
\begin{minipage}{0.49\textwidth}
\includegraphics[width=\linewidth]{images_tex/example_scene_from_views.png}
\centering\small (b) SOLV3R, RGB input only
\end{minipage}"""
            else:
                graphic = r"\includegraphics[width=0.92\textwidth]{images_tex/example_dense_mapping.png}"
            block = ("\\begin{figure}[htbp]\n\\centering\n" + graphic + "\n\\caption{" + caption + "}\n"
                     "\\label{" + label + "}\n\\end{figure}")
            updated = updated[:start] + block + updated[end:]
        if original.split(r"\tableofcontents", 1)[0] != updated.split(r"\tableofcontents", 1)[0]:
            raise RuntimeError("Publication unexpectedly changed the title/abstract/teaser page")
        backup = self.output / ("publication-backup-" + time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 10**9:09d}")
        backup.mkdir()
        targets = [(document, backup / "document.tex"), (PAPER / "document.pdf", backup / "document.pdf")]
        targets += [(PAPER / "images_tex" / name, backup / name) for name in names]
        existing = []
        for target, saved in targets:
            if target.exists():
                shutil.copyfile(target, saved)
                existing.append((target, saved))
        if document.read_text() != original:
            raise RuntimeError("Document changed during preparation; no publication performed")
        try:
            for name in names:
                shutil.copyfile(staged / name, PAPER / "images_tex" / name)
            document.write_text(updated)
            self.run_process("latex", ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
                                       "document.tex"], cwd=PAPER, wait=False)
            text = subprocess.check_output(["pdftotext", "-f", "1", "-l", "1", PAPER / "document.pdf", "-"], text=True)
            images = subprocess.check_output(["pdfimages", "-f", "1", "-l", "1", "-list", PAPER / "document.pdf"], text=True)
            if "Abstract" not in text or not any("1077" in line and "1615" in line for line in images.splitlines()):
                raise RuntimeError("Opening-page check failed: abstract and teaser must both be on page one")
            log = (PAPER / "document.log").read_text()
            if "undefined references" in log or "Fatal error" in log:
                raise RuntimeError("LaTeX reference/error check failed")
        except BaseException:
            # Never overwrite concurrent user edits while rolling back our own publication.
            if document.read_text() == updated:
                for target, saved in existing:
                    shutil.copyfile(saved, target)
                for target, saved in targets:
                    if not saved.exists() and target.exists():
                        target.unlink()
            raise
        (self.output / "COMPLETED.md").write_text(
            "Fresh figures published and PDF rebuilt.\n\n"
            f"SLAM: {summary['slam']['num_points']} landmarks, {summary['slam']['num_keyframes']} keyframes.\n"
            f"Dense: {summary['dense']['num_points']} points.\n"
            f"SOLV3R ATE: {summary['sfv']['metrics']['ate_rmse'] * 100:.2f} cm (illustrative run).\n"
            "Opening-page teaser verified. See images_tex/fresh_run_summary.json for provenance.\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results/paper_figures_2026_12_20")
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--stable-samples", type=int, default=3)
    parser.add_argument("--figure3", action="store_true",
                        help="replace the Figure 3 screenshot with the TUM fr1_desk sparse-map rendering")
    parser.add_argument("--dense-and-sfv", action="store_true",
                        help="after Figure 3, also replace the dense and Scene from Views screenshots")
    args = parser.parse_args()
    if args.poll_seconds < 30 or args.stable_samples < 3:
        parser.error("Require at least three idle samples, at least 30 seconds apart")
    job = Job(args)
    def terminate(signum, frame):
        raise KeyboardInterrupt("local regeneration stopped")
    signal.signal(signal.SIGTERM, terminate)
    job.run()


if __name__ == "__main__":
    main()
