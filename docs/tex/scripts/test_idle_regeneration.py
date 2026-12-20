"""Lightweight idle-gate and publication checks; no NumPy, CUDA, or inference."""

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import idle_resources
import regenerate_when_idle as worker


def quiet():
    return dict(load_averages=[0.1, 0.2, 0.3], cpu_busy_percent=2.0,
                cpu_pressure_avg10=0.0, gpu=dict(utilization_percent=0.0, free_mib=10000),
                gpu_compute_pids=[])


class IdleChecks(unittest.TestCase):
    def test_idle_requires_every_resource(self):
        self.assertEqual(idle_resources.reasons(quiet()), [])
        for field in ("load_averages", "cpu_busy_percent", "cpu_pressure_avg10"):
            sample = quiet()
            sample[field] = [8, 8, 8] if field == "load_averages" else 90
            self.assertTrue(idle_resources.reasons(sample), field)
        sample = quiet()
        sample["gpu"]["free_mib"] = 1000
        self.assertTrue(idle_resources.reasons(sample))
        # Desktop graphics alone, with no compute process, does not block.
        sample = quiet()
        sample["gpu"]["utilization_percent"] = 40
        self.assertEqual(idle_resources.reasons(sample), [])

    def test_missing_gpu_and_foreign_compute_fail_closed(self):
        sample = quiet()
        sample["gpu_error"] = "driver unavailable"
        self.assertTrue(idle_resources.reasons(sample))
        sample = quiet()
        sample["gpu_compute_pids"] = [123]
        self.assertTrue(idle_resources.reasons(sample))

    def test_idle_streak_resets_and_empty_dense_is_not_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(output=Path(tmp), stable_samples=3, poll_seconds=60)
            job = worker.Job(args)
            samples = [dict(idle=x) for x in (True, False, True, True, True)]
            with patch.object(worker, "observe", side_effect=samples) as observe, patch.object(worker.time, "sleep"):
                job.wait_idle("render")
            self.assertEqual(observe.call_count, 5)
            (Path(tmp) / "dense.npz").write_bytes(b"x" * 2000)
            (Path(tmp) / "dense.json").write_text(json.dumps(dict(num_points=0, frame_ids=list(range(55)))))
            self.assertFalse(job.complete("dense"))

    def test_failed_build_restores_published_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            paper = base / "paper"
            images = paper / "images_tex"
            images.mkdir(parents=True)
            output = base / "output"
            args = SimpleNamespace(output=output, stable_samples=3, poll_seconds=60)
            job = worker.Job(args)
            staged = output / "rendered"
            staged.mkdir()
            labels = ["fig:example-sparse-map", "fig:example-dense-mapping", "fig:example-scene-from-views"]
            original = "title/abstract/teaser\n\\tableofcontents\n" + "\n".join(
                "\\begin{figure}\nold\n\\label{" + label + "}\n\\end{figure}" for label in labels)
            (paper / "document.tex").write_text(original)
            (paper / "document.pdf").write_bytes(b"original pdf")
            names = ["example_dense_mapping.png", "example_scene_from_views.png", "example_reference_rgb.png",
                     "example_reference_geometry.png"]
            manifest = {}
            for name in names:
                (staged / name).write_bytes(b"new image")
                manifest[name] = dict(sha256=hashlib.sha256(b"new image").hexdigest())
            sparse = {"example_sparse_map.png": dict(sha256="published Figure 3")}
            (staged / "example_figures.json").write_text(json.dumps({**sparse, **manifest}))
            (images / "example_figures.json").write_text(json.dumps(sparse))
            (images / "example_sparse_map.png").write_bytes(b"published Figure 3")
            (staged / "fresh_run_summary.json").write_text(json.dumps(dict(
                slam=dict(num_points=1, num_keyframes=1), dense=dict(num_points=1000),
                sfv=dict(metrics=dict(ate_rmse=0.1)))))
            (images / names[0]).write_bytes(b"original image")
            with patch.object(worker, "PAPER", paper), patch.object(job, "run_process", side_effect=RuntimeError("bad build")):
                with self.assertRaisesRegex(RuntimeError, "bad build"):
                    job.publish()
            self.assertEqual((paper / "document.tex").read_text(), original)
            self.assertEqual((paper / "document.pdf").read_bytes(), b"original pdf")
            self.assertEqual((images / names[0]).read_bytes(), b"original image")
            self.assertFalse((images / names[1]).exists())
            # A successful publication replaces the other two figures and leaves Figure 3 as it is.
            with patch.object(worker, "PAPER", paper), patch.object(job, "run_process"), \
                 patch.object(worker.subprocess, "check_output", return_value="Abstract 1077 1615"):
                (paper / "document.log").write_text("")
                job.publish()
            updated = (paper / "document.tex").read_text()
            figure3 = original.split("\\tableofcontents\n")[1].split("\\end{figure}")[0]
            self.assertIn(figure3, updated)
            self.assertEqual(updated.count("\nold\n"), 1)
            self.assertEqual((images / "example_sparse_map.png").read_bytes(), b"published Figure 3")
            # A manifest that describes another Figure 3 is refused.
            (images / "example_figures.json").write_text(json.dumps({"example_sparse_map.png": dict(sha256="other")}))
            with patch.object(worker, "PAPER", paper), self.assertRaisesRegex(RuntimeError, "published Figure 3"):
                job.publish()

    def test_figure3_is_published_before_other_reconstruction_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(output=Path(tmp), base_path=Path(tmp), stable_samples=3, poll_seconds=60,
                                   figure3=True, dense_and_sfv=True)
            job = worker.Job(args)
            events = []
            def process(stage, *args, **kwargs):
                events.append(stage)
                if stage == "dense":
                    raise RuntimeError("stop after checking priority")
            with patch.object(job, "complete", side_effect=lambda stage: stage == "slam"), \
                 patch.object(job, "run_process", side_effect=process), \
                 patch.object(job, "wait_idle"), \
                 patch.object(job, "publish_sparse", side_effect=lambda: events.append("published_figure3")):
                with self.assertRaisesRegex(RuntimeError, "checking priority"):
                    job.run()
            self.assertEqual(events, ["sparse", "published_figure3", "dense"])

    def test_default_run_publishes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(output=Path(tmp), base_path=Path(tmp), stable_samples=3, poll_seconds=60)
            job = worker.Job(args)
            with patch.object(job, "run_process") as process, patch.object(job, "publish_sparse") as sparse, \
                 patch.object(job, "publish") as others:
                job.run()
            process.assert_not_called(); sparse.assert_not_called(); others.assert_not_called()
            self.assertEqual(job.state["status"], "completed")

    def test_figure3_run_ends_after_figure3(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(output=Path(tmp), base_path=Path(tmp), stable_samples=3, poll_seconds=60,
                                   figure3=True)
            job = worker.Job(args)
            events = []
            with patch.object(job, "complete", side_effect=lambda stage: stage == "slam"), \
                 patch.object(job, "run_process", side_effect=lambda stage, *a, **k: events.append(stage)), \
                 patch.object(job, "wait_idle"), \
                 patch.object(job, "publish", side_effect=lambda: events.append("published_others")), \
                 patch.object(job, "publish_sparse", side_effect=lambda: events.append("published_figure3")):
                job.run()
            self.assertEqual(events, ["sparse", "published_figure3"])
            self.assertEqual(job.state["status"], "completed")

    def test_sparse_publication_preserves_other_figures_and_notation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            paper = base / "paper"
            images = paper / "images_tex"
            images.mkdir(parents=True)
            output = base / "output"
            job = worker.Job(SimpleNamespace(output=output, stable_samples=3, poll_seconds=60))
            staged = output / "sparse_rendered"
            staged.mkdir()
            image = b"fresh sparse image"
            (staged / "example_sparse_map.png").write_bytes(image)
            (staged / "example_figures.json").write_text(json.dumps({
                "example_sparse_map.png": dict(sha256=hashlib.sha256(image).hexdigest(), point_count=6201)}))
            (staged / "sparse_capture_summary.json").write_text(json.dumps(dict(num_points=6201, num_keyframes=68)))
            other = "\\begin{figure}\nOTHER FIGURE\n\\end{figure}\n"
            header = "TITLE/ABSTRACT/TEASER\nNOTATION\n"
            original = header + "\\begin{figure}\n\\caption{old KITTI screenshot}\n\\label{fig:example-sparse-map}\n\\end{figure}\n" + other
            (paper / "document.tex").write_text(original)
            (paper / "document.pdf").write_bytes(b"pdf")
            with patch.object(worker, "PAPER", paper), patch.object(job, "run_process"), \
                 patch.object(worker.subprocess, "check_output", return_value="1 image 1077 1615"):
                job.publish_sparse()
            updated = (paper / "document.tex").read_text()
            self.assertTrue(updated.startswith(header))
            self.assertTrue(updated.endswith(other))
            self.assertNotIn("old KITTI screenshot", updated)
            self.assertIn("6,201 landmarks and 68 keyframes", updated)
            self.assertEqual((images / "example_sparse_map.png").read_bytes(), image)


if __name__ == "__main__":
    unittest.main()
