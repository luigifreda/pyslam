"""
* This file is part of PYSLAM
*
* Copyright (C) 2016-present Luigi Freda <luigi dot freda at gmail dot com>
*
* PYSLAM is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* PYSLAM is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with PYSLAM. If not, see <http://www.gnu.org/licenses/>.

Evaluation of the scene_from_views methods over a set of datasets and frame sets.

The evaluation config (hjson: comments and trailing commas allowed, see configs/) lists the
datasets, the frame sets to take from each dataset, the methods, and the metric parameters. Each
(dataset, frame set, method) is one job, run in its own process by scene_from_views_evaluator.py
(so that each method starts with a free GPU and a crash or out-of-memory only fails its job). Each
job writes <output>/<dataset>/<frame set>/<method>/metrics.json, and create_report() gathers them
into report.csv, report.md, report.html and plots, and report_gpu.md/.csv, the GPU memory each
method needed against the number of views, and which runs did not fit on this GPU.
"""

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime

import hjson

from pyslam.evaluation.scene_from_views.scene_from_views_evaluator import select_frame_ids
from pyslam.utilities.logging import Printer

kScriptFolder = os.path.dirname(os.path.realpath(__file__))
kRootFolder = os.path.abspath(os.path.join(kScriptFolder, "../../.."))
kResultsFolder = os.path.join(kRootFolder, "results")
kEvaluationFolder = kScriptFolder

# Columns of the report, in this order (the ones a run does not produce are left out)
kReportColumns = [
    "dataset",
    "frame_set",
    "num_views",
    "method_label",
    "status",
    "num_views_estimated",
    "ate_rmse",
    "online_ate_rmse",
    "rot_err_median",
    "tdir_err_median",
    "RRA@15",
    "RTA@15",
    "AUC@30",
    "online_AUC@30",
    "accuracy_mean",
    "completeness_mean",
    "chamfer",
    "fscore@2cm",
    "fscore@5cm",
    "icp_chamfer",
    "icp_fscore@5cm",
    "reconstruction_time_s",
    "model_load_time_s",
    "gpu_peak_memory_gb",
    "gpu_process_peak_gb",
    "error",
]
# Metrics plotted against the number of views (lower is better for the first four)
kPlotMetrics = ["ate_rmse", "rot_err_median", "chamfer", "accuracy_mean", "AUC@30", "fscore@5cm"]


def _frame_set_label(frame_set):
    prefix = f"start{frame_set['start_frame_id']}_n{frame_set['num_frames']}"
    if frame_set.get("stride") is not None:
        return f"{prefix}_stride{frame_set['stride']}"
    return f"{prefix}_end{frame_set['end_frame_id']}"


def expand_frame_sets(frame_sets):
    """Each frame set is {start_frame_id, num_frames, stride} or {start_frame_id, num_frames,
    end_frame_id} (the frames spread evenly up to end_frame_id); num_frames (and start_frame_id)
    can be lists, which expand into one frame set per value."""
    expanded = []
    for fs in frame_sets:
        starts = (
            fs["start_frame_id"]
            if isinstance(fs["start_frame_id"], list)
            else [fs["start_frame_id"]]
        )
        nums = fs["num_frames"] if isinstance(fs["num_frames"], list) else [fs["num_frames"]]
        for start in starts:
            for num in nums:
                frame_set = {"start_frame_id": int(start), "num_frames": int(num)}
                if "end_frame_id" in fs:
                    frame_set["end_frame_id"] = int(fs["end_frame_id"])
                else:
                    frame_set["stride"] = int(fs["stride"])
                expanded.append(frame_set)
    return expanded


class SceneFromViewsEvaluationManager:
    def __init__(self, evaluation_config_path, output_path=None, just_create_report=False):
        if not os.path.exists(evaluation_config_path):
            raise FileNotFoundError(f"Config file {evaluation_config_path} does not exist")
        self.evaluation_config_path = evaluation_config_path
        with open(evaluation_config_path, "r") as f:
            self.json_data = hjson.load(f)
        if output_path is None:
            date_time = datetime.now().strftime("%Y_%m_%d-%H_%M_%S")
            output_path = os.path.join(
                kResultsFolder, "eval_scene_from_views_" + date_time, self.json_data["output_path"]
            )
        self.output_path = os.path.abspath(output_path)
        self.job_timeout_s = self.json_data.get("job_timeout_s", 3600)
        # RAM cap of a job (None: no cap): a job over it is killed alone (status oom_ram), instead
        # of the system's out-of-memory killer taking the other processes down with it
        self.job_max_ram_gb = self.json_data.get("job_max_ram_gb", None)
        self.skip_existing = self.json_data.get("skip_existing", True)
        if not just_create_report:
            os.makedirs(self.output_path, exist_ok=True)
            shutil.copy(evaluation_config_path, self.output_path)

    def create_jobs(self, method_filter=None):
        """One job per (dataset, frame set, method), see scene_from_views_evaluator.run_job()."""
        data = self.json_data
        common_dataset_settings = dict(data.get("dataset_settings", {}))
        jobs = []
        for dataset in data["datasets"]:
            dataset_settings = dict(common_dataset_settings)
            dataset_settings.update(
                {k: v for k, v in dataset.items() if k not in ("label", "frame_sets")}
            )
            dataset_label = dataset.get("label", dataset["name"])
            for frame_set in expand_frame_sets(
                dataset.get("frame_sets", data.get("frame_sets", []))
            ):
                frame_set_label = _frame_set_label(frame_set)
                for method in data["methods"]:
                    method_label = method.get("label", method["name"])
                    if (
                        method_filter
                        and method_label not in method_filter
                        and method["name"] not in method_filter
                    ):
                        continue
                    jobs.append(
                        {
                            "dataset": dataset_label,
                            "frame_set": frame_set_label,
                            "method": method["name"],
                            "method_label": method_label,
                            "mode": method.get("mode", "one_shot"),
                            "factory_kwargs": method.get("factory_kwargs", {}),
                            "reconstruct_kwargs": method.get("reconstruct_kwargs", {}),
                            "session_kwargs": method.get("session_kwargs", {}),
                            "views_per_update": method.get("views_per_update", 1),
                            "dataset_settings": dataset_settings,
                            "frame_ids": select_frame_ids(**frame_set),
                            "metrics": data.get("metrics", {}),
                            "output_dir": os.path.join(
                                self.output_path, dataset_label, frame_set_label, method_label
                            ),
                        }
                    )
        return jobs

    def run_evaluation(self, method_filter=None):
        jobs = self.create_jobs(method_filter)
        Printer.green(f"Running {len(jobs)} jobs, output: {self.output_path}")
        for k, job in enumerate(jobs):
            name = f"{job['dataset']} / {job['frame_set']} / {job['method_label']}"
            metrics_path = os.path.join(job["output_dir"], "metrics.json")
            if self.skip_existing and os.path.exists(metrics_path):
                with open(metrics_path, "r") as f:
                    if json.load(f).get("status") == "ok":
                        Printer.yellow(f"[{k + 1}/{len(jobs)}] {name}: already done, skipping")
                        continue
            os.makedirs(job["output_dir"], exist_ok=True)
            job_path = os.path.join(job["output_dir"], "job.json")
            with open(job_path, "w", encoding="utf-8") as f:
                json.dump(job, f, indent=4)
            log_path = os.path.join(job["output_dir"], "log.txt")
            Printer.blue(f"[{k + 1}/{len(jobs)}] {name} (log: {log_path})")
            command = self._ram_cap_prefix() + [
                sys.executable,
                "-O",
                "-m",
                "pyslam.evaluation.scene_from_views.scene_from_views_evaluator",
                "--job",
                job_path,
            ]
            env = dict(os.environ)
            env.setdefault(
                "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"
            )  # less fragmentation
            with open(log_path, "w") as log:
                try:
                    process = subprocess.run(
                        command,
                        cwd=kRootFolder,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=self.job_timeout_s,
                    )
                    returncode = process.returncode
                except subprocess.TimeoutExpired:
                    returncode = None
            status = self._read_status(metrics_path)
            if returncode is None:
                status = "timeout"
                self._write_status(
                    job, metrics_path, status, f"timeout after {self.job_timeout_s} s"
                )
            elif status is None and self.job_max_ram_gb and returncode in (-9, 137):
                status = "oom_ram"  # killed by the RAM cap (SIGKILL)
                self._write_status(
                    job,
                    metrics_path,
                    status,
                    f"killed: needs more than the RAM cap of {self.job_max_ram_gb} GiB",
                )
            elif status is None:  # the process died before writing its metrics (e.g. a segfault)
                status = "crashed"
                self._write_status(job, metrics_path, status, f"exit code {returncode}")
            (Printer.green if status == "ok" else Printer.red)(f"\t status: {status}")

    def _ram_cap_prefix(self):
        """The command prefix that runs a job in its own systemd scope with the RAM cap."""
        if not self.job_max_ram_gb:
            return []
        if shutil.which("systemd-run") is None:
            Printer.orange("systemd-run not found: the jobs run without the RAM cap")
            return []
        return [
            "systemd-run",
            "--user",
            "--scope",
            "--quiet",
            "-p",
            f"MemoryMax={self.job_max_ram_gb}G",
            "-p",
            "MemorySwapMax=0",
        ]

    @staticmethod
    def _read_status(metrics_path):
        if not os.path.exists(metrics_path):
            return None
        with open(metrics_path, "r") as f:
            return json.load(f).get("status")

    @staticmethod
    def _write_status(job, metrics_path, status, error):
        record = {
            k: job.get(k)
            for k in ("dataset", "frame_set", "method", "method_label", "mode", "frame_ids")
        }
        record.update({"num_views": len(job["frame_ids"]), "status": status, "error": error})
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=4)

    # -- report ---------------------------------------------------------------

    def collect_metrics(self):
        import pandas as pd

        records = []
        for root, _, files in os.walk(self.output_path):
            if "metrics.json" in files:
                with open(os.path.join(root, "metrics.json"), "r") as f:
                    record = json.load(f)
                record.setdefault("num_views", len(record.get("frame_ids") or []))
                records.append(record)
        if not records:
            return pd.DataFrame()
        df = pd.DataFrame(records)
        df = df.sort_values(["dataset", "frame_set", "num_views", "method_label"], kind="stable")
        return df

    def create_report(self, open_browser=False):
        from pyslam.utilities.evaluation_html import csv_list_to_html

        df = self.collect_metrics()
        if df.empty:
            Printer.red(f"No metrics found in {self.output_path}")
            return None
        df.to_csv(os.path.join(self.output_path, "report_full.csv"), index=False)
        columns = [c for c in kReportColumns if c in df.columns]
        table = df[columns].copy()
        if "error" in table.columns:  # the full messages are in report_full.csv
            table["error"] = table["error"].map(
                lambda e: e[:97] + "..." if isinstance(e, str) and len(e) > 100 else e
            )
        csv_path = os.path.join(self.output_path, "report.csv")
        table.to_csv(csv_path, index=False, float_format="%.4f")
        with open(os.path.join(self.output_path, "report.md"), "w", encoding="utf-8") as f:
            f.write(table.to_markdown(index=False, floatfmt=".4f"))
            f.write("\n")
        csv_list_to_html(
            [csv_path],
            os.path.join(self.output_path, "report.html"),
            title="Scene from Views Evaluation Report",
            open_browser=open_browser,
        )
        self.create_plots(df)
        self.create_gpu_report(df)
        Printer.green(f"Report saved in {self.output_path}")
        return table

    def create_gpu_report(self, df):
        """
        report_gpu.csv/.md and plots/gpu_memory.png: for each method and number of views (over all
        the datasets and frame sets), the peak device memory of the process (NVML: CUDA context
        included), the reconstruction time, and the status. For the runs that ran out of memory the
        table gives the memory that was free on the GPU when they started (oom_with_free_gb): the
        budget they failed with, not a lower bound of the memory they need, since an allocation can
        also fail because of fragmentation. The *_gb values are in GiB (2**30 bytes).
        """
        import pandas as pd

        if "gpu_process_peak_gb" not in df.columns:
            return None
        rows = []
        for (method, num_views), group in df.groupby(["method_label", "num_views"]):
            ok = group[group["status"] == "ok"]
            oom = group[group["status"] == "oom"]
            row = {
                "method_label": method,
                "num_views": int(num_views),
                "runs": len(group),
                "ok": len(ok),
                "oom": len(oom),
                "oom_ram": int((group["status"] == "oom_ram").sum()),
                "other_failures": len(group)
                - len(ok)
                - len(oom)
                - int((group["status"] == "oom_ram").sum()),
                "gpu_model_memory_gb": group.get(
                    "gpu_model_memory_gb", pd.Series(dtype=float)
                ).max(),
                "gpu_process_peak_gb": ok["gpu_process_peak_gb"].max() if len(ok) else None,
                "gpu_peak_reserved_gb": (
                    ok["gpu_peak_reserved_gb"].max()
                    if len(ok) and "gpu_peak_reserved_gb" in ok
                    else None
                ),
                "oom_with_free_gb": (
                    oom["gpu_free_memory_at_start_gb"].min()
                    if len(oom) and "gpu_free_memory_at_start_gb" in oom
                    else None
                ),
                "reconstruction_time_s": ok["reconstruction_time_s"].median() if len(ok) else None,
            }
            if row["oom"]:
                row["fits"] = "no (out of memory)"
            elif row["oom_ram"]:
                row["fits"] = "no (out of system RAM)"
            elif row["other_failures"]:
                row["fits"] = "failed" if not row["ok"] else "partly failed"
            else:
                row["fits"] = "yes"
            rows.append(row)
        gpu = pd.DataFrame(rows).sort_values(["method_label", "num_views"])
        gpu.to_csv(
            os.path.join(self.output_path, "report_gpu.csv"), index=False, float_format="%.3f"
        )

        # the largest number of views each method ran with, on every dataset and frame set
        fits = gpu[gpu["fits"] == "yes"].groupby("method_label")["num_views"].max()
        header = self._gpu_header(df)
        with open(os.path.join(self.output_path, "report_gpu.md"), "w", encoding="utf-8") as f:
            f.write(header + "\n\n")
            f.write(gpu.to_markdown(index=False, floatfmt=".2f"))
            f.write("\n\nLargest number of views that ran on this GPU:\n\n")
            f.write(fits.rename("max_num_views").to_frame().to_markdown(floatfmt=".0f"))
            f.write("\n")
        self._plot_gpu_memory(df, header)
        return gpu

    @staticmethod
    def _gpu_header(df):
        def first(column):
            values = df[column].dropna() if column in df.columns else []
            return values.iloc[0] if len(values) else None

        def median(column):
            values = df[column].dropna() if column in df.columns else []
            return float(values.median()) if len(values) else float("nan")

        return (
            f"GPU: {first('gpu_name')} (compute capability {first('gpu_compute_capability')}), "
            f"{median('gpu_total_memory_gb'):.2f} GiB, of which {median('gpu_free_memory_at_start_gb'):.2f} GiB "
            f"free at the start of a run (median); torch {first('torch_version')}, "
            f"CUDA {first('cuda_version')}"
        )

    def _plot_gpu_memory(self, df, header):
        """Peak process memory against the number of views, one line per method; the runs out
        of memory are crosses at the memory that was free when they started."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        import textwrap

        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        cmap = plt.get_cmap("tab20")
        markers = "osD^vP*Xh<>"
        for k, (method, group) in enumerate(df.groupby("method_label")):
            color, marker = cmap(k % 20), markers[k % len(markers)]
            ok = group[group["status"] == "ok"].groupby("num_views")["gpu_process_peak_gb"].max()
            if len(ok):
                ax.plot(ok.index, ok.values, marker=marker, color=color, label=method)
            oom = group[group["status"] == "oom"]
            if len(oom) and "gpu_free_memory_at_start_gb" in oom:
                bound = oom.groupby("num_views")["gpu_free_memory_at_start_gb"].min()
                ax.scatter(
                    bound.index,
                    bound.values,
                    marker="x",
                    s=60,
                    color=color,
                    label=None if len(ok) else method,
                )
        if (
            "gpu_free_memory_at_start_gb" in df.columns
            and df["gpu_free_memory_at_start_gb"].notna().any()
        ):
            ax.axhline(
                df["gpu_free_memory_at_start_gb"].median(),
                color="gray",
                ls="--",
                lw=1,
                label="free at start (x: out of memory)",
            )
        if "gpu_total_memory_gb" in df.columns and df["gpu_total_memory_gb"].notna().any():
            ax.axhline(
                df["gpu_total_memory_gb"].median(), color="black", ls=":", lw=1, label="GPU memory"
            )
        ax.set_xlabel("number of views")
        ax.set_ylabel("peak GPU memory of the process [GiB]")
        ax.set_title("\n".join(textwrap.wrap(header, 110)), fontsize=7)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
        fig.tight_layout()
        plot_dir = os.path.join(self.output_path, "plots")
        os.makedirs(plot_dir, exist_ok=True)
        fig.savefig(os.path.join(plot_dir, "gpu_memory.png"), dpi=120)
        fig.savefig(os.path.join(plot_dir, "gpu_memory.pdf"))
        plt.close(fig)

    def create_plots(self, df):
        """For each dataset and frame-set family (same start and stride), each metric against
        the number of views, one line per method."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ok = df[df["status"] == "ok"].copy()
        if ok.empty:
            return
        ok["family"] = ok["frame_set"].str.replace(r"_n\d+_", "_", regex=True)
        metrics = [m for m in kPlotMetrics if m in ok.columns]
        plot_dir = os.path.join(self.output_path, "plots")
        os.makedirs(plot_dir, exist_ok=True)
        for (dataset, family), group in ok.groupby(["dataset", "family"]):
            fig, axes = plt.subplots(
                1, len(metrics), figsize=(4.2 * len(metrics), 3.6), squeeze=False
            )
            for ax, metric in zip(axes[0], metrics):
                for method, rows in group.groupby("method_label"):
                    rows = rows.sort_values("num_views")
                    ax.plot(rows["num_views"], rows[metric], marker="o", label=method)
                ax.set_title(metric)
                ax.set_xlabel("number of views")
                ax.grid(alpha=0.3)
            axes[0][0].legend(fontsize=7)
            fig.suptitle(f"{dataset} ({family})")
            fig.tight_layout()
            fig.savefig(os.path.join(plot_dir, f"{dataset}_{family}.png"), dpi=100)
            plt.close(fig)
