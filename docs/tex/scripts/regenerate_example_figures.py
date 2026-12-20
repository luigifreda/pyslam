"""Capture current reconstructions and render reproducible paper figures.

Run with the pySLAM Python environment from any directory. No display is needed.
Stages are separate so a render never needs to repeat SLAM or network inference.
"""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "docs/tex"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarking/camera"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYSLAM_USE_CPP", "0")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def provenance(args):
    import cv2
    return dict(sequence="rgbd_dataset_freiburg1_desk", base_path=str(args.base_path),
                settings="settings/TUM1.yaml", seed=0,
                device=args.device if args.stage == "sfv" else "cpu",
                created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                worktree_diff=subprocess.check_output(["git", "diff", "--stat"], cwd=ROOT, text=True),
                python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def frames(args):
    from pyslam.evaluation.scene_from_views import scene_from_views_evaluator as E
    cfg = E.make_dataset_config(dict(type="tum", sensor_type="rgbd", base_path=str(args.base_path),
        name="rgbd_dataset_freiburg1_desk", settings="settings/TUM1.yaml",
        associations="associations.txt", groundtruth_file="auto"))
    ids = E.select_frame_ids(30, 16, end_frame_id=300)
    return E.load_evaluation_frames(cfg, ids), cfg


def capture_slam(args):
    import cv2
    from pyslam.config import Config
    from pyslam.config_parameters import Parameters
    from pyslam.io.dataset_factory import dataset_factory
    from pyslam.local_features.feature_tracker_configs import FeatureTrackerConfigs
    from pyslam.slam.slam import Slam
    from replay_sequence import load_config, make_camera

    opts = SimpleNamespace(pyslam_root=ROOT, dataset="TUM_DATASET", base_path=args.base_path,
        name="rgbd_dataset_freiburg1_desk", start=0, sensor_type="rgbd", settings="settings/TUM1.yaml",
        set=[], output=args.output / "slam.json", local_mapping="synchronous", loop_closure=False)
    cfg = load_config(opts, Config)
    ds = dataset_factory(cfg)
    tracker = copy.deepcopy(FeatureTrackerConfigs.ORB2)
    tracker.update(num_features=cfg.num_features_to_extract, deterministic=True)
    slam = Slam(make_camera(cfg), tracker, loop_detector_config=None,
                sensor_type=ds.sensorType(), environment_type=ds.environmentType(), config=cfg, headless=True)
    states = {}
    started = time.perf_counter()
    try:
        for i in range(301):
            image = ds.getImageColor(i)
            stamp = ds.getTimestamp()
            depth = ds.getDepth(i)
            if image is None or depth is None:
                raise RuntimeError(f"Missing frame {i}")
            slam.track(image, None, depth, i, stamp)
            state = slam.tracking.state.name
            states[state] = states.get(state, 0) + 1
            if i % 50 == 0:
                print("SLAM", i, states, flush=True)
        poses, stamps, ids = slam.get_final_trajectory()
        good = [p for p in slam.map.get_points() if not p.is_bad()]
        points = np.array([p.pt() for p in good], dtype=float)
        keyframes = sorted(slam.map.get_keyframes(), key=lambda k: k.id)
        np.savez_compressed(args.output / "slam.npz", points=points,
            poses=np.asarray(poses), timestamps=stamps, frame_ids=ids,
            keyframe_poses=np.array([k.Twc() for k in keyframes]))
        meta = provenance(args)
        meta.update(method="ORB2 RGB-D SLAM", orchestrator="python",
            core="cpp" if Parameters.USE_CPP_CORE else "python",
            loop_closure=False, local_mapping="synchronous", processed_frames=301,
            frame_range=[0, 300], num_points=len(points), num_keyframes=len(keyframes), states=states,
            elapsed_s=time.perf_counter()-started, tracker={k:str(v) for k,v in tracker.items()})
        write_json(args.output / "slam.json", meta)
        if len(points) < 100:
            raise RuntimeError("Not enough reconstructed map points")
    finally:
        slam.quit()
        ds.close()


def capture_sfv(args):
    import torch
    from evo.tools.settings import SETTINGS
    SETTINGS.plot_backend = "Agg"
    from pyslam.scene_from_views import SceneFromViewsType, scene_from_views_factory
    from pyslam.evaluation.scene_from_views import scene_from_views_evaluator as E

    torch.set_num_threads(2)
    torch.manual_seed(0)
    fr, _ = frames(args)
    started = time.perf_counter()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: refusing a silent CPU inference fallback")
    model = scene_from_views_factory(scene_from_views_type=SceneFromViewsType.SOLV3R, device=args.device)
    with torch.inference_mode():
        result = model.reconstruct(fr.images)
    poses = np.asarray(result.camera_poses)
    metrics, T = E._pose_metrics(poses, fr.gt_poses, None, "final", False)
    cloud = result.global_point_cloud
    np.savez_compressed(args.output / "sfv.npz", points=np.asarray(cloud.vertices),
        colors=np.asarray(cloud.colors)[:, :3] / 255., poses=poses, alignment=T,
        frame_ids=fr.frame_ids, gt_poses=fr.gt_poses, intrinsics=np.asarray(result.intrinsics),
        depth=np.asarray(result.depth_predictions), gt_points=fr.gt_points,
        reference_rgb=fr.images[0][..., ::-1])
    meta = provenance(args)
    checkpoint = Path(model.model.source)
    meta.update(method="SOLV3R", calls=model.calls, long_side=model.long_side,
        conf_percentile=model.conf_thres, frame_ids=fr.frame_ids, num_views=len(fr.images),
        torch=torch.__version__, precision=("fp32 weights, bf16 autocast (CUDA)"
            if args.device == "cuda" else "fp32 (CPU; no autocast)"),
        checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        elapsed_s=time.perf_counter()-started, metrics=metrics)
    write_json(args.output / "sfv.json", meta)
    print("SFV complete", meta["elapsed_s"], "ATE", metrics["ate_rmse"], flush=True)


def fuse_depth(args):
    """Fuse measured RGB-D at estimated SLAM poses, without using GT for integration."""
    import cv2
    import open3d as o3d
    from pyslam.config import Config
    from pyslam.io.dataset_factory import dataset_factory
    from replay_sequence import load_config, make_camera
    opts = SimpleNamespace(pyslam_root=ROOT, dataset="TUM_DATASET", base_path=args.base_path,
        name="rgbd_dataset_freiburg1_desk", start=0, sensor_type="rgbd", settings="settings/TUM1.yaml",
        set=[], output=args.output / "dense.json", local_mapping="synchronous", loop_closure=False)
    cfg = load_config(opts, Config)
    camera = make_camera(cfg)
    ds = dataset_factory(cfg)
    from pyslam.dense.tsdf_volume import TsdfVolume
    K = camera.K
    intr = o3d.camera.PinholeCameraIntrinsic(640, 480, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    maps = cv2.initUndistortRectifyMap(camera.K, camera.D, None, camera.K, (640,480), cv2.CV_32FC1)
    # The volume of pySLAM's TSDF integrator (tensor VoxelBlockGrid, see TsdfVolume).
    volume = TsdfVolume(voxel_length=0.01, sdf_trunc=0.04)
    raw = np.load(args.output / "slam.npz")
    integrated = []
    try:
        for pose, i in zip(raw["poses"], raw["frame_ids"]):
            i = int(i)
            if i < 30 or i > 300 or i % 5:
                continue
            color = cv2.remap(ds.getImageColor(i), *maps, cv2.INTER_LINEAR)
            depth = cv2.remap(ds.getDepth(i), *maps, cv2.INTER_NEAREST)
            # Use explicit float32 metres so the unit conversion can be validated.
            depth_m = np.ascontiguousarray(depth, dtype=np.float32) * float(camera.depth_factor)
            valid = np.isfinite(depth_m) & (depth_m >= 0.1) & (depth_m < 4.0)
            if np.count_nonzero(valid) < 1000:
                raise RuntimeError(f"Frame {i}: invalid depth units/range: "
                                   f"dtype={depth.dtype}, max={depth.max()}, factor={camera.depth_factor}")
            depth_m[~valid] = 0
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(np.ascontiguousarray(color[..., ::-1])), o3d.geometry.Image(depth_m),
                depth_scale=1.0, depth_trunc=4.0, convert_rgb_to_intensity=False)
            volume.integrate(rgbd, intr, np.linalg.inv(pose))
            integrated.append(i)
    finally:
        ds.close()
    mesh = volume.extract_triangle_mesh()
    pc = o3d.geometry.PointCloud()
    pc.points = mesh.vertices
    pc.colors = mesh.vertex_colors
    points, colors = np.asarray(pc.points), np.asarray(pc.colors)
    if (len(points) < 1000 or colors.shape != points.shape
            or not np.isfinite(points).all() or not np.isfinite(colors).all()
            or colors.min() < 0 or colors.max() > 1):
        raise RuntimeError("TSDF surface is empty or invalid; no figure will be published")
    o3d.io.write_point_cloud(str(args.output / "dense.ply"), pc)
    np.savez_compressed(args.output / "dense.npz", points=np.asarray(pc.points), colors=np.asarray(pc.colors))
    meta = provenance(args)
    meta.update(method="pySLAM TsdfVolume (Open3D tensor VoxelBlockGrid)",
                surface_extraction="triangle mesh vertices, positive integration weight",
                open3d_version=o3d.__version__, poses="current ORB2 RGB-D SLAM, not GT",
                frame_ids=integrated, voxel_length_m=0.01, sdf_trunc_m=0.04, max_depth_m=4., num_points=len(pc.points))
    write_json(args.output / "dense.json", meta)
    print("TSDF complete",len(integrated),len(pc.points),flush=True)


def extract_gif_candidates(args):
    """Existing demonstration frames, explicitly separate from measured captures."""
    from PIL import Image, ImageDraw
    source = ROOT / "images/pyslam.gif"
    output = args.output / "gif_candidates"
    output.mkdir(exist_ok=True)
    frames_to_save = [0, 10, 20, 30, 40, 50, 60, 79]
    sheet = Image.new("RGB", (2*924, 4*(396+28)), "white")
    draw = ImageDraw.Draw(sheet)
    with Image.open(source) as gif:
        for position, frame_id in enumerate(frames_to_save):
            gif.seek(frame_id)
            frame = gif.convert("RGB")
            name = f"pyslam_demo_frame_{frame_id:03d}.png"
            frame.save(output / name)
            x, y = (position % 2)*924, (position // 2)*(396+28)
            sheet.paste(frame, (x, y+28))
            draw.text((x+10, y+7), f"Existing repository demo / GIF frame {frame_id}", fill="#18334c")
        sheet.save(output / "contact_sheet.png")
    write_json(output / "provenance.json", dict(source="images/pyslam.gif",
        sha256=hashlib.sha256(source.read_bytes()).hexdigest(), frame_ids=frames_to_save,
        role="Existing demonstration; no archived configuration; separate from current experiments"))


def render_sparse(args):
    """Figure 3 from the completed SLAM capture; independent of dense/model output."""
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw = np.load(args.output / "slam.npz")
    meta = json.loads((args.output / "slam.json").read_text())
    points, poses, keyframes = raw["points"], raw["poses"], raw["keyframe_poses"]
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 100:
        raise RuntimeError("Invalid sparse capture")
    if not all(np.isfinite(x).all() for x in (points, poses, keyframes)):
        raise RuntimeError("Nonfinite sparse capture")
    if len(points) != meta["num_points"] or len(keyframes) != meta["num_keyframes"]:
        raise RuntimeError("Sparse capture disagrees with its metadata")
    sequence = args.base_path / meta["sequence"]
    rows = [line.split() for line in (sequence / "associations.txt").read_text().splitlines()
            if line.strip() and not line.startswith("#")]
    reference_id = 150
    image_path = sequence / rows[reference_id][1]
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Missing reference image: {image_path}")
    staged = args.output / "sparse_rendered"
    staged.mkdir(exist_ok=True)
    extract_gif_candidates(args)
    from pangolin_paper_renderer import PaperViewer3D
    viewer = PaperViewer3D()
    drawn = keyframes[::max(1, int(np.ceil(len(keyframes) / 12)))]
    capture, display = viewer.render(points, poses=poses, keyframes=drawn)
    from PIL import Image
    Image.fromarray(capture).save(staged / "sparse_pangolin_view.png")
    # Viewer3D renders geometry; Matplotlib arranges the image and labels. The framebuffer is
    # cropped to the drawn pixels plus a margin: empty background only, every point stays.
    from matplotlib.lines import Line2D
    ink = np.nonzero(np.any(capture < 250, axis=2))
    margin = 24
    y0, y1 = max(0, ink[0].min() - margin), min(capture.shape[0], ink[0].max() + 1 + margin)
    x0, x1 = max(0, ink[1].min() - margin), min(capture.shape[1], ink[1].max() + 1 + margin)
    view = capture[y0:y1, x0:x1]
    display = dict(display, crop_px=[int(x0), int(y0), int(x1), int(y1)])
    ratios = (image.shape[1] / image.shape[0], view.shape[1] / view.shape[0])
    fig, axes = plt.subplots(1, 2, figsize=(11, 11 / sum(ratios) + 0.9),
                             gridspec_kw=dict(width_ratios=ratios, wspace=0.03))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.92, bottom=0.09)
    axes[0].imshow(image[..., ::-1])
    axes[0].set_title(f"(a) RGB input, frame {reference_id}", fontsize=12, loc="left")
    axes[1].imshow(view)
    axes[1].set_title(f"(b) Sparse map, {len(points):,} landmarks", fontsize=12, loc="left")
    for ax in axes:
        ax.axis("off")
    handles = [Line2D([], [], marker="o", ls="", color="#24568a", ms=5, label="Landmarks"),
               Line2D([], [], color="#e6570f", lw=2.5, label="Camera path"),
               Line2D([], [], marker="^", ls="", mfc="none", color="#0a8578", ms=8, label="Keyframes")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=11,
               bbox_to_anchor=(0.5, 0.0))
    name = "example_sparse_map.png"
    fig.savefig(staged / name, dpi=240)
    plt.close(fig)
    manifest = json.loads((PAPER / "images_tex/example_figures.json").read_text())
    manifest[name] = dict(
        role="fresh sparse-map figure", source=str(args.output.relative_to(ROOT)),
        sha256=hashlib.sha256((staged / name).read_bytes()).hexdigest(),
        raw_sha256=hashlib.sha256((args.output / "slam.npz").read_bytes()).hexdigest(),
        reference_frame_id=reference_id, reference_image=str(image_path),
        reference_image_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
        point_count=len(points), keyframe_count=len(keyframes), displayed_points=len(points),
        displayed_frustums=len(drawn), frame="native SLAM world frame; no GT alignment or crop",
        display=display,
        capture_metadata="sparse_capture_summary.json")
    write_json(staged / "example_figures.json", manifest)
    write_json(staged / "sparse_capture_summary.json", meta)
    print("Sparse figure staged: " + json.dumps(manifest[name]), flush=True)


def render(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from evo.tools.settings import SETTINGS
    SETTINGS.plot_backend = "Agg"
    # pyslam.config puts the compiled modules (cpp/lib: sim3solver, ...) on sys.path.
    from pyslam.config import Config
    from pyslam.utilities.evaluation import evaluate_evo
    from pyslam.utilities.geom_trajectory import find_poses_associations
    from pyslam.io.ground_truth import groundtruth_factory
    from pyslam.utilities.evaluation_pointcloud import transform_points
    from replay_sequence import load_config

    sfv = np.load(args.output / "sfv.npz")
    slam = np.load(args.output / "slam.npz")
    dense = np.load(args.output / "dense.npz")
    opts = SimpleNamespace(pyslam_root=ROOT, dataset="TUM_DATASET", base_path=args.base_path,
        name="rgbd_dataset_freiburg1_desk", start=0, sensor_type="rgbd", settings="settings/TUM1.yaml",
        set=[], output=args.output / "render.json", local_mapping="synchronous", loop_closure=False)
    cfg = load_config(opts, Config)
    gt = groundtruth_factory(cfg.dataset_settings, cam_settings=cfg.cam_settings)
    _, gt_poses, gt_timestamps = gt.getFull6dTrajectory()
    _, est, ref = find_poses_associations(slam["timestamps"], slam["poses"], gt_timestamps,
        gt_poses, max_align_dt=0.1, verbose=False)
    stats, T_slam = evaluate_evo(list(est), list(ref), False, None, "final", save_metrics=False, save_plot=False)
    # A common GT coordinate frame and explicit common bounding-box crop.
    ground = sfv["gt_points"]
    lo, hi = ground.min(axis=0)-0.1, ground.max(axis=0)+0.1
    centre, width = (lo+hi)/2, float((hi-lo).max())
    # Stage every asset; publication happens only after the whole bundle validates.
    output = args.output / "rendered"
    output.mkdir(exist_ok=True)
    sfv_meta = json.loads((args.output / "sfv.json").read_text())
    report = {"slam_ate_rmse_m":stats["rmse"], "render":dict(engine="pySLAM Viewer3D / Pangolin",
        crop_margin_m=0.1, common_bounds=[lo.tolist(), hi.tolist()], max_points=120000,
        note="Common GT frame and bounding box; no ICP. Frames 30--300.")}
    report["raw_artifacts_sha256"] = {
        name: hashlib.sha256((args.output / name).read_bytes()).hexdigest()
        for name in ("slam.npz", "dense.npz", "sfv.npz")
    }

    from pangolin_paper_renderer import PaperViewer3D
    viewer = PaperViewer3D()

    def cloud_plot(points, colors, poses, filename, title):
        valid = np.isfinite(points).all(axis=1) & np.all(points>=lo,axis=1) & np.all(points<=hi,axis=1)
        keep = np.flatnonzero(valid)
        before = len(points)
        if len(keep)>120000:
            keep=np.sort(np.random.default_rng(0).choice(keep,120000,replace=False))
        points=points[keep]
        if len(points)==0:
            raise RuntimeError("Empty rendered cloud")
        capture, display = viewer.render(points, colors=np.asarray(colors)[keep] if colors is not None else None,
                                         poses=poses, bounds=(lo,hi))
        captures[filename] = (capture, title)
        report[filename]=dict(raw_points=before,inside_bounds=int(valid.sum()),displayed_points=len(points),display=display)

    def save_cropped(margin=24):
        # Same viewpoint and bounds for all three views: crop them with one box (the union of
        # their drawn pixels plus a margin), which removes only empty background.
        box = None
        for capture, _ in captures.values():
            ys, xs = np.nonzero(np.any(capture < 250, axis=2))
            b = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
            box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
        h, w = next(iter(captures.values()))[0].shape[:2]
        x0, y0 = max(0, box[0] - margin), max(0, box[1] - margin)
        x1, y1 = min(w, box[2] + margin), min(h, box[3] + margin)
        for filename, (capture, title) in captures.items():
            view = capture[y0:y1, x0:x1]
            width = 7.2
            fig = plt.figure(figsize=(width, width * view.shape[0] / view.shape[1] + 0.35))
            ax = fig.add_axes((0, 0, 1, 1 - 0.35 / fig.get_figheight()))
            ax.imshow(view); ax.axis("off")
            fig.text(0.01, 1 - 0.06 / fig.get_figheight(), title, fontsize=11, va="top")
            fig.savefig(output/filename, dpi=240); plt.close(fig)
            report[filename]["display"]["crop_px"] = [int(x0), int(y0), int(x1), int(y1)]

    captures = {}

    slam_poses=slam["poses"].copy()
    slam_poses[:,:3,3]=transform_points(T_slam,slam_poses[:,:3,3])
    cloud_plot(transform_points(T_slam,dense["points"]),dense["colors"],slam_poses,
        "example_dense_mapping.png","Measured RGB-D fused at estimated SLAM poses")
    sfv_poses=sfv["poses"].copy()
    sfv_poses[:,:3,3]=transform_points(sfv["alignment"],sfv_poses[:,:3,3])
    # The scene wrapper's geometry carries the package's BGR colours.
    cloud_plot(transform_points(sfv["alignment"],sfv["points"]),sfv["colors"][:, ::-1],sfv_poses,
        "example_scene_from_views.png",f"SOLV3R: 16 RGB views, {sfv_meta['device']}")
    # Explicit reference image and GT cloud make the reconstruction context visible.
    fig,ax=plt.subplots(figsize=(6.4,4.8));ax.imshow(sfv["reference_rgb"]);ax.axis("off")
    fig.tight_layout(pad=0);fig.savefig(output/"example_reference_rgb.png",dpi=160);plt.close(fig)
    cloud_plot(ground,np.full_like(ground,.55),sfv["gt_poses"],"example_reference_geometry.png",
               "Reference geometry from measured RGB-D and GT poses")
    save_cropped()
    write_json(args.output/"render.json",report)
    manifest={}
    for name in ["example_dense_mapping.png","example_scene_from_views.png",
                 "example_reference_rgb.png","example_reference_geometry.png"]:
        manifest[name]=dict(source=str(args.output.relative_to(ROOT)),
            sha256=hashlib.sha256((output/name).read_bytes()).hexdigest(), role="fresh reconstruction illustration",
            render_report="render.json",metadata=["slam.json","dense.json","sfv.json"],
            capture_summary="fresh_run_summary.json")
    # Keep the entries of the figures published elsewhere: Figure 3 (render_sparse) and the GPU trajectories.
    old=json.loads((PAPER/"images_tex/example_figures.json").read_text())
    manifest.update({k:v for k,v in old.items() if k=="example_sparse_map.png" or k.startswith("sfv_office64_")})
    write_json(output/"example_figures.json",manifest)
    summary = {name: json.loads((args.output / (name + ".json")).read_text())
               for name in ("slam", "dense", "sfv")}
    summary["render"] = report
    native = ROOT / "cpp/core/slam/lib/cpp_core.cpython-312-x86_64-linux-gnu.so"
    if native.exists():
        summary["native_core_sha256"] = hashlib.sha256(native.read_bytes()).hexdigest()
    write_json(output / "fresh_run_summary.json", summary)
    print("RENDER",json.dumps(report),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["slam","sfv","dense","render","sparse"])
    parser.add_argument("--base-path",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=ROOT/"results/paper_figures_2026_12_20")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args=parser.parse_args()
    from idle_resources import observe
    resources = observe()
    print("Resource preflight: " + json.dumps(resources), flush=True)
    if not resources["idle"]:
        raise SystemExit(75)
    global np
    import numpy as np
    args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=True)
    import cv2
    cv2.setNumThreads(1);cv2.setRNGSeed(0);np.random.seed(0);random.seed(0)
    {"slam":capture_slam,"sfv":capture_sfv,"dense":fuse_depth,"render":render,
     "sparse":render_sparse}[args.stage](args)
    if args.stage in ("sparse", "render"):
        # The headless Pangolin/EGL context can crash during interpreter teardown, after
        # every output has been written: leave without running that teardown.
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(0)


if __name__=="__main__":
    main()
