"""Deterministic paper captures using Viewer3D's actual Pangolin/OpenGL context.

Import/instantiate only inside an idle-gated rendering stage. No SLAM or inference.
"""
from pathlib import Path
import os
import hashlib
import numpy as np


class PaperViewer3D:
    def __init__(self, width=1600, height=1100):
        # EGL pbuffer: no desktop window, screenshot tools, or persistent event loop.
        os.environ.setdefault("PANGOLIN_WINDOW_URI", "headless://")
        import pyslam.viz.viewer3D as module
        import pypangolin as pangolin
        import glutils
        import OpenGL.GL as gl
        module.pangolin, module.glutils, module.gl = pangolin, glutils, gl
        self.pangolin, self.glutils, self.gl = pangolin, glutils, gl
        self.width, self.height = width, height
        # Reuse the production viewer's context, render state, and native drawers,
        # without spawning its live SLAM/trajectory-alignment workers.
        self.viewer = module.Viewer3D.__new__(module.Viewer3D)
        self.viewer.scale = 0.1
        self.viewer.viewer_init(width, height)
        self.viewer.panel.Show(False)
        self.viewer.dcam.SetBounds(0., 1., 0., 1., -width / height)
        self.info = dict(engine="pySLAM Viewer3D / Pangolin / glutils",
                         backend=os.environ["PANGOLIN_WINDOW_URI"],
                         renderer=gl.glGetString(gl.GL_RENDERER).decode(),
                         opengl=gl.glGetString(gl.GL_VERSION).decode(),
                         pixels=[width, height], ui=False,
                         viewer3d_sha256=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest())

    def render(self, points, colors=None, poses=None, keyframes=None, bounds=None,
               direction=(-0.9, -0.65, -1.3), frustum_depth=0.1):
        gl, pangolin, draw = self.gl, self.pangolin, self.glutils
        points = np.ascontiguousarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
            raise ValueError("A finite, nonempty Nx3 world cloud is required")
        centres = (np.ascontiguousarray(poses[:, :3, 3], dtype=np.float64)
                   if poses is not None else np.empty((0, 3)))
        if bounds is None:
            all_points = np.vstack([points, centres])
            lo, hi = all_points.min(axis=0), all_points.max(axis=0)
        else:
            lo, hi = np.asarray(bounds[0]), np.asarray(bounds[1])
        target = (lo + hi) / 2
        # Fit an enclosing box, rather than recropping or realigning the cloud.
        corners = np.array([[x,y,z] for x in [lo[0],hi[0]]
                            for y in [lo[1],hi[1]] for z in [lo[2],hi[2]]]) - target
        backward = np.asarray(direction, dtype=float)
        backward /= np.linalg.norm(backward)
        forward = -backward
        up = np.array([0., -1., 0.])
        right = np.cross(forward, up); right /= np.linalg.norm(right)
        vertical = np.cross(right, forward)
        f = float(min(self.width, self.height))
        distance = max(np.max(f*np.abs(corners@right)/(self.width*.45)-corners@forward),
                       np.max(f*np.abs(corners@vertical)/(self.height*.44)-corners@forward),
                       -np.min(corners@forward)+.1, .2)
        eye = target + backward * distance
        near, far = max(.001, distance * .001), max(20., distance * 10)
        self.viewer.scam.SetProjectionMatrix(pangolin.ProjectionMatrix(
            self.width, self.height, f, f, self.width/2, self.height/2, near, far))
        self.viewer.scam.SetModelViewMatrix(pangolin.ModelViewLookAt(*eye, *target, *up))
        if colors is None:
            depth = (points-target)@forward
            shade = .8 + .2*(depth-depth.min())/max(np.ptp(depth), 1e-9)
            colors = shade[:,None]*np.array([[.12,.32,.49]])
        colors = np.ascontiguousarray(colors, dtype=np.float32)
        if colors.shape != points.shape or not np.isfinite(colors).all():
            raise ValueError("Point colors must be finite RGB and match the world cloud")
        if colors.min() < 0 or colors.max() > 1:
            raise ValueError("Point RGB must lie in [0, 1]")
        keyframes = (np.empty((0,4,4)) if keyframes is None else
                     np.ascontiguousarray(keyframes, dtype=np.float64))
        for _ in range(2):
            gl.glClearColor(1., 1., 1., 1.)
            gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
            self.viewer.dcam.Activate(self.viewer.scam)
            gl.glEnable(gl.GL_DEPTH_TEST)
            gl.glEnable(gl.GL_BLEND)
            gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
            gl.glEnable(gl.GL_POINT_SMOOTH)
            gl.glEnable(gl.GL_LINE_SMOOTH)
            gl.glPointSize(3.0 if len(points)<20000 else 2.0)
            draw.DrawPoints(points, colors)
            # Keep glyphs and path depth-tested: map occlusion conveys structure.
            gl.glColor3f(.04, .52, .47)
            gl.glLineWidth(2.)
            if len(keyframes):
                # glutils camera width -> z depth = width * z_ratio.
                draw.DrawCameras(keyframes, frustum_depth, .75, 1.)
            if len(centres)>1:
                gl.glColor3f(.9, .34, .06)
                gl.glLineWidth(4.)
                draw.DrawTrajectory(centres, 3.)
            gl.glFinish()
            gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)
            pixels = gl.glReadPixels(0,0,self.width,self.height,gl.GL_RGB,gl.GL_UNSIGNED_BYTE)
            image = np.frombuffer(pixels, dtype=np.uint8).reshape(self.height,self.width,3)[::-1].copy()
            pangolin.FinishFrame()
        if (image.min(axis=2)<230).sum()<100:
            raise RuntimeError("Pangolin capture is blank; no figure will be published")
        report = dict(self.info, eye=eye.tolist(), target=target.tolist(), up=up.tolist(),
                      focal_pixels=f, bounds=[lo.tolist(),hi.tolist()],
                      frustum_depth_m=frustum_depth, displayed_points=len(points),
                      displayed_frustums=len(keyframes), trajectory_points=len(centres),
                      point_size_px=3.0 if len(points)<20000 else 2.0)
        return image, report
