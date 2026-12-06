from typing import Dict, List, Union, Tuple
from tac.constraints.autograd import AutogradConstraint
import pyvista as pv
from tac.core.state import State
import numpy as np


def state_2_points(state: State):
    return np.asarray(state.x_current[0])


def lines_2_cells(lines: List[Tuple[int, int]]):
    cells = []
    for line in lines:
        cells.append(2)
        cells.extend(line)
    return cells

def faces_2_cells(faces: List[List[int]]):
    cells = []
    for face in faces:
        cells.append(len(face))
        cells.extend(face)
    return cells


def rigid_fit(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Least-squares rotation R and translation t with b ≈ a @ R.T + t (Kabsch); (n, 3) each."""
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    R = vt.T @ np.diag([1, 1, d]) @ u.T
    return R, cb - ca @ R.T


class Renderer:
    def __init__(
            self,
            state: State,
            lines: List[Tuple[int, int]],
            faces: List[List[int]],
            camera_distance: float = 5.0,
            opacity: float = 1.0,
            off_screen: bool = False,
            window_size: Tuple[int, int] | None = None,
            meshes: Dict[str, Tuple[List[int], np.ndarray, np.ndarray]] | None = None,
            mesh_state: State | None = None,
            mesh_color: str = 'lightblue',
            mesh_opacity: float = 1.0,
        ):
        """`off_screen=True` opens no window (no display needed): grab frames with
        `image()` instead.

        `meshes`: optional surface meshes that move rigidly with the points, name ->
        (point ids, (V, 3) vertices, (F, 3) triangles), e.g. `model.render_meshes()` (a
        body's mesh on its 8 box corners). The vertices are at the pose of `mesh_state`
        (default: `state`); on every `update` each mesh is moved by the best rigid fit
        (rotation + translation) of its points from there to the new state, so it shows
        the pose the points imply even when they are slightly deformed. Use `opacity` < 1
        to see the points' own lines and faces through them."""
        self.off_screen = off_screen
        self.plotter = pv.Plotter(off_screen=off_screen, window_size=window_size)
        points = state_2_points(state)
        lines_cells = lines_2_cells(lines)
        faces_cells = faces_2_cells(faces)

        self.mesh = pv.PolyData(
            points,
            faces=faces_cells or None,
            lines=lines_cells or None,
        )
        self.plotter.add_mesh(
            self.mesh,
            line_width=5,
            show_edges=True,
            color='gray',
            opacity=opacity,
            # style='wireframe'
        )

        self.meshes = {}
        ref = state_2_points(mesh_state if mesh_state is not None else state)
        for name, (ids, verts, tris) in (meshes or {}).items():
            ids = np.asarray(ids)
            verts = np.asarray(verts, dtype=np.float64)
            tris = np.asarray(tris)
            surface = pv.PolyData(verts.copy(), np.hstack([np.full((len(tris), 1), 3), tris]).ravel())
            self.plotter.add_mesh(surface, color=mesh_color, opacity=mesh_opacity)
            self.meshes[name] = (ids, ref[ids], verts, surface)
        self._move_meshes(points)

        center = self.mesh.points.mean(axis=0)
        self.plotter.camera.position = center + np.array([camera_distance, camera_distance, camera_distance])
        self.plotter.camera.focal_point = center
        self.plotter.camera.up = [0, 0, 1]
        if not off_screen:
            self.plotter.show(interactive_update=True)
        self.arrows = None

    def _move_meshes(self, points: np.ndarray):
        for ids, ref, verts, surface in self.meshes.values():
            R, t = rigid_fit(ref, points[ids])
            surface.points = verts @ R.T + t

    def update(self, state: State):
        new_points = state_2_points(state)
        self.mesh.points = new_points
        self._move_meshes(new_points)
        if not self.off_screen:
            self.plotter.update()

    def image(self) -> np.ndarray:
        """The current view as an (H, W, 3) uint8 RGB image."""
        self.plotter.render()
        return self.plotter.screenshot(return_img=True)

    def close(self):
        self.plotter.close()