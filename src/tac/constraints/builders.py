from tac.core.state import State
from tac.constraints.autograd import AutogradConstraint
from typing import List, Literal, Callable
import jax.numpy as jnp


class ConstraintBuilder:
    """Collects constraints sharing one measure `C(points, points_prev) -> (B, n)` (see
    `AutogradConstraint`) and partitions them into point-disjoint sets on `build`.
    `learnable`: the built constraints' `param_names` (default alpha and beta) are
    parameters, so those must be > 0."""

    def __init__(self, C: Callable, rest=None, name: str = None, angular_wrap: bool = False,
                 learnable: bool = False, param_names: tuple = ('alpha', 'beta')):
        self.C = C
        self.learnable = learnable
        self.param_names = tuple(param_names)
        self.rest = rest
        self.name = name
        self.angular_wrap = angular_wrap
        self.constraint_sets = [{
            'points': [],
            'alphas': [],
            'covered_points': set(),
            'name': self.name,
            'controls': [],
            'betas': [],
            'max_forces': [],
        }]

    def add_constraint(self,
            points: List[int],
            alpha: float,
            control: int = -1,
            beta: float = 0.0,
            max_force: float = float('inf'),
        ):
        """`alpha`: compliance; `control`: column of state.control offsetting the target
        (-1 = none); `beta`: damping (only acts when alpha > 0); `max_force`: force cap
        (see `AutogradConstraint`; inf = none)."""
        constraint_points = set(points)
        options = []
        for i, item in enumerate(self.constraint_sets):
            if not constraint_points.intersection(item['covered_points']):
                options.append(i)
        if len(options) == 0:
            self.constraint_sets.append({
                'points': [points],
                'alphas': [alpha],
                'controls': [control],
                'betas': [beta],
                'max_forces': [max_force],
                'covered_points': constraint_points,
                'name': self.name,
            })
        else:
            ind = options[0]
            self.constraint_sets[ind]['points'].append(points)
            self.constraint_sets[ind]['alphas'].append(alpha)
            self.constraint_sets[ind]['controls'].append(control)
            self.constraint_sets[ind]['betas'].append(beta)
            self.constraint_sets[ind]['max_forces'].append(max_force)
            self.constraint_sets[ind]['covered_points'].update(constraint_points)
        return self

    def build(self, state: State) -> List[AutogradConstraint]:
        constraints = []
        for cs in self.constraint_sets:
            constraint = AutogradConstraint.create(
                state,
                cs['points'],
                cs['alphas'],
                self.C,
                rest=self.rest,
                name=cs['name'],
                angular_wrap=self.angular_wrap,
                control=cs['controls'],
                beta=cs['betas'],
                learnable=self.learnable,
                param_names=self.param_names,
                max_force=cs['max_forces'],
            )
            constraints.append(constraint)
        return constraints



class LengthBuilder(ConstraintBuilder):
    def __init__(self):

        def C(points: jnp.ndarray, points_prev: jnp.ndarray) -> jnp.ndarray:
            return jnp.linalg.norm(points[..., 0, :] - points[..., 1, :], axis=-1)

        super().__init__(C, name='length')


class FloorContactBuilder(ConstraintBuilder):
    """Soft floor at height `floor_z`, one constraint per point (`add_constraint([i],
    alpha, beta=...)`): `C = min(0, z - floor_z)`, so it only acts while the point is
    below the floor and pushes it back up. `alpha` > 0 lets it sink until the push
    balances its load (a damped spring with `beta`); `alpha` = 0 is a hard floor.
    Goes last in the constraint list (with `FloorFrictionBuilder` after it)."""

    def __init__(self, floor_z: float, learnable: bool = False):

        def C(points: jnp.ndarray, points_prev: jnp.ndarray) -> jnp.ndarray:
            return jnp.minimum(0.0, points[..., 0, 2] - floor_z)            # (B, n)

        super().__init__(C, rest=0.0, name='floor_contact', learnable=learnable)


class FloorFrictionBuilder(ConstraintBuilder):
    """Sticky floor friction, one constraint per point (`add_constraint([i], alpha)`):
    `C` = how far the point slid sideways this step, `|(x - x_prev)_xy|` (smoothed by
    `eps` (m) so it has a gradient at rest), counted only while the point is within `tol`
    (m) of the floor or below it. The update pulls the point back towards where it
    started the step, sideways only: `alpha` = 0 holds it (full stick), `alpha` > 0 lets
    it slip. No Coulomb limit (grip doesn't depend on load) and no damping: only `alpha`
    is learnable. Goes straight after `FloorContactBuilder`."""

    def __init__(self, floor_z: float, learnable: bool = False, tol: float = 1e-4,
                 eps: float = 1e-6):

        def C(points: jnp.ndarray, points_prev: jnp.ndarray) -> jnp.ndarray:
            d = (points - points_prev)[..., 0, :2]                          # (B, n, 2) slide this step
            slide = jnp.sqrt((d * d).sum(-1) + eps**2) - eps                # (B, n) smooth |d|
            touching = points[..., 0, 2] <= floor_z + tol                   # (B, n)
            return jnp.where(touching, slide, 0.0)                          # (B, n)

        super().__init__(C, rest=0.0, name='floor_friction', learnable=learnable,
                         param_names=('alpha',))


def hinge_angle(points: jnp.ndarray) -> jnp.ndarray:
    """(..., 4, 3) [axis0, axis1, armA, armB] -> (...) signed angle from armA to armB about
    the axis (right-hand about axis1 - axis0), in (-pi, pi]."""
    p0 = points[..., 0, :]                                              # axis origin
    p1 = points[..., 1, :]                                              # axis end
    a = points[..., 2, :]                                               # arm on body A
    b = points[..., 3, :]                                               # arm on body B
    axis = p1 - p0
    axis = axis / (jnp.linalg.norm(axis, axis=-1, keepdims=True) + 1e-8)
    ra = a - p0
    rb = b - p0
    ra = ra - (ra * axis).sum(-1, keepdims=True) * axis                 # perp to axis
    rb = rb - (rb * axis).sum(-1, keepdims=True) * axis
    x = (ra * rb).sum(-1)                                               # ~cos(theta)
    y = (jnp.cross(ra, rb) * axis).sum(-1)                              # ~sin(theta), signed
    return jnp.arctan2(y, x)


class JointBuilder(ConstraintBuilder):
    # points: [axis0, axis1, armA, armB]; C is the signed hinge angle about the
    # axis. target=None holds the build-time angle (rigid hinge); pass a target
    # angle (radians) to actuate the DOF to a commanded position.
    def __init__(self, target: float = None):

        def C(points: jnp.ndarray, points_prev: jnp.ndarray) -> jnp.ndarray:
            return hinge_angle(points)                                      # (B, n)

        super().__init__(C, rest=target, name='joint', angular_wrap=True)


class PlanarBuilder(ConstraintBuilder):
    # Holds a group of points coplanar. C == 0 when coplanar; rest defaults to
    # the build-time value (~0 for a face built flat).
    def __init__(self):

        def C(points: jnp.ndarray, points_prev: jnp.ndarray) -> jnp.ndarray:  # (B, n, k, 3) -> (B, n)
            k = points.shape[-2]
            if k == 4:
                a = points[..., 0, :]
                b = points[..., 1, :]
                c = points[..., 2, :]
                d = points[..., 3, :]
                # signed volume of the tetra (scalar triple product); 0 iff coplanar
                return ((b - a) * jnp.cross(c - a, d - a)).sum(-1)          # (B, n)
            # k != 4: smallest eigenvalue of the point covariance = variance out
            # of the best-fit plane; 0 iff coplanar.
            centred = points - points.mean(-2, keepdims=True)              # (B, n, k, 3)
            cov = jnp.einsum("...ki,...kj->...ij", centred, centred)       # (B, n, 3, 3)
            return jnp.linalg.eigvalsh(cov)[..., 0]                        # (B, n)

        super().__init__(C, name='planar')
