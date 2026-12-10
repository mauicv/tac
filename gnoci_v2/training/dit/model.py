"""Particle-space DiT for the flow-matching world model (diffusion-model.md).

Tokens (T = N particles + A actions + 1 sink, 88 for gnoci-v2), each

    token = Linear_type(features) + type embedding (particle / action / sink) + ID embedding

  particle i: [x_t, x_t - x_{t-1}, x⁻_{t+1} - x_t, y_τ]  (canonical frame, normalised)
  action j:   [a_t, a_{t-1}]                          (that joint's)
  sink:       no features (only its embeddings)

Blocks are DiT blocks with adaLN-Zero conditioning on the flow time τ. Attention scores get
a learned, per-layer, free bias table B[h, i, j] (zero-initialised): one scalar per head and
token pair, added before the softmax, through `nnx.dot_product_attention(..., bias=)`. The
output is the flow velocity on the particle tokens, (B, N, 3).

Canonical frame (`canonical_frame`): the root's x, y and the heading (IMU forward axis on
the floor plane) are removed before the network and put back after; z stays absolute.
"""

import jax
import jax.numpy as jp
from flax import nnx

from tac.constraints.measurement import imu_axes

PARTICLE, ACTION, SINK = 0, 1, 2


# --- canonical frame ------------------------------------------------------------------------

def canonical_frame(x, root_ids, imu_points, imu_mount):
    """(origin (B, 3) with z = 0, R (B, 3, 3) world -> canonical) from particles x (B, N, 3):
    origin = the root body's centroid on the floor, R = a turn about z that puts the IMU's
    forward axis along +x."""
    origin = x[:, root_ids].mean(1).at[:, 2].set(0.0)
    fwd = imu_axes(x[:, imu_points], imu_mount)[:, 0]                  # (B, 3) world
    yaw = jp.arctan2(fwd[:, 1], fwd[:, 0])
    c, s = jp.cos(yaw), jp.sin(yaw)
    z, o = jp.zeros_like(c), jp.ones_like(c)
    R = jp.stack([jp.stack([c, s, z], -1), jp.stack([-s, c, z], -1), jp.stack([z, z, o], -1)], -2)
    return origin, R


def to_canonical(p, origin, R):            # points (B, N, 3)
    return jp.einsum("bij,bnj->bni", R, p - origin[:, None])


def vec_to_canonical(v, R):                 # displacements (B, N, 3)
    return jp.einsum("bij,bnj->bni", R, v)


def vec_from_canonical(v, R):
    return jp.einsum("bji,bnj->bni", R, v)


# --- network --------------------------------------------------------------------------------

def modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


class BiasedAttention(nnx.Module):
    """Multi-head self-attention with a learned free bias table B[h, i, j]."""

    def __init__(self, width, heads, tokens, rngs):
        self.heads = heads
        self.qkv = nnx.Linear(width, 3 * width, rngs=rngs)
        self.out = nnx.Linear(width, width, rngs=rngs)
        self.bias = nnx.Param(jp.zeros((heads, tokens, tokens)))

    def __call__(self, x):                                              # (B, T, D)
        B, T, D = x.shape
        q, k, v = jp.split(self.qkv(x).reshape(B, T, 3, self.heads, D // self.heads), 3, axis=2)
        y = nnx.dot_product_attention(q[:, :, 0], k[:, :, 0], v[:, :, 0],
                                      bias=self.bias[...][None], deterministic=True)
        return self.out(y.reshape(B, T, D))


class DiTBlock(nnx.Module):
    def __init__(self, width, heads, tokens, rngs, mlp_ratio=4):
        self.norm1 = nnx.LayerNorm(width, use_scale=False, use_bias=False, rngs=rngs)
        self.attn = BiasedAttention(width, heads, tokens, rngs)
        self.norm2 = nnx.LayerNorm(width, use_scale=False, use_bias=False, rngs=rngs)
        self.mlp1 = nnx.Linear(width, mlp_ratio * width, rngs=rngs)
        self.mlp2 = nnx.Linear(mlp_ratio * width, width, rngs=rngs)
        # adaLN-Zero: shift, scale, gate for attention and MLP; zero init = identity block.
        self.ada = nnx.Linear(width, 6 * width, kernel_init=nnx.initializers.zeros, rngs=rngs)

    def __call__(self, x, c):                                           # (B, T, D), (B, D)
        s1, sc1, g1, s2, sc2, g2 = jp.split(self.ada(nnx.silu(c)), 6, axis=-1)
        x = x + g1[:, None] * self.attn(modulate(self.norm1(x), s1, sc1))
        h = self.mlp2(nnx.gelu(self.mlp1(modulate(self.norm2(x), s2, sc2))))
        return x + g2[:, None] * h


class ParticleDiT(nnx.Module):
    """v(y_τ, τ, context) for N particles and A actions; see the module docstring."""

    P_FEAT, A_FEAT = 12, 2

    def __init__(self, num_particles, num_actions, width=256, depth=6, heads=8, *, rngs):
        self.N, self.A = num_particles, num_actions
        T = num_particles + num_actions + 1
        self.particle_in = nnx.Linear(self.P_FEAT, width, rngs=rngs)
        self.action_in = nnx.Linear(self.A_FEAT, width, rngs=rngs)
        init = nnx.initializers.normal(0.02)
        self.type_emb = nnx.Param(init(rngs.params(), (3, width)))
        self.id_emb = nnx.Param(init(rngs.params(), (T, width)))
        self.freq = jp.exp(jp.linspace(0.0, jp.log(1000.0), width // 2))
        self.t1 = nnx.Linear(width, width, rngs=rngs)
        self.t2 = nnx.Linear(width, width, rngs=rngs)
        self.blocks = nnx.List([DiTBlock(width, heads, T, rngs) for _ in range(depth)])
        self.norm_out = nnx.LayerNorm(width, use_scale=False, use_bias=False, rngs=rngs)
        self.ada_out = nnx.Linear(width, 2 * width, kernel_init=nnx.initializers.zeros, rngs=rngs)
        self.out = nnx.Linear(width, 3, kernel_init=nnx.initializers.zeros, rngs=rngs)
        self.types = jp.asarray([PARTICLE] * num_particles + [ACTION] * num_actions + [SINK])

    def __call__(self, particle_feat, action_feat, tau):
        """particle_feat (B, N, 12), action_feat (B, A, 2), tau (B,) -> velocity (B, N, 3)."""
        B = particle_feat.shape[0]
        tokens = jp.concatenate([self.particle_in(particle_feat), self.action_in(action_feat),
                                 jp.zeros((B, 1, self.id_emb.shape[-1]))], 1)
        tokens = tokens + self.type_emb[...][self.types][None] + self.id_emb[...][None]
        f = tau[:, None] * self.freq[None]
        c = self.t2(nnx.silu(self.t1(jp.concatenate([jp.sin(f), jp.cos(f)], -1))))
        for blk in self.blocks:
            tokens = blk(tokens, c)
        shift, scale = jp.split(self.ada_out(nnx.silu(c)), 2, axis=-1)
        h = modulate(self.norm_out(tokens), shift, scale)
        return self.out(h[:, :self.N])
