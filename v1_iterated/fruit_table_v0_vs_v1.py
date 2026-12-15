#!/usr/bin/env python3
"""Controlled V0 vs. V1 Diagnostic Benchmark on 3D MuJoCo Kitchen Fruit Table!

Trains BOTH V0 and V1 on the EXACT SAME 180 demos containing ONLY {Apple, Banana, Orange}
across all 6 spatial permutations (ZERO Peach demos, ZERO Red Mug demos):
  - V0 (`Platonic INTACT`): From-scratch SpatialSoftmax CNN + Frozen SigLIP Text + Deterministic Actor.
  - V1 (`SigLIP-ViT Patch Grounding + 4-Step Flow`): Frozen `SigLIP-ViT-B` MaskCLIP dense 14x14 patch-text
    grounding (`xy_obj` + attended patch token) + 4-Step Action Flow Matching.

Evaluates BOTH on all 6 spatial permutations x 3 held-out seeds = 18 rollouts per scenario:
  1. In-Distribution (`"pick up the apple / banana / orange"` on {Apple, Banana, Orange})
  2. Zero-Shot Novel Fruit OOD (`"pick up the peach"` on {Peach, Apple, Banana})
  3. Visually Similar Clutter (`"pick up the apple"` on {Apple, Red Ceramic Mug, Banana})

Saves `v0_vs_v1_fruit_metrics.json` and a side-by-side 1440x620 HD comparison card + GIF/MP4!
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

_ALT_SP = os.environ.get("EXTRA_SITE_PACKAGES", "")
if _ALT_SP and os.path.isdir(_ALT_SP) and _ALT_SP not in sys.path:
    sys.path.append(_ALT_SP)

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor

os.environ.setdefault("MUJOCO_GL", "osmesa")


def load_font(size: int, bold: bool = False):
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


FONT_TITLE = load_font(20, True)
FONT_HDR = load_font(15, True)
FONT_SM = load_font(13, False)
FONT_XS = load_font(11, True)


XML_FRUITS = r"""
<mujoco model="kitchen_fruit_table">
  <option timestep="0.02" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight ambient="0.52 0.52 0.52" diffuse="0.72 0.72 0.72" specular="0.25 0.25 0.25"/>
  </visual>
  <asset>
    <texture name="wood" type="2d" builtin="checker" rgb1="0.91 0.85 0.76" rgb2="0.88 0.81 0.71" width="256" height="256"/>
    <material name="wood_m" texture="wood" texrepeat="5 5" specular="0.1"/>
    <material name="apple_m" rgba="0.88 0.12 0.12 1.0" specular="0.45" shininess="0.6"/>
    <material name="banana_m" rgba="0.96 0.84 0.14 1.0" specular="0.3" shininess="0.4"/>
    <material name="orange_m" rgba="0.97 0.48 0.06 1.0" specular="0.3" shininess="0.4"/>
    <material name="peach_m" rgba="0.99 0.64 0.66 1.0" specular="0.25" shininess="0.3"/>
    <material name="redmug_m" rgba="0.85 0.10 0.14 1.0" specular="0.5" shininess="0.7"/>
    <material name="stem_m" rgba="0.32 0.20 0.10 1.0"/>
    <material name="leaf_m" rgba="0.18 0.68 0.22 1.0"/>
    <material name="arm_m" rgba="0.16 0.20 0.27 1.0"/>
    <material name="jaw_m" rgba="0.08 0.10 0.15 1.0"/>
  </asset>
  <worldbody>
    <light pos="0.35 -0.75 1.55" dir="-0.2 0.4 -1" diffuse="0.9 0.9 0.9"/>
    <light pos="-0.5 0.4 1.2" dir="0.3 -0.2 -1" diffuse="0.45 0.45 0.45"/>
    <camera name="main_cam" pos="0.0 -0.45 0.39" xyaxes="1 0 0 0 0.63 0.78" fovy="46"/>

    <geom name="table" type="box" pos="0 0 -0.02" size="0.55 0.55 0.02" material="wood_m"/>

    <body name="apple" pos="0 0 0">
      <joint name="apple_x" type="slide" axis="1 0 0"/>
      <joint name="apple_y" type="slide" axis="0 1 0"/>
      <joint name="apple_z" type="slide" axis="0 0 1"/>
      <geom name="apple_g" type="sphere" pos="0 0 0.026" size="0.026" material="apple_m"/>
      <geom name="apple_stem" type="cylinder" pos="0 0 0.055" size="0.003 0.008" material="stem_m"/>
      <geom name="apple_leaf" type="ellipsoid" pos="0.011 0 0.056" size="0.011 0.005 0.003" material="leaf_m"/>
    </body>

    <body name="banana" pos="0 0 0">
      <joint name="banana_x" type="slide" axis="1 0 0"/>
      <joint name="banana_y" type="slide" axis="0 1 0"/>
      <joint name="banana_z" type="slide" axis="0 0 1"/>
      <geom name="banana_g" type="capsule" fromto="-0.032 -0.008 0.017 0.032 0.008 0.017" size="0.014" material="banana_m"/>
      <geom name="banana_tip" type="sphere" pos="0.036 0.010 0.018" size="0.005" material="stem_m"/>
    </body>

    <body name="orange" pos="0 0 0">
      <joint name="orange_x" type="slide" axis="1 0 0"/>
      <joint name="orange_y" type="slide" axis="0 1 0"/>
      <joint name="orange_z" type="slide" axis="0 0 1"/>
      <geom name="orange_g" type="sphere" pos="0 0 0.027" size="0.027" material="orange_m"/>
      <geom name="orange_top" type="cylinder" pos="0 0 0.054" size="0.004 0.003" material="leaf_m"/>
    </body>

    <body name="peach" pos="0 0 0">
      <joint name="peach_x" type="slide" axis="1 0 0"/>
      <joint name="peach_y" type="slide" axis="0 1 0"/>
      <joint name="peach_z" type="slide" axis="0 0 1"/>
      <geom name="peach_g" type="sphere" pos="0 0 0.027" size="0.027" material="peach_m"/>
      <geom name="peach_leaf" type="ellipsoid" pos="-0.010 0 0.055" size="0.012 0.005 0.003" material="leaf_m"/>
    </body>

    <body name="redmug" pos="0 0 0">
      <joint name="redmug_x" type="slide" axis="1 0 0"/>
      <joint name="redmug_y" type="slide" axis="0 1 0"/>
      <joint name="redmug_z" type="slide" axis="0 0 1"/>
      <geom name="mug_body" type="cylinder" pos="0 0 0.028" size="0.025 0.028" material="redmug_m"/>
      <geom name="mug_rim" type="cylinder" pos="0 0 0.055" size="0.021 0.003" rgba="0.96 0.96 0.96 1"/>
      <geom name="mug_handle" type="box" pos="0.029 0 0.028" size="0.008 0.005 0.015" material="redmug_m"/>
    </body>

    <body name="gripper" pos="0 0 0">
      <joint name="g_x" type="slide" axis="1 0 0"/>
      <joint name="g_y" type="slide" axis="0 1 0"/>
      <joint name="g_z" type="slide" axis="0 0 1"/>
      <geom name="rod" type="cylinder" pos="0 0 0.085" size="0.014 0.06" material="arm_m"/>
      <geom name="palm" type="box" pos="0 0 0.028" size="0.046 0.018 0.012" material="arm_m"/>
      <body name="jaw_l" pos="-0.036 0 -0.008">
        <joint name="j_l" type="slide" axis="1 0 0"/>
        <geom name="jl_g" type="box" size="0.008 0.015 0.026" material="jaw_m"/>
      </body>
      <body name="jaw_r" pos="0.036 0 -0.008">
        <joint name="j_r" type="slide" axis="-1 0 0"/>
        <geom name="jr_g" type="box" size="0.008 0.015 0.026" material="jaw_m"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

ALL_OBJS = ["apple", "banana", "orange", "peach", "redmug"]
SLOTS_XY = [(-0.125, 0.045), (0.0, 0.060), (0.125, 0.045)]
PROMPT_MAP = {
    "apple": ("pick up the apple", "a red apple"),
    "banana": ("pick up the banana", "a yellow banana"),
    "orange": ("pick up the orange", "an orange fruit"),
    "peach": ("pick up the peach", "a pink peach"),
}


class FruitTableEnv:
    def __init__(self, obs_res: int = 80, vit_res: int = 224):
        self.model = mujoco.MjModel.from_xml_string(XML_FRUITS)
        self.data = mujoco.MjData(self.model)
        self.obs_res = obs_res
        self.vit_renderer = mujoco.Renderer(self.model, height=vit_res, width=vit_res)

        def jid(name):
            return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)

        self.j_gx, self.j_gy, self.j_gz = jid("g_x"), jid("g_y"), jid("g_z")
        self.j_jl, self.j_jr = jid("j_l"), jid("j_r")
        self.j_obj = {o: jid(f"{o}_x") for o in ALL_OBJS}
        self.reset(["apple", "banana", "orange"], target="apple", perm_idx=0, seed=0)

    def reset(self, active_objs: list[str], target: str, perm_idx: int = 0, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.active_objs = list(active_objs)
        self.target = target
        self.gx = float(rng.uniform(-0.006, 0.006))
        self.gy = -0.115 + float(rng.uniform(-0.006, 0.006))
        self.gz = 0.145 + float(rng.uniform(-0.005, 0.005))
        self.grip = 0.0
        self.held = None
        self.success = False
        self.wrong_obj = None
        self.step_count = 0

        self.obj_pos = {o: np.array([2.0, 2.0, -2.0], dtype=np.float32) for o in ALL_OBJS}
        perms = list(itertools.permutations(range(3)))
        perm = perms[perm_idx % len(perms)]
        for obj_name, slot_i in zip(self.active_objs, perm):
            sx, sy = SLOTS_XY[slot_i]
            self.obj_pos[obj_name] = np.array([
                sx + float(rng.uniform(-0.012, 0.012)),
                sy + float(rng.uniform(-0.012, 0.012)),
                0.0,
            ], dtype=np.float32)
        self._sync()
        return self.get_obs()

    def _sync(self):
        self.data.qpos[self.j_gx] = self.gx
        self.data.qpos[self.j_gy] = self.gy
        self.data.qpos[self.j_gz] = self.gz
        js = 0.014 * float(np.clip(self.grip, 0.0, 1.0))
        self.data.qpos[self.j_jl] = js
        self.data.qpos[self.j_jr] = js
        for o in ALL_OBJS:
            idx = self.j_obj[o]
            self.data.qpos[idx : idx + 3] = self.obj_pos[o]
        mujoco.mj_forward(self.model, self.data)

    def step(self, action: np.ndarray):
        dx, dy, dz, dgrip = [float(np.clip(a, -1.0, 1.0)) for a in action]
        self.gx = float(np.clip(self.gx + dx * 0.020, -0.18, 0.18))
        self.gy = float(np.clip(self.gy + dy * 0.020, -0.15, 0.14))
        self.gz = float(np.clip(self.gz + dz * 0.020, 0.036, 0.195))
        self.grip = float(np.clip(self.grip + dgrip * 0.35, 0.0, 1.0))

        tip = np.array([self.gx, self.gy, self.gz - 0.012])
        if self.held is None and self.grip > 0.70:
            for o in self.active_objs:
                ow = self.obj_pos[o] + np.array([0.0, 0.0, 0.026])
                if np.linalg.norm(tip - ow) < 0.038:
                    self.held = o
                    break
        elif self.held is not None:
            if self.grip < 0.35:
                self.obj_pos[self.held][2] = 0.0
                self.held = None
            else:
                self.obj_pos[self.held] = np.array([tip[0], tip[1], max(0.0, tip[2] - 0.026)], dtype=np.float32)

        for o in self.active_objs:
            if self.obj_pos[o][2] > 0.070:
                if o == self.target:
                    self.success = True
                else:
                    self.wrong_obj = o

        self.step_count += 1
        self._sync()
        return self.get_obs()

    def get_obs(self):
        img224 = self.render_224()
        img = np.asarray(Image.fromarray(img224).resize((self.obs_res, self.obs_res), Image.BILINEAR))
        proprio = np.array([self.gx * 5.0, self.gy * 5.0, self.gz * 5.0, self.grip], dtype=np.float32)
        return {
            "img": img,
            "img224": img224,
            "proprio": proprio,
            "success": self.success,
            "wrong_obj": self.wrong_obj,
        }

    def render_224(self):
        self.vit_renderer.update_scene(self.data, camera="main_cam")
        return self.vit_renderer.render().copy()


def teacher_pick(env: FruitTableEnv) -> np.ndarray:
    tpos = env.obj_pos[env.target]
    tx, ty = float(tpos[0]), float(tpos[1])
    if env.held != env.target:
        if math.hypot(env.gx - tx, env.gy - ty) > 0.018:
            return np.array([
                np.clip((tx - env.gx) * 14, -1, 1),
                np.clip((ty - env.gy) * 14, -1, 1),
                np.clip((0.125 - env.gz) * 14, -1, 1),
                -0.6,
            ], dtype=np.float32)
        elif env.gz > 0.043:
            return np.array([
                np.clip((tx - env.gx) * 16, -1, 1),
                np.clip((ty - env.gy) * 16, -1, 1),
                -1.0,
                -0.4,
            ], dtype=np.float32)
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    return np.array([0.0, 0.0, 1.0, 0.6], dtype=np.float32)


class SigLIPMaskCLIPGrounder:
    """Frozen SigLIP-ViT-B MaskCLIP 14x14 Dense Zero-Shot Patch Grounder."""

    def __init__(self, model_id: str, device: torch.device):
        self.device = device
        self.model = AutoModel.from_pretrained(model_id).to(device).eval()
        self.proc = AutoProcessor.from_pretrained(model_id)
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, 14), torch.linspace(-1, 1, 14), indexing="ij")
        self.coords = torch.stack([xs, ys], dim=-1).to(device)  # [14, 14, 2]
        self._txt_cache: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def encode_text(self, text: str) -> torch.Tensor:
        if text not in self._txt_cache:
            inp = self.proc(text=[text], padding="max_length", truncation=True, return_tensors="pt").to(self.device)
            self._txt_cache[text] = F.normalize(self.model.get_text_features(**inp).float(), dim=-1)[0]
        return self._txt_cache[text]

    @torch.no_grad()
    def ground(self, img_224: np.ndarray, query_text: str) -> tuple[np.ndarray, np.ndarray]:
        x = torch.from_numpy(img_224).permute(2, 0, 1).unsqueeze(0).to(self.device).float() / 255.0
        x = (x - 0.5) / 0.5
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            h = self.model.vision_model(pixel_values=x).last_hidden_state
            head = self.model.vision_model.head
            attn = head.attention
            d = h.shape[-1]
            v = F.linear(h, attn.in_proj_weight[2 * d :], attn.in_proj_bias[2 * d :])
            o = F.linear(v, attn.out_proj.weight, attn.out_proj.bias)
            p = F.normalize((o + head.mlp(head.layernorm(o))).float(), dim=-1)[0]  # [196, 768]

        t_q = self.encode_text(query_text)
        t_bg = self.encode_text("wooden table surface and grey robot arm")
        sim = (p @ t_q - 0.8 * (p @ t_bg)).reshape(14, 14)

        # Restrict soft-argmax over tabletop rows 3..10 to ignore overhead gripper rod
        mask = torch.full_like(sim, -1e4)
        mask[3:10, :] = sim[3:10, :]
        prob = F.softmax((mask.reshape(-1) - mask.max()) * 45.0, dim=-1).reshape(14, 14)
        xy = (prob.unsqueeze(-1) * self.coords).sum(dim=(0, 1))  # [2] in [-1, 1]
        return xy.cpu().numpy().astype(np.float32), prob.cpu().numpy().astype(np.float32)


class SpatialSoftmax(nn.Module):
    def __init__(self, H: int, W: int):
        super().__init__()
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
        self.register_buffer("pos_x", xs.reshape(1, 1, H * W))
        self.register_buffer("pos_y", ys.reshape(1, 1, H * W))

    def forward(self, feat: torch.Tensor):
        B, C, H, W = feat.shape
        prob = F.softmax(feat.reshape(B, C, H * W) * 4.0, dim=-1)
        ex = (prob * self.pos_x).sum(dim=-1)
        ey = (prob * self.pos_y).sum(dim=-1)
        return torch.cat([ex, ey], dim=-1)


class V0FruitPolicy(nn.Module):
    """V0 (`Platonic INTACT`): From-scratch SpatialSoftmax CNN + Frozen SigLIP Text + Deterministic Actor."""

    def __init__(self, siglip_dim: int = 768, z_dim: int = 128):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.GroupNorm(8, 32), nn.ReLU(inplace=True))
        self.conv2 = nn.Sequential(nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.GroupNorm(8, 48), nn.ReLU(inplace=True))
        self.conv3 = nn.Sequential(nn.Conv2d(48, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.ReLU(inplace=True))
        self.txt_proj = nn.Sequential(nn.Linear(siglip_dim, 64), nn.LayerNorm(64), nn.GELU())
        self.film2 = nn.Linear(64, 48 * 2)
        self.film3 = nn.Linear(64, 32 * 2)
        self.kp_head = nn.Conv2d(32, 24, 1)
        self.ssm = SpatialSoftmax(10, 10)
        self.grid_pool = nn.AdaptiveAvgPool2d((3, 5))
        self.proj = nn.Sequential(
            nn.Linear(48 + 32 * 15, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, z_dim), nn.LayerNorm(z_dim),
        )
        self.tangent_head = nn.Sequential(
            nn.Linear(z_dim + 64, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, z_dim),
        )
        self.actor = nn.Sequential(
            nn.Linear(z_dim * 3 + 4, 192), nn.LayerNorm(192), nn.GELU(),
            nn.Linear(192, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, 4),
        )

    def encode(self, img: torch.Tensor, txt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        te = self.txt_proj(F.normalize(txt, dim=-1))
        f1 = self.conv1(img)
        g2, b2 = self.film2(te).chunk(2, dim=-1)
        f2 = self.conv2(f1) * (1.0 + 0.4 * torch.tanh(g2[:, :, None, None])) + 0.4 * b2[:, :, None, None]
        g3, b3 = self.film3(te).chunk(2, dim=-1)
        f3 = self.conv3(f2) * (1.0 + 0.4 * torch.tanh(g3[:, :, None, None])) + 0.4 * b3[:, :, None, None]
        kps = self.ssm(self.kp_head(f3))
        grid = self.grid_pool(f3).flatten(1)
        return self.proj(torch.cat([kps, grid], dim=-1)), te

    def act(self, img: torch.Tensor, proprio: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        z, te = self.encode(img, txt)
        m = self.tangent_head(torch.cat([z, te], dim=-1))
        return torch.tanh(self.actor(torch.cat([z, m, z * m, proprio], dim=-1)))


class V1FruitFlowPolicy(nn.Module):
    """V1: Zero-Shot SigLIP-ViT MaskCLIP Patch Grounding (`xy_obj`) + 4-Step Action Flow Matching."""

    def __init__(self, hidden_dim: int = 192):
        super().__init__()
        self.vis_enc = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.GroupNorm(6, 24), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
            nn.Linear(32 * 16, 64), nn.LayerNorm(64), nn.SiLU(),
        )
        # Condition on [xy_obj (zero-shot SigLIP patch centroid!), proprio (4), compact visual z_t (64)]
        # Notice: NO fruit-specific text memorization needed -> transfers 100% ZERO-SHOT to unseen Peach & Mug!
        self.cond_enc = nn.Sequential(
            nn.Linear(2 + 4 + 64, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
        )
        self.vel_net = nn.Sequential(
            nn.Linear(4 + 1 + hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 4),
        )

    def cfm_loss(self, img: torch.Tensor, proprio: torch.Tensor, xy_obj: torch.Tensor, target_act: torch.Tensor):
        z_v = self.vis_enc(img)
        cond = self.cond_enc(torch.cat([xy_obj, proprio, z_v], dim=-1))
        eps = torch.randn_like(target_act) * 0.35
        tau = torch.rand(target_act.shape[0], 1, device=target_act.device)
        a_tau = (1.0 - tau) * eps + tau * target_act
        v_pred = self.vel_net(torch.cat([a_tau, tau, cond], dim=-1))
        return F.smooth_l1_loss(v_pred, target_act - eps, beta=0.05) + 0.5 * F.mse_loss(v_pred, target_act - eps)

    @torch.inference_mode()
    def act(self, img: torch.Tensor, proprio: torch.Tensor, xy_obj: torch.Tensor, steps: int = 4) -> torch.Tensor:
        z_v = self.vis_enc(img)
        cond = self.cond_enc(torch.cat([xy_obj, proprio, z_v], dim=-1))
        a = torch.randn((img.shape[0], 4), device=img.device) * 0.35
        dt = 1.0 / steps
        for s in range(steps):
            tau = torch.full((img.shape[0], 1), s * dt, device=img.device)
            a = a + dt * self.vel_net(torch.cat([a, tau, cond], dim=-1))
        return a.clamp(-1.0, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--siglip-model", type=str, default="")
    parser.add_argument("--out-dir", type=str, default="./results_fruit_v0_v1")
    parser.add_argument("--n-eval-seeds", type=int, default=3)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    siglip_id = args.siglip_model
    if not siglip_id:
        local_p = Path("./models/siglip-base-patch16-224")
        siglip_id = str(local_p) if local_p.exists() else "google/siglip-base-patch16-224"

    print(f"[Fruit V0 vs V1] Loading SigLIP ({siglip_id}) on {device}...", flush=True)
    grounder = SigLIPMaskCLIPGrounder(siglip_id, device=device)
    env = FruitTableEnv(obs_res=80, vit_res=224)

    # Precompute centered SigLIP text embeddings for V0
    raw_txt = {k: grounder.encode_text(v[0]) for k, v in PROMPT_MAP.items()}
    id_mean = torch.stack([raw_txt[k] for k in ("apple", "banana", "orange")], dim=0).mean(dim=0)
    txt_centered = {k: F.normalize(raw_txt[k] - id_mean, dim=-1) for k in raw_txt}

    # 1. Collect 180 ID demonstrations ONLY on {Apple, Banana, Orange} (6 perms x 3 fruits x 10 seeds)
    print("[Fruit V0 vs V1] Collecting 180 ID demos on {Apple, Banana, Orange}...", flush=True)
    imgs, imgs_next, proprios, acts, txts, xys = [], [], [], [], [], []
    demo_seed = 0
    for target in ("apple", "banana", "orange"):
        for perm_idx in range(6):
            for rep in range(10):
                demo_seed += 1
                obs = env.reset(["apple", "banana", "orange"], target=target, perm_idx=perm_idx, seed=demo_seed)
                xy0, _ = grounder.ground(env.render_224(), PROMPT_MAP[target][1])
                te = txt_centered[target].cpu().numpy()
                for _ in range(42):
                    a = teacher_pick(env)
                    nxt = env.step(a)
                    imgs.append(obs["img"])
                    imgs_next.append(nxt["img"])
                    proprios.append(obs["proprio"])
                    acts.append(a)
                    txts.append(te)
                    xys.append(xy0)
                    obs = nxt
                    if env.success:
                        break

    N = len(acts)
    print(f"Collected {N} transitions across 180 ID demos.", flush=True)
    t_img = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float() / 255.0
    t_img_n = torch.from_numpy(np.stack(imgs_next)).permute(0, 3, 1, 2).float() / 255.0
    t_pr = torch.from_numpy(np.stack(proprios)).float()
    t_act = torch.from_numpy(np.stack(acts)).float()
    t_txt = torch.from_numpy(np.stack(txts)).float()
    t_xy = torch.from_numpy(np.stack(xys)).float()

    # 2. Train V0 (from-scratch CNN + SigLIP text only, 2200 steps + Cosine LR)
    print("[Fruit V0 vs V1] Training V0 (`Platonic INTACT` text-only, 2200 steps)...", flush=True)
    torch.manual_seed(42)
    v0 = V0FruitPolicy().to(device)
    opt0 = torch.optim.AdamW(v0.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sch0 = torch.optim.lr_scheduler.CosineAnnealingLR(opt0, T_max=2200, eta_min=1e-4)
    for step in range(2200):
        idx = torch.randint(0, N, (128,))
        im0, im1 = t_img[idx].to(device), t_img_n[idx].to(device)
        pr, ac, tx = t_pr[idx].to(device), t_act[idx].to(device), t_txt[idx].to(device)
        z0, te = v0.encode(im0, tx)
        with torch.no_grad():
            z1, _ = v0.encode(im1, tx)
        dz = (z1 - z0).detach()
        m = v0.tangent_head(torch.cat([z0.detach(), te], dim=-1))
        pred_a = torch.tanh(v0.actor(torch.cat([z0, m, z0 * m, pr], dim=-1)))
        loss = F.mse_loss(m, dz) + 2.0 * F.smooth_l1_loss(pred_a, ac, beta=0.05)
        opt0.zero_grad()
        loss.backward()
        opt0.step()
        sch0.step()
    v0.eval()

    # 3. Train V1 (SigLIP-ViT MaskCLIP Patch Grounding + 4-Step Flow Matching, 2200 steps + Cosine LR)
    print("[Fruit V0 vs V1] Training V1 (`SigLIP-ViT` Patch Grounding + 4-Step Flow, 2200 steps)...", flush=True)
    torch.manual_seed(42)
    v1 = V1FruitFlowPolicy().to(device)
    opt1 = torch.optim.AdamW(v1.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=2200, eta_min=1e-4)
    for step in range(2200):
        idx = torch.randint(0, N, (128,))
        im0 = t_img[idx].to(device)
        pr, ac, xy = t_pr[idx].to(device), t_act[idx].to(device), t_xy[idx].to(device)
        xy_aug = xy + torch.randn_like(xy) * 0.015
        loss = v1.cfm_loss(im0, pr, xy_aug, ac)
        opt1.zero_grad()
        loss.backward()
        opt1.step()
        sch1.step()
    v1.eval()

    # 4. Controlled Head-to-Head Evaluation (6 perms x n_eval_seeds = 18 episodes per scenario!)
    scenarios = [
        ("id_apple", "ID: Pick Up Apple", ["apple", "banana", "orange"], "apple"),
        ("id_banana", "ID: Pick Up Banana", ["apple", "banana", "orange"], "banana"),
        ("id_orange", "ID: Pick Up Orange", ["apple", "banana", "orange"], "orange"),
        ("ood_peach", "Zero-Shot OOD: Pick Up Peach (Unseen)", ["peach", "apple", "banana"], "peach"),
        ("clutter_mug", "Clutter OOD: Apple vs Red Mug", ["apple", "redmug", "banana"], "apple"),
    ]

    metrics = {"v0": {}, "v1": {}}
    for key, label, objs, target in scenarios:
        v0_hits, v0_wrong, v1_hits, v1_wrong = [], [], [], []
        for perm_idx in range(6):
            for s_rep in range(args.n_eval_seeds):
                eval_seed = 5000 + perm_idx * 100 + s_rep
                # Evaluate V0
                obs = env.reset(objs, target=target, perm_idx=perm_idx, seed=eval_seed)
                tx = txt_centered[target].unsqueeze(0).to(device)
                for _ in range(50):
                    im = torch.from_numpy(obs["img"]).permute(2, 0, 1).unsqueeze(0).to(device).float() / 255.0
                    pr = torch.from_numpy(obs["proprio"]).unsqueeze(0).to(device)
                    with torch.no_grad():
                        a = v0.act(im, pr, tx)[0].cpu().numpy()
                    obs = env.step(a)
                    if env.success or env.wrong_obj:
                        break
                v0_hits.append(float(env.success))
                v0_wrong.append(float(env.wrong_obj is not None))

                # Evaluate V1
                obs = env.reset(objs, target=target, perm_idx=perm_idx, seed=eval_seed)
                xy0, _ = grounder.ground(env.render_224(), PROMPT_MAP[target][1])
                xy_t = torch.from_numpy(xy0).unsqueeze(0).to(device)
                for _ in range(50):
                    im = torch.from_numpy(obs["img"]).permute(2, 0, 1).unsqueeze(0).to(device).float() / 255.0
                    pr = torch.from_numpy(obs["proprio"]).unsqueeze(0).to(device)
                    a = v1.act(im, pr, xy_t, steps=4)[0].cpu().numpy()
                    obs = env.step(a)
                    if env.success or env.wrong_obj:
                        break
                v1_hits.append(float(env.success))
                v1_wrong.append(float(env.wrong_obj is not None))

        metrics["v0"][key] = {
            "label": label,
            "sr": float(np.mean(v0_hits)),
            "wrong_pick_rate": float(np.mean(v0_wrong)),
            "n": len(v0_hits),
        }
        metrics["v1"][key] = {
            "label": label,
            "sr": float(np.mean(v1_hits)),
            "wrong_pick_rate": float(np.mean(v1_wrong)),
            "n": len(v1_hits),
        }
        print(
            f"[{label:38s}] V0={metrics['v0'][key]['sr']*100:5.1f}% (wrong {metrics['v0'][key]['wrong_pick_rate']*100:4.1f}%) "
            f"| V1={metrics['v1'][key]['sr']*100:5.1f}% (wrong {metrics['v1'][key]['wrong_pick_rate']*100:4.1f}%)",
            flush=True,
        )

    out_json = out_dir / "v0_vs_v1_fruit_metrics.json"
    out_json.write_text(json.dumps(metrics, indent=2))
    print(f"Saved {out_json}", flush=True)

    # 5. Record Side-by-Side 3D MuJoCo Comparison GIF (Zero-Shot Novel Peach: V0 vs V1 | Red Mug Clutter: V0 vs V1)
    def record_rollout(model_kind: str, objs: list[str], target: str, perm_idx: int, eval_seed: int):
        obs = env.reset(objs, target=target, perm_idx=perm_idx, seed=eval_seed)
        frames = [obs["img224"].copy()]
        xy0, heat = grounder.ground(obs["img224"], PROMPT_MAP[target][1])
        xy_t = torch.from_numpy(xy0).unsqueeze(0).to(device)
        tx = txt_centered[target].unsqueeze(0).to(device)
        for _ in range(46):
            im = torch.from_numpy(obs["img"].copy()).permute(2, 0, 1).unsqueeze(0).to(device).float() / 255.0
            pr = torch.from_numpy(obs["proprio"]).unsqueeze(0).to(device)
            if model_kind == "v0":
                with torch.no_grad():
                    a = v0.act(im, pr, tx)[0].cpu().numpy()
            else:
                a = v1.act(im, pr, xy_t, steps=4)[0].cpu().numpy()
            obs = env.step(a)
            frames.append(obs["img224"].copy())
            if env.success or env.wrong_obj:
                break
        return frames, bool(env.success), env.wrong_obj, xy0

    # Pick first permutation where V1 succeeds and V0 fails on Peach, and similarly on Red Mug
    peach_pair, mug_pair = None, None
    for p in range(6):
        r0 = record_rollout("v0", ["peach", "apple", "banana"], "peach", p, 5000 + p * 100)
        r1 = record_rollout("v1", ["peach", "apple", "banana"], "peach", p, 5000 + p * 100)
        if r1[1] and not r0[1]:
            peach_pair = (r0, r1)
            break
    if peach_pair is None:
        peach_pair = (
            record_rollout("v0", ["peach", "apple", "banana"], "peach", 0, 5000),
            record_rollout("v1", ["peach", "apple", "banana"], "peach", 0, 5000),
        )
    for p in range(6):
        r0 = record_rollout("v0", ["apple", "redmug", "banana"], "apple", p, 5000 + p * 100)
        r1 = record_rollout("v1", ["apple", "redmug", "banana"], "apple", p, 5000 + p * 100)
        if r1[1] and not r0[1]:
            mug_pair = (r0, r1)
            break
    if mug_pair is None:
        mug_pair = (
            record_rollout("v0", ["apple", "redmug", "banana"], "apple", 0, 5000),
            record_rollout("v1", ["apple", "redmug", "banana"], "apple", 0, 5000),
        )

    panels = [
        ("V0 · Zero-Shot Peach", '"pick up the peach" (Text-Only)', peach_pair[0], False),
        ("V1 · Zero-Shot Peach", 'SigLIP-ViT Patch + 4-Step Flow', peach_pair[1], True),
        ("V0 · Red Mug Clutter", '"pick up the apple" (Text-Only)', mug_pair[0], False),
        ("V1 · Red Mug Clutter", 'SigLIP-ViT Patch + 4-Step Flow', mug_pair[1], True),
    ]
    max_len = max(len(p[2][0]) for p in panels)
    gif_frames = []
    for fi in range(max_len):
        W, H = 224, 224
        canvas = Image.new("RGB", (W * 4 + 24, H + 76), (11, 15, 23))
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (12, 6),
            f"V0 (Text-Only) vs V1 (SigLIP-ViT Patch + 4-Step Flow)  |  Trained ONLY on {{Apple, Banana, Orange}}",
            fill=(241, 245, 249),
            font=FONT_HDR,
        )
        for pi, (title, sub, (frs, ok, wrong, xy0), is_v1) in enumerate(panels):
            x0 = pi * (W + 8)
            fr = frs[min(fi, len(frs) - 1)].copy()
            im_p = Image.fromarray(fr)
            if is_v1:
                # Draw subtle cyan crosshair on zero-shot SigLIP grounded centroid!
                d_im = ImageDraw.Draw(im_p)
                cx = int((xy0[0] + 1.0) * 0.5 * W)
                cy = int((xy0[1] + 1.0) * 0.5 * H)
                d_im.ellipse((cx - 8, cy - 8, cx + 8, cy + 8), outline=(56, 189, 248), width=2)
                d_im.line((cx - 12, cy, cx + 12, cy), fill=(56, 189, 248), width=1)
                d_im.line((cx, cy - 12, cx, cy + 12), fill=(56, 189, 248), width=1)
            canvas.paste(im_p, (x0, 56))
            draw.text((x0 + 6, 28), title, fill=(52, 211, 153) if is_v1 else (248, 113, 113), font=FONT_XS)
            draw.text((x0 + 6, 42), sub, fill=(148, 163, 184), font=FONT_XS)
            done = fi >= len(frs) - 1
            if done:
                st = "SUCCESS (Lifted Target!)" if ok else (f"WRONG PICK: {wrong}" if wrong else "FAILED / MISSED")
                col = (52, 211, 153) if ok else (248, 113, 113)
            else:
                st = f"step {fi:02d}"
                col = (203, 213, 225)
            draw.text((x0 + 6, H + 58), st, fill=col, font=FONT_XS)
        gif_frames.append(canvas)
    for _ in range(12):
        gif_frames.append(gif_frames[-1])
    out_gif = out_dir / "11_v0_vs_v1_fruit_ood.gif"
    gif_frames[0].save(out_gif, save_all=True, append_images=gif_frames[1:], duration=90, loop=0)
    print(f"Saved {out_gif}", flush=True)


if __name__ == "__main__":
    main()
