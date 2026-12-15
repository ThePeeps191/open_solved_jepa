"""Evaluate V1 (`PlatonicINTACTv1`) on Offline Metrics + Live 3D 40-Task LIBERO MuJoCo Closed-Loop."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Safe headless EGL setup before importing robosuite / libero
os.makedirs("./.tmp_mujoco", exist_ok=True)
os.environ.setdefault("TMPDIR", "./.tmp_mujoco")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", "./.libero_cfg")
tempfile.tempdir = "./.tmp_mujoco"

_orig_fh = logging.FileHandler


class _SafeFileHandler(_orig_fh):
    def __init__(self, filename, *args, **kwargs):
        fn = str(filename)
        if fn.startswith("/tmp/"):
            fn = "./.tmp_mujoco/" + os.path.basename(fn)
        super().__init__(fn, *args, **kwargs)


logging.FileHandler = _SafeFileHandler

ROOT_DIR = Path(__file__).resolve().parent.parent
for p in (str(ROOT_DIR / "v1_iterated"), str(ROOT_DIR / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

# Optional extra site-packages via environment variable
_ALT_SP = os.environ.get("EXTRA_SITE_PACKAGES", "")
if _ALT_SP and os.path.isdir(_ALT_SP) and _ALT_SP not in sys.path:
    sys.path.append(_ALT_SP)

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from cka_losses import effective_rank, linear_cka
from dataset import (
    SUITES,
    SigLIPEmbedder,
    discover_libero_hdf5s,
    extract_proprio_from_env_obs,
    load_four_suite_corpus,
)
from models_v1 import PlatonicINTACTv1


def resolve_siglip_id(explicit: str = "") -> str:
    if explicit:
        return explicit
    local_siglip = Path("./models/siglip-base-patch16-224")
    return str(local_siglip) if local_siglip.exists() else "google/siglip-base-patch16-224"


def load_v1_model(
    ckpt_path: Path,
    device: torch.device,
    siglip_id: str = "",
) -> tuple[PlatonicINTACTv1, dict[str, Any]]:
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = PlatonicINTACTv1(
        proprio_dim=12,
        embed_dim=256,
        chunk_steps=5,
        single_act_dim=7,
        history_size=3,
        siglip_dim=768,
        fiber_rank=16,
        w_lex=payload["w_lex"],
        u_act=payload["u_act"],
        pretrained_backbone=False,
        siglip_model_id=resolve_siglip_id(siglip_id),
    ).to(device)
    missing, unexpected = model.load_state_dict(payload["model_state"], strict=False)
    # Only frozen patch_grounder.vision.* should be missing from saved trainable state
    non_vision_missing = [k for k in missing if not k.startswith("patch_grounder.vision.")]
    if non_vision_missing or unexpected:
        raise RuntimeError(f"State mismatch! missing={non_vision_missing}, unexpected={unexpected}")
    model.eval()
    return model, payload


@torch.no_grad()
def eval_v1_offline(
    model: PlatonicINTACTv1,
    corpus: dict[str, Any],
    siglip: SigLIPEmbedder,
    device: torch.device,
) -> dict[str, Any]:
    """Apples-to-apples offline evaluation matching V0's `eval_offline.py`."""
    from eval_offline import COUNTERFACTUAL_SPECS, UNSEEN_ADVERB_PAIRS

    val_eps = corpus["val_episodes"]
    catalog = corpus["task_catalog"]
    suite_tasks: dict[str, list[dict[str, Any]]] = {s: [] for s in SUITES}
    for item in catalog:
        suite_tasks[item["suite"]].append(item)
    suite_embs = {
        s: siglip.encode_texts([t["instruction"] for t in suite_tasks[s]]).to(device)
        for s in SUITES
    }

    cos_list, m_all, dz_all, h_all, z_all, r1_hits, r1_goal_hits = [], [], [], [], [], [], []
    for ep in val_eps:
        L = len(ep.actions)
        t_idxs = np.linspace(5, max(6, L - 12), num=6, dtype=int)
        t_next = np.clip(t_idxs + 5, 0, L - 1)
        av0 = torch.from_numpy(ep.agentview[t_idxs]).to(device)
        wr0 = torch.from_numpy(ep.wrist[t_idxs]).to(device)
        pr0 = torch.from_numpy(ep.proprio[t_idxs]).to(device)
        av1 = torch.from_numpy(ep.agentview[t_next]).to(device)
        wr1 = torch.from_numpy(ep.wrist[t_next]).to(device)
        pr1 = torch.from_numpy(ep.proprio[t_next]).to(device)

        h0, z0 = model.encode_single(av0, wr0, pr0)
        _, z1 = model.encode_single(av1, wr1, pr1)
        dz = (z1 - z0).float()

        patches = model.patch_grounder.extract_patches(av0)
        e_true = siglip.encode_texts([ep.instruction]).to(device).expand(len(t_idxs), -1)
        g_vis, _, _ = model.patch_grounder.ground_from_patches(patches, e_true)
        m_anchor, _ = model.tangent_anchor(z0, e_true, detach_state=True)
        tan_cond = torch.cat([z0.float(), g_vis.float(), m_anchor.float()], dim=-1)
        m_flow = model.tangent_flow.sample(tan_cond, steps=4, noise_scale=0.15)
        m_pred = 0.50 * m_flow + 0.50 * m_anchor

        valid = dz.norm(dim=-1) > 1e-4
        if valid.any():
            cos_list.extend(F.cosine_similarity(m_pred[valid], dz[valid], dim=-1).cpu().tolist())
        m_all.append(m_pred.cpu())
        dz_all.append(dz.cpu())
        h_all.append(h0.float().cpu())
        z_all.append(z0.float().cpu())

        # 10-way suite retrieval R@1
        cand_e = suite_embs[ep.suite]
        scores = []
        for k in range(cand_e.shape[0]):
            ek = cand_e[k : k + 1].expand(len(t_idxs), -1)
            gk, _, _ = model.patch_grounder.ground_from_patches(patches, ek)
            mak, _ = model.tangent_anchor(z0, ek, detach_state=True)
            tck = torch.cat([z0.float(), gk.float(), mak.float()], dim=-1)
            mfk = model.tangent_flow.sample(tck, steps=4, noise_scale=0.0)
            mk = 0.50 * mfk + 0.50 * mak
            scores.append(F.cosine_similarity(mk, dz, dim=-1).mean().item())
        hit = float(int(np.argmax(scores)) == ep.task_id)
        r1_hits.append(hit)
        if ep.suite == "libero_goal":
            r1_goal_hits.append(hit)

    M = torch.cat(m_all, dim=0)
    DZ = torch.cat(dz_all, dim=0)
    H = torch.cat(h_all, dim=0)
    Z = torch.cat(z_all, dim=0)
    alignment = {
        "val_tangent_cos": float(np.mean(cos_list)),
        "val_tangent_cka": float(linear_cka(M, DZ).item()),
        "retrieval_r1_all_suites": float(np.mean(r1_hits)),
        "retrieval_r1_libero_goal": float(np.mean(r1_goal_hits)),
        "encoder_eff_rank": effective_rank(H),
        "projector_eff_rank": effective_rank(Z),
    }

    # Counterfactual T-0 Motor Reversal (180 pairs)
    all_eps = corpus["val_episodes"] + corpus["train_episodes"][:120]
    results_by_cat, all_motor_rev, all_latent_rev = {}, [], []
    for spec in COUNTERFACTUAL_SPECS:
        e_pos, e_neg = siglip.encode_texts([spec["pos_prompt"], spec["neg_prompt"]]).to(device)
        candidates = []
        for ep in all_eps:
            if spec["key"] == "left_right":
                if ep.suite != "libero_goal":
                    continue
            elif spec["task_substr"] not in ep.instruction:
                continue
            L = len(ep.actions)
            for t in range(3, L - 6, 3):
                act_chunk = ep.actions[t : t + 5]
                mean_vel = act_chunk[:, :3].mean(axis=0)
                if float(np.linalg.norm(mean_vel)) < 0.12:
                    continue
                mf = spec["motion_filter"]
                if mf == "lift" and mean_vel[2] < 0.12:
                    continue
                if mf == "insert" and mean_vel[2] > -0.08:
                    continue
                if mf == "lateral" and abs(mean_vel[1]) < 0.12:
                    continue
                prev_chunk = ep.actions[t - 5 : t] if t >= 5 else np.zeros((5, 7), dtype=np.float32)
                candidates.append((ep, t, act_chunk.reshape(-1), prev_chunk.reshape(-1)))
        if len(candidates) > 30:
            idxs = np.linspace(0, len(candidates) - 1, num=30, dtype=int)
            candidates = [candidates[i] for i in idxs]

        motor_hits, latent_hits, act_cos_list = [], [], []
        for ep, t, gt_act, prev_act in candidates:
            av = torch.from_numpy(ep.agentview[t : t + 1]).to(device)
            wr = torch.from_numpy(ep.wrist[t : t + 1]).to(device)
            pr = torch.from_numpy(ep.proprio[t : t + 1]).to(device)
            pa = torch.from_numpy(prev_act[None, :]).to(device)
            torch.manual_seed(0)
            act_pos, _, m_pos = model.act_direct(av, wr, pr, pa, e_siglip=e_pos[None, :])
            torch.manual_seed(0)
            act_neg, _, m_neg = model.act_direct(av, wr, pr, pa, e_siglip=e_neg[None, :])
            vp = act_pos[0, :, :6].reshape(-1).float()
            vn = act_neg[0, :, :6].reshape(-1).float()
            v_gt = torch.from_numpy(gt_act.reshape(5, 7)[:, :6].reshape(-1)).to(device).float()
            lat_cos = F.cosine_similarity(m_pos.float(), m_neg.float(), dim=-1).item()
            act_cos = F.cosine_similarity(vp[None], vn[None], dim=-1).item()
            v_ref = vp if spec["key"] == "left_right" else v_gt
            motor_hits.append(float((torch.dot(vn, v_ref).item() < 0.0) and (act_cos < 0.0)))
            latent_hits.append(float(lat_cos < 0.0))
            act_cos_list.append(act_cos)

        results_by_cat[spec["key"]] = {
            "label": spec["name"],
            "n": len(motor_hits),
            "motor_reversal_rate": float(np.mean(motor_hits)) if motor_hits else 0.0,
            "latent_reversal_rate": float(np.mean(latent_hits)) if latent_hits else 0.0,
            "mean_pos_neg_action_cos": float(np.mean(act_cos_list)) if act_cos_list else 0.0,
        }
        all_motor_rev.extend(motor_hits)
        all_latent_rev.extend(latent_hits)

    # Unseen Adverb Scaling (160 trials)
    by_task: dict[int, Any] = {}
    for ep in val_eps:
        if ep.global_task_id not in by_task:
            by_task[ep.global_task_id] = ep
    adv_hits, spd_ratios = [], []
    for tid in sorted(by_task.keys()):
        ep = by_task[tid]
        t = min(15, max(2, len(ep.actions) // 4))
        av = torch.from_numpy(ep.agentview[t : t + 1]).to(device)
        wr = torch.from_numpy(ep.wrist[t : t + 1]).to(device)
        pr = torch.from_numpy(ep.proprio[t : t + 1]).to(device)
        pa = torch.from_numpy(
            ep.actions[t - 5 : t].reshape(1, -1) if t >= 5 else np.zeros((1, 35), dtype=np.float32)
        ).to(device)
        e_base = siglip.encode_texts([ep.instruction]).to(device)
        torch.manual_seed(0)
        act_base, _, _ = model.act_direct(av, wr, pr, pa, e_siglip=e_base)
        v_base = act_base[0, :, :6].reshape(-1).float()
        for fast_adv, slow_adv in UNSEEN_ADVERB_PAIRS:
            e_fast, e_slow = siglip.encode_texts([fast_adv + ep.instruction, slow_adv + ep.instruction]).to(device)
            torch.manual_seed(0)
            act_fast, _, _ = model.act_direct(av, wr, pr, pa, e_siglip=e_fast[None])
            torch.manual_seed(0)
            act_slow, _, _ = model.act_direct(av, wr, pr, pa, e_siglip=e_slow[None])
            v_fast = act_fast[0, :, :6].reshape(-1).float()
            v_slow = act_slow[0, :, :6].reshape(-1).float()
            dir_ok = (
                F.cosine_similarity(v_fast[None], v_base[None]).item() > 0.70
                and F.cosine_similarity(v_slow[None], v_base[None]).item() > 0.70
            )
            adv_hits.append(float(dir_ok and (v_fast.norm().item() > 1.03 * v_slow.norm().item())))
            spd_ratios.append(v_fast.norm().item() / max(v_slow.norm().item(), 1e-5))

    return {
        "alignment": alignment,
        "counterfactual_reversal": {
            "overall_motor_reversal_rate": float(np.mean(all_motor_rev)),
            "overall_latent_reversal_rate": float(np.mean(all_latent_rev)),
            "categories": results_by_cat,
        },
        "unseen_adverb_scaling": {
            "unseen_adverb_scaling_accuracy": float(np.mean(adv_hits)),
            "mean_fast_to_slow_motor_speed_ratio": float(np.mean(spd_ratios)),
            "num_trials": len(adv_hits),
        },
    }


@torch.no_grad()
def eval_v1_mujoco(
    model: PlatonicINTACTv1,
    payload: dict[str, Any],
    siglip: SigLIPEmbedder,
    by_suite_files: dict[str, list[str]],
    episodes_per_task: int,
    device: torch.device,
    target_suites: list[str] | None = None,
) -> dict[str, Any]:
    """Live 3D LIBERO MuJoCo Closed-Loop Evaluation matching V0's exact protocol (held-out demos 20..22)."""
    from libero.libero import benchmark
    from eval_mujoco import make_task_env, match_hdf5_for_task, reset_env_done

    suites_to_run = target_suites or SUITES
    p_mean = payload["proprio_mean"]
    p_std = payload["proprio_std"]
    out: dict[str, Any] = {"suites": {}, "per_task": []}

    for suite in suites_to_run:
        b = benchmark.get_benchmark_dict()[suite]()
        max_steps = 320 if suite == "libero_10" else 230
        suite_hits, suite_lat = [], []

        for tid in range(b.get_num_tasks()):
            task = b.get_task(tid)
            hdf_path = match_hdf5_for_task(task, by_suite_files[suite])
            env = make_task_env(task, resolution=128)
            e_task = siglip.encode_texts([task.language.strip()]).to(device)

            init_states = []
            with h5py.File(hdf_path, "r") as hf:
                demo_keys = sorted(list(hf["data"].keys()), key=lambda k: int(k.split("_")[-1]))
                for dk in demo_keys[20 : 20 + episodes_per_task]:
                    init_states.append(hf["data"][dk]["states"][0])

            task_hits = []
            for ep_i, st0 in enumerate(init_states):
                env.reset()
                reset_env_done(env)
                obs = env.set_init_state(st0)
                reset_env_done(env)
                for _ in range(3):
                    obs, _, _, _ = env.step(np.zeros(7, dtype=np.float64))

                prev_chunk = np.zeros((1, 35), dtype=np.float32)
                executed_buf: list[np.ndarray] = []
                lat_ms: list[float] = []
                succeeded = False

                for step in range(max_steps):
                    if step % 5 == 0:
                        av = np.transpose(obs["agentview_image"], (2, 0, 1))[None]
                        wr = np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1))[None]
                        pr_norm = ((extract_proprio_from_env_obs(obs) - p_mean) / p_std)[None]
                        if executed_buf:
                            recent = np.stack(executed_buf[-5:], axis=0)
                            pc = np.zeros((5, 7), dtype=np.float32)
                            pc[-len(recent) :] = recent
                            prev_chunk = pc.reshape(1, 35)
                        t0 = time.perf_counter()
                        act_chunk, _, _ = model.act_direct(
                            torch.from_numpy(av).to(device),
                            torch.from_numpy(wr).to(device),
                            torch.from_numpy(pr_norm).to(device),
                            torch.from_numpy(prev_chunk).to(device),
                            e_siglip=e_task,
                            flow_steps=4,
                        )
                        torch.cuda.synchronize(device)
                        lat_ms.append((time.perf_counter() - t0) * 1000.0)
                        cur_plan = act_chunk[0].cpu().numpy()

                    action = cur_plan[step % 5].astype(np.float64)
                    executed_buf.append(action.astype(np.float32))
                    reset_env_done(env)
                    obs, _, _, _ = env.step(action)
                    if env.check_success():
                        succeeded = True
                        break

                task_hits.append(float(succeeded))
                if lat_ms:
                    suite_lat.append(float(np.mean(lat_ms)))

            sr = float(np.mean(task_hits))
            suite_hits.extend(task_hits)
            out["per_task"].append({"suite": suite, "task_id": tid, "language": task.language, "sr": sr})
            print(f"[V1 {suite} task {tid}/9] SR={sr*100:.0f}% | lat={np.mean(suite_lat):.2f}ms ({task.language})", flush=True)
            env.close()

        out["suites"][suite] = {
            "sr": float(np.mean(suite_hits)),
            "n_episodes": len(suite_hits),
            "mean_plan_latency_ms": float(np.mean(suite_lat)),
        }
        print(f"=== V1 SUITE SUMMARY {suite}: {out['suites'][suite]['sr']*100:.1f}% ({out['suites'][suite]['mean_plan_latency_ms']:.2f} ms) ===", flush=True)

    out["overall_macro_sr"] = float(np.mean([out["suites"][s]["sr"] for s in suites_to_run]))
    return {"platonic_intact_v1": out}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="./runs_v1/platonic_intact_v1.pt")
    parser.add_argument("--mode", type=str, choices=["offline", "mujoco", "both"], default="mujoco")
    parser.add_argument("--suites", type=str, default="")
    parser.add_argument("--episodes-per-task", type=int, default=3)
    parser.add_argument("--out-file", type=str, default="./runs_v1/v1_mujoco_closedloop.json")
    parser.add_argument("--siglip-model", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda")
    siglip_id = resolve_siglip_id(args.siglip_model)
    siglip = SigLIPEmbedder(model_dir=siglip_id, device="cuda")
    model, payload = load_v1_model(Path(args.ckpt), device=device, siglip_id=siglip_id)

    if args.mode in ("offline", "both"):
        corpus = load_four_suite_corpus(siglip=siglip, train_demos_per_task=20, val_demos_per_task=4)
        off_res = {"platonic_intact_v1": eval_v1_offline(model, corpus, siglip, device)}
        off_path = Path(args.out_file) if args.mode == "offline" else (Path(args.ckpt).parent / "v1_offline_eval.json")
        off_path.write_text(json.dumps(off_res, indent=2))
        print(f"Saved V1 offline eval to {off_path}:\n{json.dumps(off_res, indent=2)}", flush=True)

    if args.mode in ("mujoco", "both"):
        by_suite_files = discover_libero_hdf5s()
        target_suites = [s.strip() for s in args.suites.split(",") if s.strip()] or None
        cl_res = eval_v1_mujoco(model, payload, siglip, by_suite_files, args.episodes_per_task, device, target_suites)
        out_path = Path(args.out_file)
        out_path.write_text(json.dumps(cl_res, indent=2))
        print(f"Saved V1 MuJoCo eval to {out_path}!", flush=True)


if __name__ == "__main__":
    main()
