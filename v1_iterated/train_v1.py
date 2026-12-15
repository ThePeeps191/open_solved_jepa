"""Train V1 (`PlatonicINTACTv1`: SigLIP-ViT Patch Grounding + 4-Step Tangent & Action Flow) on 40 LIBERO tasks."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
for p in (str(ROOT_DIR / "v1_iterated"), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cka_losses import OfficialSADLRegularizer, effective_rank, linear_cka, tangent_hybrid_loss
from dataset import LiberoMultiStrideDataset, SigLIPEmbedder, load_four_suite_corpus
from models_v1 import PlatonicINTACTv1


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int = 80) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))


@torch.no_grad()
def evaluate_v1(model: PlatonicINTACTv1, val_loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    mae_list, m_preds, dz_targets, h_samples, z_samples = [], [], [], [], []
    for batch in val_loader:
        av = batch["agentview"].to(device, non_blocking=True)
        wr = batch["wrist"].to(device, non_blocking=True)
        pr = batch["proprio"].to(device, non_blocking=True)
        act = batch["action"].to(device, non_blocking=True)
        prev_act = batch["prev_action"].to(device, non_blocking=True)
        txt = batch["text_emb"].to(device, non_blocking=True)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            h_seq, z_seq = model.encode_sequence(av, wr, pr)
        z0 = z_seq[:, 0].float()
        dz0 = (z_seq[:, 1] - z_seq[:, 0]).float()

        act_chunk, _, m0 = model.act_direct(av[:, 0], wr[:, 0], pr[:, 0], prev_act[:, 0], e_siglip=txt, flow_steps=4)
        mae = (act_chunk.reshape(-1, 35) - act[:, 0].float()).abs().mean().item()
        mae_list.append(mae)
        h_samples.append(h_seq[:, 0].float().cpu())
        z_samples.append(z0.cpu())
        m_preds.append(m0.float().cpu())
        dz_targets.append(dz0.cpu())

    H = torch.cat(h_samples, dim=0)
    Z = torch.cat(z_samples, dim=0)
    M = torch.cat(m_preds, dim=0)
    DZ = torch.cat(dz_targets, dim=0)
    valid = DZ.norm(dim=-1) > 1e-4
    return {
        "val_action_mae": float(np.mean(mae_list)),
        "val_tangent_cos": float(F.cosine_similarity(M[valid], DZ[valid], dim=-1).mean().item()),
        "val_tangent_cka": float(linear_cka(M, DZ).item()),
        "encoder_eff_rank": effective_rank(H),
        "projector_eff_rank": effective_rank(Z),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--train-demos", type=int, default=20)
    parser.add_argument("--val-demos", type=int, default=4)
    parser.add_argument("--seed", type=int, default=3072)
    parser.add_argument("--out-dir", type=str, default="./runs_v1")
    parser.add_argument("--siglip-model", type=str, default="")
    args = parser.parse_args()

    siglip_id = args.siglip_model
    if not siglip_id:
        local_siglip = Path("./models/siglip-base-patch16-224")
        siglip_id = str(local_siglip) if local_siglip.exists() else "google/siglip-base-patch16-224"

    seed_everything(args.seed)
    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading frozen SigLIP ({siglip_id}) & 4-suite LIBERO corpus (40 tasks)...", flush=True)
    t0 = time.time()
    siglip = SigLIPEmbedder(model_dir=siglip_id, device="cuda")
    corpus = load_four_suite_corpus(
        siglip=siglip,
        train_demos_per_task=args.train_demos,
        val_demos_per_task=args.val_demos,
    )
    del siglip
    torch.cuda.empty_cache()
    print(f"Loaded {len(corpus['train_episodes'])} train + {len(corpus['val_episodes'])} val episodes in {time.time()-t0:.1f}s", flush=True)

    train_ds = LiberoMultiStrideDataset(
        episodes=corpus["train_episodes"],
        text_emb_map=corpus["text_emb_map"],
        window_frames=6,
        chunk_steps=5,
        goal_horizon_chunks=5,
        enable_tempo_aug=True,
        samples_per_epoch=args.steps * args.batch_size,
        is_val=False,
    )
    val_ds = LiberoMultiStrideDataset(
        episodes=corpus["val_episodes"],
        text_emb_map=corpus["text_emb_map"],
        window_frames=6,
        chunk_steps=5,
        goal_horizon_chunks=5,
        enable_tempo_aug=False,
        is_val=True,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = PlatonicINTACTv1(
        proprio_dim=12,
        embed_dim=256,
        chunk_steps=5,
        single_act_dim=7,
        history_size=3,
        siglip_dim=768,
        fiber_rank=16,
        w_lex=corpus["w_lex"],
        u_act=corpus["u_act"],
        pretrained_backbone=True,
        siglip_model_id=siglip_id,
    ).to(device)

    sadl_reg = OfficialSADLRegularizer(sigreg_weight=0.08, sadl_weight=0.08).to(device)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr, weight_decay=1e-3)

    history: list[dict[str, Any]] = []
    t_start = time.time()
    model.train()
    train_iter = iter(train_loader)

    for step in range(args.steps):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        lr = cosine_lr(step, args.steps, args.lr, warmup_steps=80)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        av = batch["agentview"].to(device, non_blocking=True)
        wr = batch["wrist"].to(device, non_blocking=True)
        pr = batch["proprio"].to(device, non_blocking=True)
        gav = batch["goal_agentview"].to(device, non_blocking=True)
        gwr = batch["goal_wrist"].to(device, non_blocking=True)
        gpr = batch["goal_proprio"].to(device, non_blocking=True)
        act = batch["action"].to(device, non_blocking=True)
        prev_act = batch["prev_action"].to(device, non_blocking=True)
        rev_act = batch["rev_action"].to(device, non_blocking=True)
        txt = batch["text_emb"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        # Extract frozen SigLIP-ViT-B patches once per 0.25s window (frame 0) -> fast & grounded!
        patches_0 = model.patch_grounder.extract_patches(av[:, 0])  # [B, 196, 768]

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            h_seq, z_seq = model.encode_sequence(av, wr, pr)
            _, z_goal = model.encode_single(gav, gwr, gpr)
            z_pred = model.forward_predict(z_seq, act)
            loss_fwd = (z_pred.float() - z_seq[:, 1:].float()).square().mean()
            loss_reg = sadl_reg(h_seq, z_seq)["loss"]

            b_sz, t_len, d_dim = z_seq.shape
            tm1 = t_len - 1
            z_curr = z_seq[:, :-1].reshape(b_sz * tm1, d_dim)
            z_next = z_seq[:, 1:].reshape(b_sz * tm1, d_dim)
            a_curr = act[:, :-1].reshape(b_sz * tm1, -1)
            a_prev = prev_act[:, :-1].reshape(b_sz * tm1, -1)
            a_rev = rev_act[:, :-1].reshape(b_sz * tm1, -1)
            m_local = z_next - z_curr
            m_goal = (z_goal.detach()[:, None, :].expand(b_sz, tm1, d_dim).reshape(b_sz * tm1, d_dim) - z_curr) / 5.0
            m_rev = z_curr.detach() - z_next.detach()

            # Iteration 2: SigLIP-ViT Patch Cross-Attention Grounding [B, 256] -> broadcast across 5 sub-frames
            g_vis_0, _, _ = model.patch_grounder.ground_from_patches(patches_0, txt)
            g_vis = g_vis_0[:, None, :].expand(b_sz, tm1, d_dim).reshape(b_sz * tm1, d_dim)
            g_zero = torch.zeros_like(g_vis)

            # V0 odd-symmetric tangent anchor (CKA + Cosine + L1 + Norm)
            txt_rep = txt[:, None, :].expand(b_sz, tm1, -1).reshape(b_sz * tm1, -1)
            m_anchor, v_sem = model.tangent_anchor(z_curr, txt_rep, detach_state=True)
            t_dict = tangent_hybrid_loss(
                pred_m=m_anchor,
                target_dz=m_local.detach(),
                sem_fiber=v_sem,
                w_cos=1.0, w_l1=2.0, w_norm=1.0, w_cka=0.6, w_pair=0.5,
            )

            # Iteration 1a: 4-Step Tangent-Space Conditional Flow Matching Loss (256-D)
            tan_cond = torch.cat([z_curr.detach().float(), g_vis.float(), m_anchor.float()], dim=-1)
            loss_tan_fm = model.tangent_flow.cfm_loss(m_local.detach().float(), tan_cond)

            # Iteration 1b: 4-Step Action-Chunk Flow Matching Loss (35-D)
            # Keep physical manifold (m_local, m_goal, m_rev) strictly text-free (g_zero) so ResNet-18 SpatialSoftmax
            # preserves razor-sharp multi-object coordinates, while cond_lang fuses BOTH z_curr + m_anchor + SigLIP g_vis!
            cond_phys = model.build_action_cond(z_curr, m_local, g_zero, a_prev, prev_drop_prob=0.05)
            loss_act_phys, mae_phys = model.action_flow.cfm_loss(a_curr.float(), cond_phys)

            cond_goal = model.build_action_cond(z_curr, m_goal, g_zero, a_prev, prev_drop_prob=0.05)
            loss_act_goal, _ = model.action_flow.cfm_loss(a_curr.float(), cond_goal)

            cond_lang = model.build_action_cond(z_curr.detach(), m_anchor, g_vis, a_prev, prev_drop_prob=0.05)
            loss_act_lang, mae_lang = model.action_flow.cfm_loss(a_curr.float(), cond_lang)

            cond_rev = model.build_action_cond(z_next.detach(), m_rev, g_zero, a_curr, prev_drop_prob=0.05)
            loss_act_rev, _ = model.action_flow.cfm_loss(a_rev.float(), cond_rev)

            loss = (
                loss_fwd
                + loss_reg
                + 1.0 * t_dict["loss"]
                + 1.0 * loss_tan_fm
                + 1.0 * loss_act_phys
                + 0.6 * loss_act_goal
                + 1.5 * loss_act_lang
                + 0.35 * loss_act_rev
            )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        optimizer.step()

        if step == 0 or (step + 1) % 100 == 0 or step == args.steps - 1:
            elapsed = time.time() - t_start
            rec = {
                "step": step + 1,
                "loss": float(loss.detach().item()),
                "loss_fwd": float(loss_fwd.detach().item()),
                "loss_tan_fm": float(loss_tan_fm.detach().item()),
                "mae_lang": float(mae_lang.item()),
                "train_cos": float(t_dict["cos"].item()),
                "train_cka": float(t_dict["cka"].item()),
                "elapsed_sec": round(elapsed, 1),
            }
            history.append(rec)
            print(
                f"[V1] step {step+1:4d}/{args.steps} | loss={rec['loss']:.4f} "
                f"tan_fm={rec['loss_tan_fm']:.4f} mae={rec['mae_lang']:.4f} "
                f"cos={rec['train_cos']:.3f} cka={rec['train_cka']:.3f} ({elapsed:.1f}s)",
                flush=True,
            )

    val_metrics = evaluate_v1(model, val_loader, device=device)
    print(f"[V1] VALIDATION: {json.dumps(val_metrics)}", flush=True)

    # Save ONLY trainable weights (exclude frozen SigLIP vision weights so ckpt stays ~45 MB!)
    trainable_state = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("patch_grounder.vision.")}
    ckpt_path = out_dir / "platonic_intact_v1.pt"
    torch.save(
        {
            "mode": "platonic_intact_v1",
            "model_state": trainable_state,
            "proprio_mean": corpus["proprio_mean"],
            "proprio_std": corpus["proprio_std"],
            "w_lex": corpus["w_lex"],
            "u_act": corpus["u_act"],
            "val_metrics": val_metrics,
            "history": history,
        },
        ckpt_path,
    )
    summary = {
        "mode": "platonic_intact_v1",
        "checkpoint": str(ckpt_path),
        "val_metrics": val_metrics,
        "history": history,
        "train_time_sec": round(time.time() - t_start, 1),
    }
    (out_dir / "train_summary_v1.json").write_text(json.dumps(summary, indent=2))
    print(f"[V1] Saved checkpoint ({ckpt_path.stat().st_size/1e6:.1f} MB) in {summary['train_time_sec']}s", flush=True)


if __name__ == "__main__":
    main()
