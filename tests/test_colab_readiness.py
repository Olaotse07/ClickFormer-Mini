"""Verification tests for fast vectorized TDT loss parity and Colab disconnect-safe resume."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import yaml

from clickformer.model.clickformer_mini import ClickFormerConfig, ClickFormerMini
from clickformer.model.tdt_head import tdt_loss_batched, tdt_loss_reference
from clickformer.train.trainer import (
    ClickFormerTrainer,
    _resolve_resume_path,
    build_model_from_yaml,
)


def test_tdt_loss_batched_matches_reference_value_and_grads() -> None:
    torch.manual_seed(0)
    bsz, t_max, u_max, vocab, durs = 3, 11, 4, 9, (0, 1, 2, 3, 4)

    tok_ref = torch.randn(bsz, t_max, u_max + 1, vocab, dtype=torch.float64, requires_grad=True)
    dur_ref = torch.randn(bsz, t_max, u_max + 1, len(durs), dtype=torch.float64, requires_grad=True)
    tok_fast = tok_ref.detach().clone().requires_grad_(True)
    dur_fast = dur_ref.detach().clone().requires_grad_(True)

    # Mixed batch: normal clip, shorter clip, and empty-target U=0 noise clip!
    targets = torch.tensor([[2, 5, 3, 7], [4, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.long)
    in_lens = torch.tensor([11, 7, 9], dtype=torch.long)
    tgt_lens = torch.tensor([4, 2, 0], dtype=torch.long)

    l_ref = tdt_loss_reference(tok_ref, dur_ref, targets, in_lens, tgt_lens, durations=durs)
    l_fast = tdt_loss_batched(tok_fast, dur_fast, targets, in_lens, tgt_lens, durations=durs)

    assert torch.allclose(l_fast, l_ref, atol=1e-6, rtol=1e-6), f"{l_fast.item()} vs {l_ref.item()}"
    l_ref.backward()
    l_fast.backward()
    assert torch.allclose(tok_fast.grad, tok_ref.grad, atol=1e-6, rtol=1e-6)
    assert torch.allclose(dur_fast.grad, dur_ref.grad, atol=1e-6, rtol=1e-6)

    # Per-sample reduction="none" parity
    v_ref = tdt_loss_reference(tok_ref.detach(), dur_ref.detach(), targets, in_lens, tgt_lens, durations=durs, reduction="none")
    v_fast = tdt_loss_batched(tok_fast.detach(), dur_fast.detach(), targets, in_lens, tgt_lens, durations=durs, reduction="none")
    assert torch.allclose(v_fast, v_ref, atol=1e-6, rtol=1e-6)


def test_tdt_loss_batched_gradcheck() -> None:
    torch.manual_seed(7)
    durs = (0, 1, 2)
    tok = torch.randn(2, 5, 3, 6, dtype=torch.float64, requires_grad=True)
    dur = torch.randn(2, 5, 3, len(durs), dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([[2, 4], [0, 0]], dtype=torch.long)
    in_lens = torch.tensor([5, 3], dtype=torch.long)
    tgt_lens = torch.tensor([2, 0], dtype=torch.long)

    def _fn(t_in: torch.Tensor, d_in: torch.Tensor) -> torch.Tensor:
        return tdt_loss_batched(t_in, d_in, targets, in_lens, tgt_lens, durations=durs)

    assert torch.autograd.gradcheck(_fn, (tok, dur), eps=1e-6, atol=1e-4)


def test_atomic_backup_and_colab_disconnect_resume(tmp_path: Path) -> None:
    local_dir = tmp_path / "local_ckpt"
    drive_dir = tmp_path / "drive_backup"

    cfg: dict[str, object] = {
        "freeze_backbone": False,
        "freeze_cnn_frontend": True,
        "training": {"max_steps": 100, "lr_backbone": 1e-4, "lr_new_modules": 5e-4},
    }
    m1 = ClickFormerMini(ClickFormerConfig.tiny_for_tests(vocab_size=32))
    t1 = ClickFormerTrainer(m1, cfg, output_dir=local_dir, backup_dir=drive_dir, device=torch.device("cpu"))
    t1.global_step = 42
    t1.save_checkpoint("latest.pt")

    assert (local_dir / "latest.pt").exists()
    assert (drive_dir / "latest.pt").exists()

    # Simulate Colab wiping local `/content` disk -> `auto` must recover cleanly from Drive backup!
    (local_dir / "latest.pt").unlink()
    found = _resolve_resume_path("auto", local_dir, drive_dir)
    assert found == drive_dir / "latest.pt"

    m2 = ClickFormerMini(ClickFormerConfig.tiny_for_tests(vocab_size=32))
    t2 = ClickFormerTrainer(m2, cfg, output_dir=local_dir, backup_dir=drive_dir, device=torch.device("cpu"))
    restored_step = t2.resume_from_checkpoint(found)
    assert restored_step == 42
    assert t2.global_step == 42
    assert torch.equal(m1.click_cnn.proj.weight, m2.click_cnn.proj.weight)


def test_colab_notebook_is_valid_json() -> None:
    nb_path = Path("notebooks/clickformer_colab.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8
    # Verify Drive backup and resume hooks appear cleanly in the notebook
    full_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "--init-from-omniasr" in full_src
    assert "--resume auto" in full_src
    assert "--backup-dir" in full_src


def test_ddp_forward_with_gradient_checkpointing_and_balanced_yaml() -> None:
    cfg = ClickFormerConfig.tiny_for_tests(vocab_size=32)
    cfg.gradient_checkpointing = True
    model = ClickFormerMini(cfg)
    model.train()

    wav = torch.randn(2, 1, 6400)
    in_lens = torch.tensor([6400, 4800], dtype=torch.long)
    targets = torch.tensor([[4, 7, 9], [0, 0, 0]], dtype=torch.long)
    tgt_lens = torch.tensor([3, 0], dtype=torch.long)

    out = model(wav, input_lengths=in_lens, chunk_size_frames=16, targets=targets)
    assert "tdt_token_logits" in out and "tdt_duration_logits" in out
    loss = tdt_loss_batched(
        out["tdt_token_logits"],
        out["tdt_duration_logits"],
        targets,
        out["output_lengths"],
        tgt_lens,
        durations=cfg.tdt_durations,
    )
    loss.backward()
    assert model.layers[0].attention.q_proj.weight.grad is not None
    assert torch.isfinite(model.layers[0].attention.q_proj.weight.grad).all()

    bal_cfg = yaml.safe_load(Path("configs/train_balanced_v1.yaml").read_text(encoding="utf-8"))
    assert bal_cfg["training"]["max_steps"] == 35000
    assert bal_cfg["training"]["diagnostic_stop_step"] == 4000
    bal_model = build_model_from_yaml(bal_cfg)
    assert bal_model.config.gradient_checkpointing is True
