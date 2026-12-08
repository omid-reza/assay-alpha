"""GRPO post-training of the alpha miner: our own loop on transformers + PEFT (LoRA), one GPU.

We do not use TRL: TRL 1.19 requires pyarrow >= 21 (through `datasets`), which Compute Canada provides only
as a module. This loop needs torch, transformers and peft only, and it is short enough to read and audit:

  every step
    1. sample `tasks_per_step` training tasks (seed formula x one-year window, 2010-2018)
    2. for each task sample `group` completions from the policy (QuantEvolver's seeded prompt, unchanged)
    3. score them with the RewardBridge: DSL check -> ledger (role "train") -> score; invalid = -1
    4. advantage of each completion: (reward - group mean) / (group std + eps)    [scale_rewards="group"]
       or (reward - group mean)                                                   [scale_rewards="none"]
    5. one optimizer step on the LoRA weights with the loss
         sum over completion tokens of [ -A * ratio + beta * KL_k3(policy || reference) ] / all completion tokens
       ratio = exp(logp - logp.detach()): equal to 1, with the gradient of logp (one update per batch, so
       the batch is always on-policy). The reference policy is the same model with the LoRA adapter
       switched off, so it needs no extra memory.

Logs (one folder per run under out_dir): config.json, steps.jsonl (one line per step), rollouts.jsonl
(every completion with its reward), monitor.jsonl (held-out tasks 2019-2020, scored before training and
every `monitor_every` steps), and LoRA adapters every `save_every` steps.

Usage (one GPU):
  python -m assay.miner.grpo --model Qwen/Qwen3-1.7B --market data/synth/salted_ic0.03_s1 \
      --answer-key "neg(ts_std(returns(20)))" --steps 100
"""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch

from assay.miner.prompts import build_messages, chat_text
from assay.miner.tasks import Task, read_tasks, volatility_level_calls

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass
class GRPOConfig:
    model: str = "Qwen/Qwen3-1.7B"
    market: str = ""                  # folder of a synthetic market; "" = the real market (ledger data_dir)
    ledger: str = "configs/ledger.yaml"
    tasks: str = "outputs/tasks/task_bank.jsonl"
    out_dir: str = "outputs/grpo"
    run_name: str = ""
    answer_key: str = ""              # formula to score on the monitor tasks as a reference ("" = none)
    steps: int = 100
    tasks_per_step: int = 8
    group: int = 16
    max_new_tokens: int = 96
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0                    # 0 = off: sample from the policy itself
    lr: float = 2e-5
    beta: float = 0.02                # weight of the KL penalty to the reference policy (0 = none)
    scale_rewards: str = "group"      # "group" (GRPO) or "none" (Dr. GRPO)
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    micro_batch: int = 8              # sequences per forward/backward pass
    grad_clip: float = 1.0
    gradient_checkpointing: bool = True
    workers: int = 8                  # reward worker processes
    monitor_every: int = 10
    monitor_group: int = 8
    save_every: int = 50
    seed: int = 0


# ---------------------------------------------------------------------------------- pure helpers (tested)
def completion_mask(completions: torch.Tensor, eos_ids: set[int]) -> torch.Tensor:
    """True for each generated token up to and including the first end-of-sequence token."""
    is_eos = torch.zeros_like(completions, dtype=torch.bool)
    for e in eos_ids:
        is_eos |= completions == e
    C = completions.shape[1]
    first = torch.where(is_eos.any(1), is_eos.int().argmax(1), torch.full_like(completions[:, 0], C))
    return torch.arange(C, device=completions.device)[None, :] <= first[:, None]


def group_advantages(rewards: torch.Tensor, scale: str = "group", eps: float = 1e-4) -> torch.Tensor:
    """rewards [groups, G] -> advantages [groups, G]."""
    centred = rewards - rewards.mean(1, keepdim=True)
    if scale == "none":
        return centred
    if scale == "group":
        return centred / (rewards.std(1, keepdim=True, unbiased=False) + eps)
    raise ValueError(f"unknown scale_rewards {scale!r}")


def token_logprobs(model, prompt_ids: torch.Tensor, completions: torch.Tensor, mask: torch.Tensor,
                   temperature: float = 1.0) -> torch.Tensor:
    """Log-probability of each completion token given the prompt: [n, C]."""
    n, C = completions.shape
    ids = torch.cat([prompt_ids.expand(n, -1), completions], dim=1)
    attn = torch.cat([torch.ones_like(prompt_ids.expand(n, -1)), mask.long()], dim=1)
    logits = model(input_ids=ids, attention_mask=attn, logits_to_keep=C + 1, use_cache=False).logits
    logits = logits[:, :-1, :].float() / temperature
    return logits.gather(-1, completions[..., None]).squeeze(-1) - torch.logsumexp(logits, dim=-1)


# ---------------------------------------------------------------------------------- trainer
class GRPOTrainer:
    def __init__(self, cfg: GRPOConfig, model=None, tokenizer=None, scorer=None, tasks: list[Task] | None = None):
        self.cfg = cfg
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        self.rng = random.Random(cfg.seed)

        all_tasks = tasks if tasks is not None else read_tasks(cfg.tasks)
        self.train_tasks = [t for t in all_tasks if t.split == "train"]
        self.monitor_tasks = [t for t in all_tasks if t.split == "monitor"]

        # reward workers first (spawned processes), then the model on the GPU
        self.bridge = None
        if scorer is None:
            from assay.miner.reward import RewardBridge
            self.bridge = RewardBridge(cfg.ledger, market_dir=cfg.market or None,
                                       market_name=None if cfg.market else "real", workers=cfg.workers)
            scorer = self.bridge.score_detailed
        self.scorer = scorer
        market_name = Path(cfg.market).name if cfg.market else "real"
        self.run_name = cfg.run_name or (f"{cfg.model.split('/')[-1]}-{market_name}-s{cfg.seed}-"
                                         f"{time.strftime('%Y%m%d-%H%M%S')}")
        self.dir = Path(cfg.out_dir) / self.run_name
        self.dir.mkdir(parents=True, exist_ok=True)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(cfg.model)
            model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=torch.bfloat16).to(self.device)
        self.tokenizer = tokenizer
        self.base_revision = getattr(model.config, "_commit_hash", None)

        from peft import LoraConfig, get_peft_model
        lora = LoraConfig(task_type="CAUSAL_LM", r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
                          lora_dropout=cfg.lora_dropout, target_modules=LORA_TARGETS)
        self.model = get_peft_model(model, lora)
        self.device = next(self.model.parameters()).device   # inputs follow the model (GPU in training, CPU in tests)
        if cfg.gradient_checkpointing:
            self.model.enable_input_require_grads()
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.params, lr=cfg.lr, weight_decay=0.0)

        eos = getattr(self.model.generation_config, "eos_token_id", None)
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tokenizer.eos_token_id}
        self.eos_ids = {e for e in eos if e is not None}
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

        self._write_config()

    # ------------------------------------------------------------------ logging
    def _write_config(self) -> None:
        import transformers
        try:
            import peft
            peft_version = peft.__version__
        except Exception:
            peft_version = None
        n_train = sum(p.numel() for p in self.params)
        info = {"config": asdict(self.cfg), "run_name": self.run_name, "base_revision": self.base_revision,
                "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                             "peft": peft_version},
                "trainable_params": n_train, "train_tasks": len(self.train_tasks),
                "monitor_tasks": len(self.monitor_tasks), "eos_ids": sorted(self.eos_ids)}
        (self.dir / "config.json").write_text(json.dumps(info, indent=2))
        print(f"run {self.run_name}: {n_train / 1e6:.1f}M trainable LoRA parameters, "
              f"{len(self.train_tasks)} train / {len(self.monitor_tasks)} monitor tasks -> {self.dir}", flush=True)

    def _append(self, name: str, rows: list[dict]) -> None:
        with (self.dir / name).open("a") as fh:
            for r in rows:
                fh.write(json.dumps(r, default=float) + "\n")

    # ------------------------------------------------------------------ sampling
    def prompt_ids(self, task: Task) -> torch.Tensor:
        messages = build_messages("seeded_ocd", seed_expr=task.seed_expr, hints=False)
        text = chat_text(self.tokenizer, messages)
        enc = self.tokenizer([text], return_tensors="pt", add_special_tokens=False)
        return enc.to(self.device)["input_ids"]

    @torch.no_grad()
    def sample(self, prompt: torch.Tensor, n: int):
        self.model.eval()
        out = self.model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt), do_sample=True,
                                  temperature=self.cfg.temperature, top_p=self.cfg.top_p, top_k=self.cfg.top_k,
                                  max_new_tokens=self.cfg.max_new_tokens, num_return_sequences=n,
                                  pad_token_id=self.pad_id)
        comp = out[:, prompt.shape[1]:]
        mask = completion_mask(comp, self.eos_ids)
        texts = [self.tokenizer.decode(c[m], skip_special_tokens=True) for c, m in zip(comp, mask)]
        return comp, mask, texts

    def rollout(self, tasks: list[Task], n: int):
        groups = []
        for t in tasks:
            p = self.prompt_ids(t)
            comp, mask, texts = self.sample(p, n)
            groups.append({"task": t, "prompt": p, "comp": comp, "mask": mask, "texts": texts})
        from assay.miner.reward import Window
        flat_texts = [x for g in groups for x in g["texts"]]
        windows = [Window(g["task"].start, g["task"].end) for g in groups for _ in g["texts"]]
        ids = [g["task"].task_id for g in groups for _ in g["texts"]]
        details = self.scorer(flat_texts, windows, ids)
        for i, g in enumerate(groups):
            g["details"] = details[i * n:(i + 1) * n]
            g["rewards"] = torch.tensor([d["reward"] for d in g["details"]], dtype=torch.float32)
        return groups

    # ------------------------------------------------------------------ one training step
    def train_step(self, step: int) -> dict:
        cfg = self.cfg
        t0 = time.time()
        tasks = self.rng.sample(self.train_tasks, min(cfg.tasks_per_step, len(self.train_tasks)))
        self.model.eval()
        t_gen = time.time()
        groups = self.rollout(tasks, cfg.group)
        t_gen = time.time() - t_gen  # includes reward scoring; reward time is measured inside below
        rewards = torch.stack([g["rewards"] for g in groups])                 # [tasks, G]
        adv = group_advantages(rewards, cfg.scale_rewards)
        total_tokens = sum(int(g["mask"].sum()) for g in groups)

        t_train = time.time()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        kl_sum, loss_sum = 0.0, 0.0
        for gi, g in enumerate(groups):
            if cfg.beta == 0 and float(adv[gi].abs().max()) == 0.0:
                continue                                                        # no gradient from this group
            for s in range(0, cfg.group, cfg.micro_batch):
                comp = g["comp"][s:s + cfg.micro_batch]
                mask = g["mask"][s:s + cfg.micro_batch].to(comp.device)
                a = adv[gi, s:s + cfg.micro_batch].to(comp.device)
                logp = token_logprobs(self.model, g["prompt"], comp, mask, cfg.temperature)
                per_tok = -a[:, None] * torch.exp(logp - logp.detach())
                if cfg.beta > 0:
                    with torch.no_grad(), self.model.disable_adapter():
                        ref = token_logprobs(self.model, g["prompt"], comp, mask, cfg.temperature)
                    d = ref - logp
                    kl = torch.exp(d) - d - 1.0
                    per_tok = per_tok + cfg.beta * kl
                    kl_sum += float((kl.detach() * mask).sum())
                loss = (per_tok * mask).sum() / max(total_tokens, 1)
                loss.backward()
                loss_sum += float(loss.detach())
        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.params, cfg.grad_clip))
        self.optimizer.step()
        t_train = time.time() - t_train

        # ---- logs
        flat = [d for g in groups for d in g["details"]]
        valid = [d for d in flat if d["kind"] == "ok"]
        rows = []
        for g, a_row in zip(groups, adv):
            for d, a, text in zip(g["details"], a_row.tolist(), g["texts"]):
                rows.append({"step": step, "split": "train", "task_id": g["task"].task_id, "expr": d["expr"],
                             "kind": d["kind"], "reward": d["reward"], "rank_ic": d.get("rank_ic"),
                             "advantage": a, "text": text})
        self._append("rollouts.jsonl", rows)
        best = max(flat, key=lambda d: d["reward"])
        summary = {
            "step": step,
            "reward_mean": float(rewards.mean()), "reward_max": float(rewards.max()),
            "valid_rate": len(valid) / len(flat),
            "valid_reward_mean": float(np.mean([d["reward"] for d in valid])) if valid else None,
            "distinct_valid": len({" ".join(d["expr"].split()) for d in valid}),
            "groups_with_signal": int((rewards.std(1) > 1e-9).sum()),
            "vol_level_share": (sum(bool(volatility_level_calls(d["expr"])) for d in valid) / len(valid)
                                if valid else 0.0),
            "best_expr": best["expr"], "best_reward": best["reward"],
            "loss": loss_sum, "kl": kl_sum / max(total_tokens, 1), "grad_norm": grad_norm,
            "completion_tokens": total_tokens, "sec_rollout": t_gen, "sec_train": t_train,
            "sec_step": time.time() - t0,
        }
        self._append("steps.jsonl", [summary])
        print(f"step {step:4d} | reward {summary['reward_mean']:+.3f} (max {summary['reward_max']:+.3f}) | "
              f"valid {summary['valid_rate']:.0%} | distinct {summary['distinct_valid']:3d} | "
              f"vol-level {summary['vol_level_share']:.0%} | kl {summary['kl']:.4f} | "
              f"rollout {t_gen:.0f}s train {t_train:.0f}s | best {best['reward']:+.3f} {best['expr'][:60]}",
              flush=True)
        return summary

    # ------------------------------------------------------------------ held-out monitor
    def monitor(self, step: int) -> dict:
        if not self.monitor_tasks:
            return {}
        t0 = time.time()
        groups = self.rollout(self.monitor_tasks, self.cfg.monitor_group)
        flat = [d for g in groups for d in g["details"]]
        valid = [d for d in flat if d["kind"] == "ok"]
        rows = [{"step": step, "split": "monitor", "task_id": g["task"].task_id, "expr": d["expr"], "kind": d["kind"],
                 "reward": d["reward"], "rank_ic": d.get("rank_ic"), "text": text}
                for g in groups for d, text in zip(g["details"], g["texts"])]
        self._append("rollouts.jsonl", rows)
        summary = {
            "step": step,
            "reward_mean": float(np.mean([d["reward"] for d in flat])),
            "valid_rate": len(valid) / len(flat),
            "valid_reward_mean": float(np.mean([d["reward"] for d in valid])) if valid else None,
            "best_per_task_mean": float(np.mean([max(d["reward"] for d in g["details"]) for g in groups])),
            "vol_level_share": (sum(bool(volatility_level_calls(d["expr"])) for d in valid) / len(valid)
                                if valid else 0.0),
            "seconds": time.time() - t0,
        }
        self._append("monitor.jsonl", [summary])
        print(f"monitor @ step {step}: reward {summary['reward_mean']:+.3f} | valid {summary['valid_rate']:.0%} | "
              f"valid-only {summary['valid_reward_mean'] if summary['valid_reward_mean'] is None else round(summary['valid_reward_mean'], 3)} | "
              f"best per task {summary['best_per_task_mean']:+.3f} | vol-level {summary['vol_level_share']:.0%}",
              flush=True)
        return summary

    def answer_key_reference(self) -> None:
        if not (self.cfg.answer_key and self.monitor_tasks):
            return
        from assay.miner.reward import Window
        text = f"<expr>{self.cfg.answer_key}</expr>"
        det = self.scorer([text] * len(self.monitor_tasks), [Window(t.start, t.end) for t in self.monitor_tasks],
                          [f"answer-key:{t.task_id}" for t in self.monitor_tasks])
        ref = float(np.mean([d["reward"] for d in det]))
        self._append("monitor.jsonl", [{"step": None, "answer_key": self.cfg.answer_key, "reward_mean": ref}])
        print(f"answer key {self.cfg.answer_key}: reward {ref:+.3f} on the monitor tasks", flush=True)

    def save(self, tag: str) -> None:
        self.model.save_pretrained(self.dir / f"adapter_{tag}")

    def train(self) -> None:
        self.answer_key_reference()
        self.monitor(0)
        for step in range(1, self.cfg.steps + 1):
            self.train_step(step)
            if step % self.cfg.monitor_every == 0 or step == self.cfg.steps:
                self.monitor(step)
            if step % self.cfg.save_every == 0 or step == self.cfg.steps:
                self.save(f"step{step}")

    def close(self) -> None:
        if self.bridge is not None:
            self.bridge.close()


def parse_args(argv=None) -> GRPOConfig:
    ap = argparse.ArgumentParser(description="GRPO post-training of the alpha miner")
    for f in fields(GRPOConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.type in (bool, "bool"):
            ap.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=f.default)
        else:
            ap.add_argument(flag, type=type(f.default), default=f.default)
    return GRPOConfig(**vars(ap.parse_args(argv)))


def main(argv=None) -> None:
    cfg = parse_args(argv)
    trainer = GRPOTrainer(cfg)
    try:
        trainer.train()
    finally:
        trainer.close()


if __name__ == "__main__":
    main()