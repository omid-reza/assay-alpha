"""Tests for the GRPO loop, on a tiny randomly initialised Qwen3 model (CPU, no download, no GPU).

Run from the project root:
  PYTHONPATH=src python -m pytest tests/test_grpo.py -q
"""
from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

from transformers import BatchEncoding  # noqa: E402

from assay.miner.grpo import (GRPOConfig, GRPOTrainer, completion_mask, group_advantages,  # noqa: E402
                              parse_args, token_logprobs)
from assay.miner.tasks import Task  # noqa: E402

EOS, PAD = 256, 257


class ByteTokenizer:
    """Minimal stand-in for a chat tokenizer: one token per byte, plus end and padding tokens."""

    eos_token_id = EOS
    pad_token_id = PAD

    seen: dict = {}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        assert kwargs.get("enable_thinking") is False and not tokenize
        ByteTokenizer.seen["template"] = kwargs
        text = "".join(f"<{m['role']}>{m['content'][-300:]}" for m in messages)     # keep the test prompt short
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, texts, return_tensors="pt", add_special_tokens=True):
        ByteTokenizer.seen["add_special_tokens"] = add_special_tokens
        ids = [list(t.encode("utf-8")) for t in texts]
        return BatchEncoding({"input_ids": torch.tensor(ids), "attention_mask": torch.ones(len(ids), len(ids[0]),
                                                                                            dtype=torch.long)})

    def decode(self, ids, skip_special_tokens=True):
        return bytes(int(i) for i in ids if int(i) < 256).decode("utf-8", errors="replace")


def tiny_model():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    cfg = Qwen3Config(vocab_size=258, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=2048,
                      eos_token_id=EOS, pad_token_id=PAD, bos_token_id=EOS, tie_word_embeddings=False)
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(cfg)
    model.generation_config.eos_token_id = EOS
    model.generation_config.pad_token_id = PAD
    return model


def fake_scorer(texts, windows, task_ids):
    """Reward that differs inside every group: number of distinct bytes in the text, scaled."""
    return [{"expr": t[:20], "kind": "ok", "reward": len(set(t)) / 50.0, "rank_ic": 0.0} for t in texts]


TASKS = [Task(f"s{i}-{y}", f"s{i}", "neg(ts_mean(returns(5)))", y, f"{y}-01-01", f"{y}-12-31",
              "train" if y < 2019 else "monitor") for i in range(3) for y in (2015, 2016, 2019)]


def test_completion_mask():
    comp = torch.tensor([[5, 6, EOS, PAD, PAD], [7, 8, 9, 10, 11], [EOS, PAD, PAD, PAD, PAD]])
    m = completion_mask(comp, {EOS})
    assert m.tolist() == [[True, True, True, False, False], [True] * 5, [True, False, False, False, False]]


def test_group_advantages():
    r = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0]])
    a = group_advantages(r, "group")
    assert torch.all(a[0] == 0)                                    # no signal in a group of equal rewards
    assert torch.allclose(a[1], torch.tensor([-1.0, 1.0, -1.0, 1.0]), atol=1e-3)
    assert torch.allclose(group_advantages(r, "none")[1], torch.tensor([-0.5, 0.5, -0.5, 0.5]))
    with pytest.raises(ValueError):
        group_advantages(r, "bogus")


def test_token_logprobs_match_a_plain_forward():
    model = tiny_model().eval()
    prompt = torch.tensor([[1, 2, 3, 4]])
    comp = torch.tensor([[5, 6, EOS], [7, 8, 9]])
    mask = completion_mask(comp, {EOS})
    lp = token_logprobs(model, prompt, comp, mask)
    full = model(input_ids=torch.cat([prompt.expand(2, -1), comp], 1)).logits.log_softmax(-1)
    expect = full[:, 3:6].gather(-1, comp[..., None]).squeeze(-1)
    assert torch.allclose(lp, expect, atol=1e-5)


@pytest.mark.parametrize("beta", [0.0, 0.05])
def test_two_steps_update_only_lora_and_write_logs(tmp_path, beta):
    cfg = GRPOConfig(out_dir=str(tmp_path), run_name="t", steps=2, tasks_per_step=2, group=4, max_new_tokens=8,
                     micro_batch=2, lr=1e-2, beta=beta, monitor_every=2, monitor_group=2, save_every=2,
                     gradient_checkpointing=True)
    model = tiny_model()
    base_before = {n: p.detach().clone() for n, p in model.named_parameters()}
    tr = GRPOTrainer(cfg, model=model, tokenizer=ByteTokenizer(), scorer=fake_scorer, tasks=TASKS)
    lora_before = {n: p.detach().clone() for n, p in tr.model.named_parameters() if p.requires_grad}
    tr.train()

    lora_after = {n: p.detach() for n, p in tr.model.named_parameters() if p.requires_grad}
    assert any(not torch.equal(lora_before[n], lora_after[n]) for n in lora_before)        # LoRA moved
    for n, p in tr.model.get_base_model().named_parameters():
        if "lora_" not in n:
            assert torch.equal(p.detach(), base_before[n.replace("base_layer.", "")]), n   # base untouched

    steps = [json.loads(x) for x in (tmp_path / "t" / "steps.jsonl").read_text().splitlines()]
    assert [s["step"] for s in steps] == [1, 2]
    assert all(s["groups_with_signal"] == 2 for s in steps)
    assert steps[0]["kl"] == 0.0                         # LoRA starts as an exact copy of the base model
    assert (steps[1]["kl"] > 0) == (beta > 0)
    rollouts = (tmp_path / "t" / "rollouts.jsonl").read_text().splitlines()
    n_monitor = sum(t.split == "monitor" for t in TASKS)
    assert len(rollouts) == 2 * 2 * 4 + 2 * n_monitor * 2                 # train steps + monitor at 0 and 2
    monitor = [json.loads(x) for x in (tmp_path / "t" / "monitor.jsonl").read_text().splitlines()]
    assert [m["step"] for m in monitor] == [0, 2]
    assert (tmp_path / "t" / "adapter_step2").is_dir()
    assert json.loads((tmp_path / "t" / "config.json").read_text())["config"]["beta"] == beta


def test_parse_args():
    cfg = parse_args(["--model", "Qwen/Qwen3-8B", "--steps", "7", "--beta", "0", "--gradient-checkpointing", "false",
                      "--market", "data/synth/salted_ic0.03_s1"])
    assert (cfg.model, cfg.steps, cfg.beta, cfg.gradient_checkpointing) == ("Qwen/Qwen3-8B", 7, 0.0, False)
    assert cfg.market == "data/synth/salted_ic0.03_s1" and cfg.group == 16


def test_update_raises_the_rewarded_completion(tmp_path):
    """One step with rewards [1, 0, 0, 0] must make completion 0 more likely relative to the others."""
    cfg = GRPOConfig(out_dir=str(tmp_path), run_name="dir", steps=1, tasks_per_step=1, group=4, max_new_tokens=8,
                     micro_batch=4, lr=1e-2, beta=0.0, gradient_checkpointing=False)
    tr = GRPOTrainer(cfg, model=tiny_model(), tokenizer=ByteTokenizer(), scorer=fake_scorer, tasks=TASKS)
    task = TASKS[0]
    prompt = tr.prompt_ids(task)
    comp, mask, texts = tr.sample(prompt, 4)
    rewards = torch.tensor([1.0, 0.0, 0.0, 0.0])
    details = [{"expr": t, "kind": "ok", "reward": float(r), "rank_ic": 0.0} for t, r in zip(texts, rewards)]
    fixed = [{"task": task, "prompt": prompt, "comp": comp, "mask": mask, "texts": texts, "details": details,
              "rewards": rewards}]
    tr.rollout = lambda tasks, n: fixed

    def seq_logp():
        tr.model.eval()
        with torch.no_grad():
            return (token_logprobs(tr.model, prompt, comp, mask) * mask).sum(1)

    before = seq_logp()
    tr.train_step(1)
    change = seq_logp() - before
    assert change[0] > change[1:].max()


def test_prompt_is_encoded_like_the_chat_template_expects(tmp_path):
    """Fixed date for Llama templates, and no second start token (the template already has one)."""
    cfg = GRPOConfig(out_dir=str(tmp_path), run_name="p", steps=1, gradient_checkpointing=False)
    tr = GRPOTrainer(cfg, model=tiny_model(), tokenizer=ByteTokenizer(), scorer=fake_scorer, tasks=TASKS)
    tr.prompt_ids(TASKS[0])
    assert ByteTokenizer.seen["template"] == {"enable_thinking": False, "date_string": "26 Jul 2024"}
    assert ByteTokenizer.seen["add_special_tokens"] is False