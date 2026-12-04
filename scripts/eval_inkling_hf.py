# Copyright 2026 WeightLabs. Licensed under the Apache License, Version 2.0.
"""Single-GPU Inkling-2-Mini (+ LoRA) evaluator and Offline GRPO collector for Hugging Face Jobs."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from weightspacegym.halo_export import export_offline_grpo_jsonl
from weightspacegym.registry import list_families
from weightspacegym.rollout import run_rollout_group, run_single_episode

_CONTENT_TEXT_RE = re.compile(
    r"<\|content_text\|>(.*?)(?=<\|end_message\|>|<\|content_model_end_sampling\|>|<\|message_|\Z)",
    re.DOTALL,
)
_SPECIAL_TOK_RE = re.compile(r"<\|[^|]+\|>")


def extract_inkling_assistant_text(raw_text: str) -> str:
    """Extract the assistant's text payload from Inkling-2 special-token framing."""
    matches = [m.strip() for m in _CONTENT_TEXT_RE.findall(raw_text) if m.strip()]
    if matches:
        return "\n".join(matches).strip()
    if "<|content_thinking|>" in raw_text and "<|end_message|>" not in raw_text:
        return ""
    return _SPECIAL_TOK_RE.sub("", raw_text).strip()


@dataclass
class LocalCompletion:
    """Minimal completion record matching WeightSpaceBench's LLMClient Completion contract."""

    text: str
    tokens_in: int
    tokens_out: int
    stop_reason: str
    model: str
    request_id: str = ""
    latency_s: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)
    action: dict[str, Any] | None = None


class _ChatCompletionsAdapter:
    """Async adapter mimicking OpenAI `client.chat.completions.create` for `weightspacegym.rollout`."""

    def __init__(self, parent: InklingLocalClient) -> None:
        self._parent = parent

    async def create(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> Any:
        sys_msg = ""
        convo = list(messages)
        if convo and convo[0].get("role") == "system":
            sys_msg = convo[0].get("content", "")
            convo = convo[1:]
        comp = self._parent.complete(
            sys_msg,
            convo,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=comp.text))],
            model=comp.model,
        )


class _ChatNamespace:
    def __init__(self, parent: InklingLocalClient) -> None:
        self.completions = _ChatCompletionsAdapter(parent)


class InklingLocalClient:
    """Single-GPU HF Transformers + PEFT client supporting adapter toggle for Base vs. SFT eval."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        model_label: str,
        use_adapter: bool = True,
        default_max_tokens: int = 2048,
        default_temperature: float = 0.0,
    ) -> None:
        self.hf_model = model
        self.tokenizer = tokenizer
        self.model = model_label
        self.use_adapter = use_adapter
        self.default_max_tokens = default_max_tokens
        self.default_temperature = default_temperature
        self.chat = _ChatNamespace(self)

        eos_ids = []
        for tok in ("<|content_model_end_sampling|>", tokenizer.eos_token):
            if tok:
                tid = tokenizer.convert_tokens_to_ids(tok)
                if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
                    eos_ids.append(tid)
        self.eos_token_ids = eos_ids or ([tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else None)
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
        self.pad_token_id = pad_id

    def complete(
        self,
        system: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LocalCompletion:
        import torch

        full_msgs: list[dict[str, str]] = []
        if system:
            full_msgs.append({"role": "system", "content": system})
        for m in messages:
            full_msgs.append({"role": str(m["role"]), "content": str(m.get("content", ""))})

        prompt_text = self.tokenizer.apply_chat_template(full_msgs, tokenize=False)
        enc = self.tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(self.hf_model.device)
        attention_mask = enc.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.hf_model.device)

        max_new = max_tokens if max_tokens is not None else self.default_max_tokens
        temp = self.default_temperature if temperature is None else temperature
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new,
            "use_cache": True,
            "pad_token_id": self.pad_token_id,
            "do_sample": temp > 0.0,
        }
        if self.eos_token_ids is not None:
            gen_kwargs["eos_token_id"] = self.eos_token_ids
        if temp > 0.0:
            gen_kwargs["temperature"] = float(temp)
            gen_kwargs["top_p"] = 0.95

        t0 = time.monotonic()
        with torch.inference_mode():
            if not self.use_adapter and hasattr(self.hf_model, "disable_adapter"):
                with self.hf_model.disable_adapter():
                    out_ids = self.hf_model.generate(**gen_kwargs)
            else:
                out_ids = self.hf_model.generate(**gen_kwargs)
        latency = time.monotonic() - t0

        prompt_len = int(input_ids.shape[-1])
        gen_seq = out_ids[0][prompt_len:]
        raw_text = self.tokenizer.decode(gen_seq, skip_special_tokens=False)
        cleaned = extract_inkling_assistant_text(raw_text)
        stop_reason = "length" if int(gen_seq.shape[-1]) >= max_new else "stop"
        return LocalCompletion(
            text=cleaned,
            tokens_in=prompt_len,
            tokens_out=int(gen_seq.shape[-1]),
            stop_reason=stop_reason,
            model=self.model,
            latency_s=latency,
        )


def load_inkling_and_adapter(
    base_model: str,
    adapter_repo: str | None,
    adapter_subfolder: str | None,
) -> tuple[Any, Any]:
    """Load Inkling-2-Mini once in bf16 on CUDA and optionally attach a PEFT LoRA adapter."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = "<|endoftext|>"

    loader_cls = AutoModelForCausalLM
    try:
        from transformers import AutoModelForImageTextToText

        loader_cls = AutoModelForImageTextToText
    except ImportError:
        pass

    t0 = time.monotonic()
    try:
        model = loader_cls.from_pretrained(base_model, torch_dtype=torch.bfloat16, device_map="cuda")
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16, device_map="cuda")

    if adapter_repo:
        from peft import PeftModel

        kw: dict[str, Any] = {}
        if adapter_subfolder:
            kw["subfolder"] = adapter_subfolder
        model = PeftModel.from_pretrained(model, adapter_repo, **kw)
    model.eval()
    print(f"Loaded {base_model} (+ adapter={adapter_repo}/{adapter_subfolder}) in {time.monotonic() - t0:.1f}s", flush=True)
    return model, tokenizer


def _upload_outputs(repo_id: str | None, local_dir: Path, prefix_in_repo: str) -> None:
    if not repo_id:
        return
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("Warning: HF_TOKEN missing; skipping HF dataset upload.", flush=True)
        return
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(local_dir),
        repo_id=repo_id,
        repo_type="dataset",
        path_in_repo=prefix_in_repo,
    )
    print(f"Uploaded {local_dir} -> https://huggingface.co/datasets/{repo_id}/tree/main/{prefix_in_repo}", flush=True)


def run_eval_gym(
    model: Any,
    tokenizer: Any,
    *,
    out_dir: Path,
    base_label: str,
    sft_label: str,
    seeds_per_family: int,
    seed_offset: int,
    difficulties: list[int],
    families: list[str],
    has_adapter: bool,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    """Run Base vs. SFT on unseen WeightSpaceGym procedural dev tasks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    selected_fams = list_families() if families == ["all"] else families
    tasks = [
        (fam, seed_offset + idx, diff)
        for fam in selected_fams
        for diff in difficulties
        for idx in range(seeds_per_family)
    ]

    variants = [("base", base_label, False)]
    if has_adapter:
        variants.append(("sft", sft_label, True))

    summary: dict[str, Any] = {"tasks_per_variant": len(tasks), "variants": {}}
    for vname, vlabel, use_adapter in variants:
        client = InklingLocalClient(
            model,
            tokenizer,
            model_label=vlabel,
            use_adapter=use_adapter,
            default_max_tokens=max_tokens,
            default_temperature=temperature,
        )
        jsonl_path = out_dir / f"gym_{vname}.jsonl"
        by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
        all_rows: list[dict[str, Any]] = []
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for i, (fam, seed, diff) in enumerate(tasks, 1):
                ep = asyncio.run(
                    run_single_episode(
                        client,
                        vlabel,
                        fam,
                        seed=seed,
                        difficulty=diff,
                        max_turns=5,
                        temperature=temperature,
                        use_whitecircle=False,
                    )
                )
                row = ep.to_dict()
                row["variant"] = vname
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                by_fam[fam].append(row)
                all_rows.append(row)
                print(
                    f"[gym:{vname}] {i}/{len(tasks)} {fam} seed={seed} d={diff} "
                    f"wss={ep.scorecard.wss:.3f} reward={ep.reward:.3f} exec={ep.exec_ok}",
                    flush=True,
                )

        per_fam = {}
        for fam, frows in sorted(by_fam.items()):
            n = len(frows)
            solved = sum(1 for r in frows if r["scorecard"]["wss"] >= 0.85)
            per_fam[fam] = {
                "tasks": n,
                "solved_085": solved,
                "solve_rate": round(solved / n, 4),
                "mean_wss": round(sum(r["scorecard"]["wss"] for r in frows) / n, 4),
                "mean_reward": round(sum(r["reward"] for r in frows) / n, 4),
                "exec_rate": round(sum(1 for r in frows if r["exec_ok"]) / n, 4),
            }
        n_all = max(1, len(all_rows))
        solved_all = sum(1 for r in all_rows if r["scorecard"]["wss"] >= 0.85)
        summary["variants"][vname] = {
            "label": vlabel,
            "tasks": len(all_rows),
            "solved_085": solved_all,
            "solve_rate": round(solved_all / n_all, 4),
            "mean_wss": round(sum(r["scorecard"]["wss"] for r in all_rows) / n_all, 4),
            "mean_reward": round(sum(r["reward"] for r in all_rows) / n_all, 4),
            "exec_rate": round(sum(1 for r in all_rows if r["exec_ok"]) / n_all, 4),
            "per_family": per_fam,
        }

    (out_dir / "gym_eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("=== WeightSpaceGym Base vs. SFT Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def _stratify_wsb_entries(entries: list[tuple[str, str, str]], max_tasks: int | None) -> list[tuple[str, str, str]]:
    if not max_tasks or max_tasks >= len(entries):
        return entries
    by_track: dict[tuple[str, str], list[tuple[str, str, str]]] = defaultdict(list)
    for e in entries:
        by_track[(e[0], e[1])].append(e)
    picked: list[tuple[str, str, str]] = []
    keys = sorted(by_track.keys())
    idx = 0
    while len(picked) < max_tasks:
        added = False
        for k in keys:
            bucket = by_track[k]
            if idx < len(bucket):
                picked.append(bucket[idx])
                added = True
                if len(picked) >= max_tasks:
                    break
        if not added:
            break
        idx += 1
    return picked


def run_eval_wsb(
    model: Any,
    tokenizer: Any,
    *,
    wsb_dir: Path,
    out_dir: Path,
    base_label: str,
    sft_label: str,
    benches: list[str],
    wsb_mode: str,
    max_tasks: int | None,
    has_adapter: bool,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    """Run Base vs. SFT on held-out WeightSpaceBench V1.0 suites."""
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved = wsb_dir.resolve()
    if str(resolved) not in sys.path:
        sys.path.insert(0, str(resolved))
    runner_path = resolved / "scripts" / "run_v1_cloud.py"
    spec = importlib.util.spec_from_file_location("wsb_run_v1_cloud", runner_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {runner_path}")
    wsb_runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wsb_runner)

    eval_wsb_path = Path(__file__).resolve().parent / "eval_wsb.py"
    ev_spec = importlib.util.spec_from_file_location("wsg_eval_wsb", eval_wsb_path)
    if ev_spec is None or ev_spec.loader is None:
        raise RuntimeError(f"Could not load {eval_wsb_path}")
    eval_wsb_mod = importlib.util.module_from_spec(ev_spec)
    ev_spec.loader.exec_module(eval_wsb_mod)

    entries: list[tuple[str, str, str]] = []
    for b in benches:
        entries.extend(wsb_runner.resolve_tasks(b, None, None))
    entries = _stratify_wsb_entries(entries, max_tasks)
    print(f"Selected {len(entries)} WSB V1.0 tasks across benches={benches} (mode={wsb_mode})", flush=True)

    variants = [("base", base_label, False)]
    if has_adapter:
        variants.append(("sft", sft_label, True))

    summary: dict[str, Any] = {"tasks_per_variant": len(entries), "wsb_mode": wsb_mode, "benches": benches, "variants": {}}
    for vname, vlabel, use_adapter in variants:
        out_jsonl = out_dir / f"wsb_{vname}.jsonl"
        client = InklingLocalClient(
            model,
            tokenizer,
            model_label=vlabel,
            use_adapter=use_adapter,
            default_max_tokens=max_tokens,
            default_temperature=temperature,
        )
        wsb_runner.run_suite(
            entries,
            mode=wsb_mode,
            model_spec=vlabel,
            out_path=out_jsonl,
            workers=1,
            resume=False,
            stagger_s=0.0,
            client_factory=lambda c=client: c,
        )
        summary["variants"][vname] = eval_wsb_mod.summarize_results(out_jsonl, model_label=vlabel, mode=wsb_mode)

    (out_dir / "wsb_eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("=== Held-Out WeightSpaceBench V1.0 Base vs. SFT Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def run_grpo_rollouts(
    model: Any,
    tokenizer: Any,
    *,
    out_dir: Path,
    model_label: str,
    families: list[str],
    seeds_per_family: int,
    seed_offset: int,
    difficulties: list[int],
    group_size: int,
    temperature: float,
    max_tokens: int,
    use_whitecircle: bool,
) -> dict[str, Any]:
    """Collect G rollouts per prompt from SFT Inkling-2-Mini and export Halo Offline GRPO JSONL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    selected_fams = list_families() if families == ["all"] else families
    tasks = [
        (fam, seed_offset + idx, diff)
        for fam in selected_fams
        for diff in difficulties
        for idx in range(seeds_per_family)
    ]
    client = InklingLocalClient(
        model,
        tokenizer,
        model_label=model_label,
        use_adapter=True,
        default_max_tokens=max_tokens,
        default_temperature=temperature,
    )
    raw_out = out_dir / "grpo_rollouts_raw.jsonl"
    export_out = out_dir / "weightspacegym_grpo.jsonl"
    grouped = []
    with raw_out.open("w", encoding="utf-8") as fh:
        for i, (fam, seed, diff) in enumerate(tasks, 1):
            prompt_msgs, eps = asyncio.run(
                run_rollout_group(
                    client,
                    model_label,
                    fam,
                    seed=seed,
                    difficulty=diff,
                    group_size=group_size,
                    max_turns=5,
                    temperature=temperature,
                    use_whitecircle=use_whitecircle,
                )
            )
            grouped.append((prompt_msgs, eps))
            fh.write(
                json.dumps(
                    {
                        "family": fam,
                        "seed": seed,
                        "difficulty": diff,
                        "prompt": prompt_msgs,
                        "episodes": [e.to_dict() for e in eps],
                    }
                )
                + "\n"
            )
            fh.flush()
            rewards = [round(e.reward, 3) for e in eps]
            print(f"[grpo] {i}/{len(tasks)} {fam} seed={seed} d={diff} rewards={rewards}", flush=True)

    stats = export_offline_grpo_jsonl(grouped, export_out, drop_zero_std=True)
    summary = {"tasks": len(tasks), "group_size": group_size, "export_stats": stats}
    (out_dir / "grpo_rollouts_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Exported Offline GRPO JSONL -> {export_out}: {stats}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate Inkling-2-Mini (+ LoRA) or collect Offline GRPO rollouts on 1 GPU.")
    ap.add_argument("--mode", choices=("eval-gym", "eval-wsb", "eval-all", "grpo-rollouts"), required=True)
    ap.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--adapter-repo", default="WeightLabs/Inkling-2-Mini-WSP-SFT-LoRA")
    ap.add_argument("--adapter-subfolder", default="checkpoint-48")
    ap.add_argument("--no-adapter", action="store_true", help="Evaluate base model only.")
    ap.add_argument("--families", nargs="+", default=["all"])
    ap.add_argument("--seeds-per-family", type=int, default=2)
    ap.add_argument("--seed-offset", type=int, default=9000)
    ap.add_argument("--difficulties", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--wsb-dir", type=Path, default=Path("/tmp/WeightSpaceBench"))
    ap.add_argument("--wsb-benches", nargs="+", default=["compile", "control"])
    ap.add_argument("--wsb-mode", choices=("open", "interp", "weights"), default="open")
    ap.add_argument("--wsb-max-tasks", type=int, default=20)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--whitecircle", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/wsg_eval_out"))
    ap.add_argument("--upload-repo", default="WeightLabs/WeightSpaceGym-EvalLogs")
    ap.add_argument("--upload-prefix", default="eval_run")
    args = ap.parse_args(argv)

    adapter_repo = None if args.no_adapter else args.adapter_repo
    adapter_sub = None if args.no_adapter else args.adapter_subfolder
    model, tokenizer = load_inkling_and_adapter(args.base_model, adapter_repo, adapter_sub)
    base_label = args.base_model
    sft_label = f"{args.adapter_repo}/{args.adapter_subfolder}"

    if args.mode in ("eval-gym", "eval-all"):
        run_eval_gym(
            model,
            tokenizer,
            out_dir=args.out_dir,
            base_label=base_label,
            sft_label=sft_label,
            seeds_per_family=args.seeds_per_family,
            seed_offset=args.seed_offset,
            difficulties=args.difficulties,
            families=args.families,
            has_adapter=adapter_repo is not None,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        _upload_outputs(args.upload_repo, args.out_dir, args.upload_prefix)

    if args.mode in ("eval-wsb", "eval-all"):
        run_eval_wsb(
            model,
            tokenizer,
            wsb_dir=args.wsb_dir,
            out_dir=args.out_dir,
            base_label=base_label,
            sft_label=sft_label,
            benches=args.wsb_benches,
            wsb_mode=args.wsb_mode,
            max_tasks=args.wsb_max_tasks,
            has_adapter=adapter_repo is not None,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        _upload_outputs(args.upload_repo, args.out_dir, args.upload_prefix)

    if args.mode == "grpo-rollouts":
        temp = args.temperature if args.temperature > 0.0 else 0.8
        run_grpo_rollouts(
            model,
            tokenizer,
            out_dir=args.out_dir,
            model_label=sft_label,
            families=args.families,
            seeds_per_family=args.seeds_per_family,
            seed_offset=args.seed_offset,
            difficulties=args.difficulties,
            group_size=args.group_size,
            temperature=temp,
            max_tokens=args.max_tokens,
            use_whitecircle=args.whitecircle,
        )
        _upload_outputs(args.upload_repo, args.out_dir, args.upload_prefix)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
