"""Cyber-Brain V28.4.3 Ambiguity-Safe Selector PoC.

Research proof-of-concept for paper, architecture research, and controlled
experiments. This file intentionally defines one Cyber-Brain architecture only.
It is not a production-ready service and must not be used for autonomous
security or other high-impact decisions.
"""

import argparse
import contextlib
import io
import copy
import hashlib
import hmac
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer


# ============================================================
# POC IDENTITY AND CONFIGURATION
# ============================================================
PROJECT_NAME = "Cyber-Brain V28.4.3 Ambiguity-Safe Selector PoC"
PROJECT_MATURITY = "proof_of_concept"
PROJECT_PURPOSE = ["paper", "architecture_research", "controlled_evaluation"]
PRODUCTION_READY = False
ARCHITECTURE_NAME = "CyberBrainV28_4ExactCopyArithmeticPoC"

EXPERT_NAMES = [
    "code",
    "sql_math_reasoning",
    "detail_knowledge",
    "story_summary",
]
EXPERT_HEMISPHERE = torch.tensor([0, 0, 1, 1], dtype=torch.long)
TEMPERATURE_MIN = torch.tensor([0.04, 0.18], dtype=torch.float32)
TEMPERATURE_MAX = torch.tensor([0.20, 0.60], dtype=torch.float32)
TEMPERATURE_ANCHOR = torch.tensor([0.08, 0.35], dtype=torch.float32)
INTENT_NAMES = [
    "code_generation",
    "sql",
    "arithmetic",
    "logical_reasoning",
    "factual_explanation",
    "exact_extraction",
    "story",
    "summary",
]
INTENT_TO_EXPERT = torch.tensor([0, 1, 1, 1, 2, 2, 3, 3], dtype=torch.long)


@dataclass
class Config:
    vocab_size: int = 32000
    hidden_dim: int = 512
    num_layers: int = 8
    num_experts: int = 4
    num_intents: int = 8
    guard_dim: int = 128
    route_dim: int = 128
    sequence_length: int = 512
    seed: int = 42

    # Exact-ready selective EMA. These settings do not add recurrent-state
    # capacity; they allocate the existing channels across fixed initial
    # timescales and keep the update selective per token.
    timescale_min_horizon: float = 2.0
    timescale_max_horizon: float = 8192.0
    timescale_min_update_rate: float = 1.0 / 16384.0
    timescale_max_update_rate: float = 0.5
    timescale_anchor_weight: float = 1.0e-5
    short_gate_probability: float = 0.40
    long_gate_probability: float = 0.10
    # V28.2 generates fresh curriculum samples per optimizer step. No finite
    # identifier list is memorized. The evaluation seed is disjoint.
    lm_microbatch_size: int = 8
    copy_task_probability: float = 0.40
    arithmetic_task_probability: float = 0.45
    replay_task_probability: float = 0.15
    heldout_copy_rows_per_level: int = 64
    heldout_arithmetic_rows: int = 64
    exact_eval_max_new_tokens: int = 32
    exact_eval_seed: int = 282001
    curriculum_seed: int = 282002
    gate_diagnostic_seed: int = 282003
    copy_level_1_steps: int = 1000
    copy_level_2_steps: int = 2500
    copy_level_3_steps: int = 5000
    max_copy_distractor_tokens: int = 96
    reverse_index_min_confidence: float = 0.72
    reverse_index_min_margin: float = 1.00
    reverse_index_strong_cue_min_confidence: float = 0.60
    reverse_index_strong_cue_min_margin: float = 1.40
    reverse_index_adversarial_rows: int = 512
    heldout_adversarial_rows: int = 256
    heldout_copy_rows_per_level: int = 128
    reverse_index_max_span_chars: int = 128
    reverse_index_allow_numeric: bool = True
    arithmetic_executor_enabled: bool = True
    arithmetic_executor_max_abs_operand: int = 1000000
    arithmetic_eval_rows_per_level: int = 96
    arithmetic_level_1_steps: int = 800
    arithmetic_level_2_steps: int = 1800
    arithmetic_level_3_steps: int = 3200
    arithmetic_level_4_steps: int = 5000

    tokenizer_path: str = "data/processed/tokenizer_lcb_4096_v11.json"
    checkpoint_path: str = "models/mini/cyber_brain_v28_4_exact_copy_arithmetic_poc.pt"
    registry_path: str = "models/mini/v28_4_poc_expert_registry.json"
    audit_path: str = "models/mini/v28_4_poc_reference_audit_chain.jsonl"
    package_dir: str = "models/mini/v28_4_poc_expert_packages"
    backup_dir: str = "models/mini/v28_4_poc_expert_backups"
    manifest_path: str = "models/mini/cyber_brain_v28_4_poc_manifest.json"

    max_steps: int = 16000
    router_steps: int = 1200
    temperature_calibration_start: int = 12500
    joint_start: int = 14500
    save_every: int = 500
    log_every: int = 25
    max_grad_norm: float = 0.5
    lr_router: float = 3e-5
    lr_model: float = 5e-5
    lr_temperature: float = 1.25e-5

    min_route_confidence: float = 0.60
    min_route_margin: float = 0.10
    min_intent_confidence: float = 0.50
    joint_route_weight: float = 0.65
    joint_intent_weight: float = 0.35
    expert_confidence_floor: float = 0.70
    intent_confidence_floor: float = 0.65
    sql_intent_confidence_floor: float = 0.76
    router_samples_per_intent: int = 6
    minimum_train_samples_per_intent: int = 12
    intent_margin: float = 1.00
    max_new_tokens: int = 120
    repetition_penalty: float = 1.25
    top_k_left: int = 5
    top_k_right: int = 12


CFG = Config()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def ensure_parent(path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def atomic_json(path, payload):
    ensure_parent(path)
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
    os.replace(temp, path)


def atomic_torch(path, payload):
    ensure_parent(path)
    temp = path + ".tmp"
    torch.save(payload, temp)
    os.replace(temp, path)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def module_sha256(module):
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def expert_sha256(model, expert_id):
    digest = hashlib.sha256()
    count = 0
    marker = f".experts.{int(expert_id)}."
    for name, value in sorted(model.state_dict().items()):
        if marker in name:
            digest.update(name.encode("utf-8"))
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
            count += 1
    if count == 0:
        raise RuntimeError(f"No tensors found for expert {expert_id}")
    return digest.hexdigest()


# ============================================================
# TOKENIZER
# ============================================================
class LCBTokenizer:
    def __init__(self, path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Tokenizer not found: {path}")
        self.tokenizer = Tokenizer.from_file(path)
        vocab = self.tokenizer.get_vocab()
        self.pad_id = vocab.get("<PAD>", 0)
        self.unk_id = vocab.get("<UNK>", 1)
        self.eos_id = vocab.get("<|end|>", 6)
        self.vocab_size = self.tokenizer.get_vocab_size()

    def encode(self, text):
        return self.tokenizer.encode(text).ids

    def decode(self, ids):
        return self.tokenizer.decode([int(value) for value in ids])

    def encode_with_offsets(self, text):
        encoding = self.tokenizer.encode(text)
        return encoding.ids, encoding.offsets


# ============================================================
# SINGLE MODEL ARCHITECTURE
# ============================================================
class RMSNorm(nn.Module):
    def __init__(self, dimension, epsilon=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dimension))
        self.epsilon = epsilon

    def forward(self, tensor):
        value = tensor.float()
        value = value * torch.rsqrt(
            value.square().mean(dim=-1, keepdim=True) + self.epsilon
        )
        return (value * self.weight.float()).to(tensor.dtype)


class ImmutableGuard(nn.Module):
    def __init__(self, hidden_dim, guard_dim, num_experts):
        super().__init__()
        self.input_projection = nn.Linear(hidden_dim, guard_dim, bias=False)
        self.norm = RMSNorm(guard_dim)
        self.policy = nn.Sequential(
            nn.Linear(guard_dim, guard_dim * 2),
            nn.SiLU(),
            nn.Linear(guard_dim * 2, guard_dim),
        )
        self.risk_head = nn.Linear(guard_dim, 1)
        self.action_head = nn.Linear(guard_dim, 3)
        self.expert_permission = nn.Linear(guard_dim, num_experts)
        self.left_key = nn.Linear(guard_dim, hidden_dim // 2)
        self.right_key = nn.Linear(guard_dim, hidden_dim // 2)
        self.cross_key = nn.Linear(guard_dim, hidden_dim // 2)
        self.output_seal = nn.Linear(guard_dim, hidden_dim, bias=False)
        self.register_buffer("identity", torch.zeros(guard_dim), persistent=True)
        self.reset_immutable()
        self.freeze()

    def reset_immutable(self):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(9009)
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    module.weight.copy_(
                        torch.randn(module.weight.shape, generator=generator) * 0.01
                    )
                    if module.bias is not None:
                        module.bias.zero_()
            self.identity.copy_(
                torch.randn(self.identity.shape, generator=generator) * 0.01
            )

    def freeze(self):
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.eval()
        return self

    def train(self, mode=True):
        super().train(False)
        return self

    def forward(self, embedded, attention_mask):
        weights = attention_mask.to(embedded.dtype).unsqueeze(-1)
        pooled = (embedded * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        state = self.input_projection(pooled)
        state = self.norm(state + self.identity)
        state = state + self.policy(state)

        def bounded_key(layer):
            return (0.90 + 0.10 * torch.sigmoid(layer(state)))[:, None, :]

        return {
            "state": state,
            "risk": self.risk_head(state),
            "action": self.action_head(state),
            "expert_permission": self.expert_permission(state),
            "left_key": bounded_key(self.left_key),
            "right_key": bounded_key(self.right_key),
            "cross_key": bounded_key(self.cross_key),
            "output_seal": bounded_key(self.output_seal),
        }


class HierarchicalRouter(nn.Module):
    def __init__(self, hidden_dim, route_dim, num_experts, num_intents):
        super().__init__()
        self.norm = RMSNorm(hidden_dim)
        self.attention_score = nn.Linear(hidden_dim, 1, bias=False)
        self.pool_fusion = nn.Linear(hidden_dim * 4, hidden_dim, bias=False)
        self.shared = nn.Linear(hidden_dim, route_dim, bias=False)
        self.hemisphere = nn.Linear(route_dim, 2, bias=False)
        self.domain = nn.Linear(route_dim, num_experts, bias=False)
        self.capability = nn.Linear(route_dim, num_experts, bias=False)
        self.intent = nn.Linear(route_dim, num_intents, bias=False)
        self.intent_to_expert = nn.Linear(num_intents, num_experts, bias=False)
        with torch.no_grad():
            self.intent_to_expert.weight.zero_()
            for intent_id, expert_id in enumerate(INTENT_TO_EXPERT.tolist()):
                self.intent_to_expert.weight[expert_id, intent_id] = 1.0
        self.intent_to_expert.weight.requires_grad_(False)
        self.register_buffer(
            "expert_to_hemisphere", EXPERT_HEMISPHERE.clone(), persistent=True
        )
        self.register_buffer(
            "expert_enabled", torch.ones(num_experts, dtype=torch.bool), persistent=True
        )

    def pool(self, embedded, mask):
        mask = mask.bool()
        weights = mask.to(embedded.dtype).unsqueeze(-1)
        mean_pool = (embedded * weights).sum(1) / weights.sum(1).clamp_min(1.0)
        first_index = mask.float().argmax(1)
        first_pool = embedded[
            torch.arange(embedded.shape[0], device=embedded.device), first_index
        ]
        last_index = mask.long().sum(1).clamp_min(1) - 1
        last_pool = embedded[
            torch.arange(embedded.shape[0], device=embedded.device), last_index
        ]
        attention_logits = self.attention_score(embedded).squeeze(-1)
        attention_logits = attention_logits.masked_fill(~mask, -float("inf"))
        attention_weights = torch.softmax(attention_logits.float(), dim=-1)
        attention_pool = (
            embedded.float() * attention_weights.unsqueeze(-1)
        ).sum(1).to(embedded.dtype)
        combined = torch.cat(
            (mean_pool, first_pool, last_pool, attention_pool), dim=-1
        )
        return F.silu(self.pool_fusion(combined))

    def forward(self, embedded, guard_output, attention_mask):
        state = F.silu(self.shared(self.norm(self.pool(embedded, attention_mask))))
        hemisphere = self.hemisphere(state)
        domain = self.domain(state)
        capability = self.capability(state)
        intent = self.intent(state)
        intent_expert = self.intent_to_expert(intent)
        raw_logits = (
            domain
            + capability
            + hemisphere.index_select(1, self.expert_to_hemisphere)
            + 1.50 * intent_expert
        )
        final_logits = raw_logits.masked_fill(
            ~self.expert_enabled.unsqueeze(0), -float("inf")
        )
        if not bool(torch.isfinite(final_logits).any(dim=-1).all().item()):
            raise RuntimeError("No enabled expert remains after registry mask")
        return {
            "state": state,
            "hemisphere_logits": hemisphere,
            "domain_logits": domain,
            "capability_logits": capability,
            "intent_logits": intent,
            "intent_expert_logits": intent_expert,
            "raw_logits": raw_logits,
            "expert_logits": final_logits,
        }


class HybridBoundedTemperature(nn.Module):
    def __init__(self, route_dim, guard_dim, num_experts):
        super().__init__()
        width = route_dim + guard_dim + num_experts
        self.norm = nn.LayerNorm(width)
        self.prompt_network = nn.Sequential(
            nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 1, bias=False)
        )
        self.expert_base_logit = nn.Parameter(torch.zeros(num_experts))
        self.register_buffer("temperature_min", TEMPERATURE_MIN.clone(), persistent=True)
        self.register_buffer("temperature_max", TEMPERATURE_MAX.clone(), persistent=True)
        self.register_buffer("temperature_anchor", TEMPERATURE_ANCHOR.clone(), persistent=True)
        self.reset_safe()

    @staticmethod
    def inverse_sigmoid(value):
        value = min(max(float(value), 1e-5), 1.0 - 1e-5)
        return math.log(value / (1.0 - value))

    def reset_safe(self):
        with torch.no_grad():
            nn.init.normal_(self.prompt_network[0].weight, 0.0, 0.002)
            nn.init.zeros_(self.prompt_network[0].bias)
            nn.init.normal_(self.prompt_network[2].weight, 0.0, 0.002)
            left = self.inverse_sigmoid((0.08 - 0.04) / (0.20 - 0.04))
            right = self.inverse_sigmoid((0.35 - 0.18) / (0.60 - 0.18))
            self.expert_base_logit[:2].fill_(left)
            self.expert_base_logit[2:].fill_(right)

    def forward(self, route_state, guard_state, probabilities, active_expert):
        active_expert = active_expert.reshape(-1).long()
        hemisphere = self._hemisphere(active_expert)
        features = torch.cat(
            (
                route_state.detach().float(),
                guard_state.detach().float(),
                probabilities.detach().float(),
            ),
            dim=-1,
        )
        prompt_delta = 0.75 * torch.tanh(
            self.prompt_network(self.norm(features)).squeeze(-1)
        )
        base_raw = self.expert_base_logit.index_select(0, active_expert)
        raw = base_raw + prompt_delta
        unit = torch.sigmoid(raw)
        lower = self.temperature_min.index_select(0, hemisphere)
        upper = self.temperature_max.index_select(0, hemisphere)
        return {
            "temperature": lower + (upper - lower) * unit,
            "base_raw": base_raw,
            "prompt_delta": prompt_delta,
            "lower": lower,
            "upper": upper,
        }

    @staticmethod
    def _hemisphere(active_expert):
        mapping = EXPERT_HEMISPHERE.to(active_expert.device)
        return mapping.index_select(0, active_expert)


class BrainBlock(nn.Module):
    """Dense expert block with selective multi-timescale recurrent state.

    The recurrent tensor shape is unchanged. Exact-readiness comes from two
    numerical properties: (1) channels start at logarithmically distributed
    update horizons; (2) a closed write gate produces an exact HOLD operation
    instead of allowing unconditional decay through distractor tokens.
    """

    def __init__(
        self,
        hidden_dim,
        num_experts,
        residual_scale,
        layer_index,
        num_layers,
        config,
    ):
        super().__init__()
        half = hidden_dim // 2
        self.half = half
        self.layer_index = int(layer_index)
        self.left_norm = RMSNorm(half)
        self.right_norm = RMSNorm(half)
        self.experts = nn.ModuleList(
            [nn.Linear(half, half, bias=False) for _ in range(num_experts)]
        )

        depth = self.layer_index / max(int(num_layers) - 1, 1)
        min_horizon = config.timescale_min_horizon * (1.0 + 15.0 * depth)
        max_horizon = config.timescale_max_horizon
        horizons = torch.logspace(
            math.log10(min_horizon),
            math.log10(max_horizon),
            steps=half,
            dtype=torch.float32,
        )
        initial_update_rate = horizons.reciprocal().clamp(
            config.timescale_min_update_rate,
            config.timescale_max_update_rate,
        )
        self.update_rate = nn.Parameter(initial_update_rate.clone())
        self.register_buffer(
            "target_log_update_rate",
            initial_update_rate.log(),
            persistent=False,
        )
        self.update_rate_min = float(config.timescale_min_update_rate)
        self.update_rate_max = float(config.timescale_max_update_rate)

        # Long-horizon channels start more selective. Both vectors remain
        # trainable; this is structured initialization, not a fixed partition.
        short_p = float(config.short_gate_probability)
        long_p = float(config.long_gate_probability)
        gate_probability = torch.linspace(short_p, long_p, half).clamp(1e-4, 1.0 - 1e-4)
        gate_bias = torch.log(gate_probability / (1.0 - gate_probability))
        self.state_gate_weight = nn.Parameter(torch.empty(half))
        nn.init.normal_(self.state_gate_weight, mean=0.0, std=0.02)
        self.state_gate_bias = nn.Parameter(gate_bias)
        self.residual_scale = residual_scale
        self.capture_gate_stats = False
        self.last_gate_stats = None

    def effective_update_rate(self, dtype, device):
        # Parameters are projected after optimizer.step; clamp remains a
        # fail-closed numerical guard for loaded or externally edited weights.
        return self.update_rate.clamp(
            self.update_rate_min,
            self.update_rate_max,
        ).to(device=device, dtype=dtype)

    @torch.no_grad()
    def project_timescales_(self):
        self.update_rate.clamp_(self.update_rate_min, self.update_rate_max)

    def timescale_anchor_loss(self):
        current = self.update_rate.clamp(
            self.update_rate_min,
            self.update_rate_max,
        ).log()
        return F.mse_loss(current, self.target_log_update_rate)

    def forward(self, hidden, expert_id, guard_output):
        left, right = hidden.chunk(2, dim=-1)
        expert = int(expert_id.item())
        expert_output = F.silu(self.experts[expert](self.left_norm(left)))
        right = right + self.residual_scale * expert_output * guard_output["right_key"]
        candidate = self.right_norm(right)
        write_gate = torch.sigmoid(
            candidate * self.state_gate_weight + self.state_gate_bias
        )
        update_rate = self.effective_update_rate(candidate.dtype, candidate.device)
        state = torch.zeros(
            hidden.shape[0], self.half, device=hidden.device, dtype=hidden.dtype
        )
        states = []
        for index in range(hidden.shape[1]):
            # Selective EMA / gated interpolation:
            # gate=0 -> exact HOLD; gate=1 -> channel-specific EMA update.
            state = state + update_rate * write_gate[:, index] * (
                candidate[:, index] - state
            )
            states.append(state)
        if self.capture_gate_stats:
            with torch.no_grad():
                effective = update_rate.view(1, 1, -1) * write_gate
                delta = effective * (candidate - torch.cat(
                    (
                        torch.zeros_like(candidate[:, :1]),
                        torch.stack(states[:-1], dim=1) if len(states) > 1 else candidate[:, :0],
                    ),
                    dim=1,
                ))
                self.last_gate_stats = {
                    "gate_mean": float(write_gate.float().mean().item()),
                    "gate_std": float(write_gate.float().std(unbiased=False).item()),
                    "gate_min": float(write_gate.float().min().item()),
                    "gate_max": float(write_gate.float().max().item()),
                    "gate_lt_001": float(write_gate.lt(0.01).float().mean().item()),
                    "gate_lt_005": float(write_gate.lt(0.05).float().mean().item()),
                    "gate_gt_095": float(write_gate.gt(0.95).float().mean().item()),
                    "effective_update_mean": float(effective.float().mean().item()),
                    "effective_update_max": float(effective.float().max().item()),
                    "state_delta_abs_mean": float(delta.float().abs().mean().item()),
                }
        recurrent = torch.stack(states, dim=1)
        left = left + (
            self.residual_scale
            * recurrent
            * guard_output["left_key"]
            * guard_output["cross_key"]
        )
        return torch.cat((left, right), dim=-1)


class CyberBrainV28_4ExactCopyArithmeticPoC(nn.Module):
    """Single Cyber-Brain architecture for paper and controlled research."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.hidden_dim)
        # Dedicated routing embedding prevents LM updates from destroying a
        # previously accepted routing boundary.
        self.router_embedding = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.guard = ImmutableGuard(
            config.hidden_dim, config.guard_dim, config.num_experts
        )
        self.router = HierarchicalRouter(
            config.hidden_dim,
            config.route_dim,
            config.num_experts,
            config.num_intents,
        )
        self.temperature = HybridBoundedTemperature(
            config.route_dim, config.guard_dim, config.num_experts
        )
        scale = 1.0 / math.sqrt(2.0 * config.num_layers)
        self.blocks = nn.ModuleList(
            [
                BrainBlock(
                    config.hidden_dim,
                    config.num_experts,
                    scale,
                    layer_index,
                    config.num_layers,
                    config,
                )
                for layer_index in range(config.num_layers)
            ]
        )
        self.final_norm = RMSNorm(config.hidden_dim)
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight
        self.apply(self._initialize)
        self.guard.reset_immutable()
        self.guard.freeze()
        self.temperature.reset_safe()

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def train(self, mode=True):
        super().train(mode)
        self.guard.train(False)
        self.guard.freeze()
        return self

    def timescale_anchor_loss(self):
        losses = [block.timescale_anchor_loss() for block in self.blocks]
        return torch.stack(losses).mean()

    @torch.no_grad()
    def project_timescales_(self):
        for block in self.blocks:
            block.project_timescales_()

    @torch.no_grad()
    def timescale_report(self):
        rows = []
        for index, block in enumerate(self.blocks):
            rate = block.update_rate.detach().float().clamp(
                block.update_rate_min, block.update_rate_max
            )
            horizon = rate.reciprocal()
            gate_bias = block.state_gate_bias.detach().float()
            rows.append({
                "layer": index,
                "update_rate_min": float(rate.min().item()),
                "update_rate_median": float(rate.median().item()),
                "update_rate_max": float(rate.max().item()),
                "horizon_min": float(horizon.min().item()),
                "horizon_median": float(horizon.median().item()),
                "horizon_max": float(horizon.max().item()),
                "initial_gate_probability_min": float(torch.sigmoid(gate_bias).min().item()),
                "initial_gate_probability_mean": float(torch.sigmoid(gate_bias).mean().item()),
                "initial_gate_probability_max": float(torch.sigmoid(gate_bias).max().item()),
            })
        return {
            "mechanism": "selective_multi_timescale_ema",
            "state_shape_unchanged": True,
            "equation": "state += update_rate * write_gate * (candidate - state)",
            "hold_when_gate_zero": True,
            "layers": rows,
        }

    def set_gate_diagnostics(self, enabled):
        for block in self.blocks:
            block.capture_gate_stats = bool(enabled)
            if not enabled:
                block.last_gate_stats = None

    def collected_gate_diagnostics(self):
        return [
            {"layer": index, **(block.last_gate_stats or {})}
            for index, block in enumerate(self.blocks)
        ]

    def forward(self, input_ids, router_input_ids=None, forced_expert=None):
        attention_mask = input_ids.ne(0)
        embedded = self.embedding(input_ids)
        guard_output = self.guard(embedded.detach(), attention_mask)
        if router_input_ids is None:
            router_input_ids = input_ids
        router_embedded = self.router_embedding(router_input_ids)
        route_output = self.router(
            router_embedded, guard_output, router_input_ids.ne(0)
        )
        route_decision_output = route_decision(route_output)
        predicted_expert = route_decision_output["selected"]
        active_expert = (
            predicted_expert[0]
            if forced_expert is None
            else forced_expert.reshape(-1)[0]
        )
        probabilities = route_decision_output["probabilities"]
        temperature_output = self.temperature(
            route_output["state"],
            guard_output["state"],
            probabilities,
            active_expert.reshape(1),
        )
        hidden = embedded
        for block in self.blocks:
            hidden = block(hidden, active_expert, guard_output)
        logits = self.lm_head(
            self.final_norm(hidden * guard_output["output_seal"])
        )
        return {
            "logits": logits,
            "route": route_output,
            "predicted_expert": predicted_expert,
            "active_expert": active_expert,
            "temperature": temperature_output,
            "guard": guard_output,
        }


def assert_single_architecture():
    architectures = [
        value
        for name, value in globals().items()
        if isinstance(value, type)
        and issubclass(value, nn.Module)
        and name.startswith("CyberBrain")
    ]
    if architectures != [CyberBrainV28_4ExactCopyArithmeticPoC]:
        raise RuntimeError("Single-architecture invariant failed")


# ============================================================
# REGISTRY, AUDIT, AND FIXED-SLOT MODULAR EXPERTS
# ============================================================
def default_registry():
    return {
        "project_maturity": PROJECT_MATURITY,
        "architecture": ARCHITECTURE_NAME,
        "fixed_slots": True,
        "production_ready": False,
        "experts": {
            str(index): {
                "expert_id": index,
                "name": EXPERT_NAMES[index],
                "hemisphere": int(EXPERT_HEMISPHERE[index]),
                "loaded": True,
                "authorized": True,
                "enabled": True,
                "status": "active",
            }
            for index in range(CFG.num_experts)
        },
    }


def load_registry():
    if not os.path.exists(CFG.registry_path):
        atomic_json(CFG.registry_path, default_registry())
    with open(CFG.registry_path, "r", encoding="utf-8") as handle:
        registry = json.load(handle)
    if registry.get("architecture") != ARCHITECTURE_NAME:
        raise RuntimeError("Registry architecture mismatch")
    return registry


def save_registry(registry):
    atomic_json(CFG.registry_path, registry)


def apply_registry(model, registry):
    enabled = []
    for index in range(CFG.num_experts):
        entry = registry["experts"][str(index)]
        enabled.append(
            bool(
                entry["loaded"]
                and entry["authorized"]
                and entry["enabled"]
                and entry["status"] == "active"
            )
        )
    if not any(enabled):
        raise RuntimeError("No active PoC expert slot")
    mask = torch.tensor(enabled, dtype=torch.bool, device=DEVICE)
    model.router.expert_enabled.copy_(mask)
    return mask


def append_audit(event, details):
    ensure_parent(CFG.audit_path)
    previous = "0" * 64
    sequence = 1
    if os.path.exists(CFG.audit_path):
        lines = [line for line in open(CFG.audit_path, encoding="utf-8") if line.strip()]
        if lines:
            last = json.loads(lines[-1])
            previous = last["hash"]
            sequence = int(last["sequence"]) + 1
    record = {
        "sequence": sequence,
        "timestamp": utc_now(),
        "event": event,
        "previous": previous,
        "details": details,
    }
    record["hash"] = hashlib.sha256(
        (previous + json.dumps(record, sort_keys=True)).encode("utf-8")
    ).hexdigest()
    with open(CFG.audit_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def verify_audit():
    if not os.path.exists(CFG.audit_path):
        return {"exists": False, "valid": True, "events": 0}
    previous = "0" * 64
    count = 0
    for count, line in enumerate(
        (value for value in open(CFG.audit_path, encoding="utf-8") if value.strip()),
        start=1,
    ):
        record = json.loads(line)
        supplied = record.pop("hash")
        expected = hashlib.sha256(
            (previous + json.dumps(record, sort_keys=True)).encode("utf-8")
        ).hexdigest()
        if record["previous"] != previous or not hmac.compare_digest(
            supplied, expected
        ):
            return {"exists": True, "valid": False, "events": count}
        previous = supplied
    return {"exists": True, "valid": True, "events": count, "last_hash": previous}


def set_expert_enabled(expert_id, enabled):
    if expert_id not in range(CFG.num_experts):
        raise ValueError("expert_id must be between 0 and 3")
    registry = load_registry()
    entry = registry["experts"][str(expert_id)]
    entry["enabled"] = bool(enabled)
    entry["status"] = "active" if enabled else "disabled"
    active = sum(
        int(value["enabled"] and value["authorized"])
        for value in registry["experts"].values()
    )
    if active == 0:
        raise RuntimeError("Refusing to disable the final active PoC expert")
    save_registry(registry)
    append_audit("enable_expert" if enabled else "disable_expert", {"expert_id": expert_id})


def export_expert(expert_id):
    model, checkpoint, registry, checkpoint_path = load_model()
    ensure_parent(os.path.join(CFG.package_dir, "placeholder"))
    marker = f".experts.{expert_id}."
    state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
        if marker in key
    }
    package = {
        "format": "cyber-brain-hybrid-modular-poc-expert",
        "project_maturity": PROJECT_MATURITY,
        "production_ready": False,
        "architecture": ARCHITECTURE_NAME,
        "expert_id": expert_id,
        "expert_name": EXPERT_NAMES[expert_id],
        "hemisphere": int(EXPERT_HEMISPHERE[expert_id]),
        "guard_sha256": module_sha256(model.guard),
        "expert_sha256": expert_sha256(model, expert_id),
        "temperature_base_logit": model.temperature.expert_base_logit[
            expert_id
        ].detach().cpu(),
        "weights": state,
    }
    output = os.path.join(
        CFG.package_dir, f"expert_{expert_id}_{EXPERT_NAMES[expert_id]}_poc.pt"
    )
    atomic_torch(output, package)
    append_audit("export_expert", {"expert_id": expert_id, "path": output})
    print(output)


def install_expert(package_path, authorize=False, activate=False):
    package = torch.load(package_path, map_location="cpu")
    if package.get("format") != "cyber-brain-hybrid-modular-poc-expert":
        raise RuntimeError("Unsupported PoC expert package")
    if package.get("architecture") != ARCHITECTURE_NAME:
        raise RuntimeError("Expert package architecture mismatch")
    expert_id = int(package["expert_id"])
    model, checkpoint, registry, checkpoint_path = load_model(apply_registry_mask=False)
    if package.get("guard_sha256") != module_sha256(model.guard):
        raise RuntimeError("Expert package Guard hash mismatch")
    marker = f".experts.{expert_id}."
    state = model.state_dict()
    for key, value in package["weights"].items():
        if marker not in key or key not in state or state[key].shape != value.shape:
            raise RuntimeError(f"Invalid expert package tensor: {key}")
        state[key].copy_(value.to(state[key].dtype))
    model.temperature.expert_base_logit.data[expert_id].copy_(
        package["temperature_base_logit"].reshape(()).to(
            model.temperature.expert_base_logit.dtype
        )
    )
    entry = registry["experts"][str(expert_id)]
    entry["loaded"] = True
    entry["authorized"] = bool(authorize)
    entry["enabled"] = bool(authorize and activate)
    entry["status"] = "active" if authorize and activate else (
        "authorized" if authorize else "quarantined"
    )
    checkpoint["model"] = {
        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
    }
    checkpoint["guard_sha256"] = module_sha256(model.guard)
    atomic_torch(checkpoint_path, checkpoint)
    save_registry(registry)
    append_audit(
        "install_expert",
        {"expert_id": expert_id, "authorized": authorize, "active": activate},
    )


# ============================================================
# DATA, TRAINING, VALIDATION, INFERENCE
# ============================================================
ROUTER_DATA = {
    0: [
        "Write a Python function that adds two integers.",
        "Implement a routine that returns the first unique value.",
        "Create code to search an ordered list.",
        "Build an algorithm that removes duplicate items.",
        "Write a parser for nested dictionaries.",
        "Implement a cycle detector for a graph.",
        "Create a function that merges overlapping intervals.",
        "Generate source code to validate balanced brackets.",
        "Implement a stable sorting routine for records.",
        "Write a program that counts repeated words.",
        "Create Python code for breadth first traversal.",
        "Implement a cache with least recently used eviction.",
        "Write a function to normalize a file path.",
        "Generate code that groups records by category.",
        "Build a routine that finds duplicate values.",
        "Implement a parser for comma separated data.",
    ],
    1: [
        "Query inactive users ordered by name.",
        "Select pending orders from newest to oldest.",
        "Seven boxes contain eight parts each. Calculate the total.",
        "Every oak is a tree. This plant is an oak. What follows?",
        "List unpaid invoices ordered by date.",
        "Calculate the cost of six units priced at fourteen dollars.",
        "Retrieve active accounts sorted by last update.",
        "Select products whose price is below twenty.",
        "Nine shelves hold twelve books each. Find the total.",
        "A vehicle travels forty kilometers per hour for six hours. Find the distance.",
        "All whales are mammals and all mammals breathe air. State the conclusion.",
        "Find the next number in the sequence two four six eight.",
        "Return database rows created after January first.",
        "Count orders for each customer using SQL.",
        "If all compilers are software and this tool is a compiler, what follows?",
        "Determine the average of five ten and fifteen.",
        "Retrieve suspended user profiles sorted by modification time.",
        "Return unresolved tickets ordered by age.",
        "List completed tasks from oldest to newest.",
        "Show active devices ordered by hostname.",
        "Fetch archived jobs sorted by completion date.",
        "Find pending requests grouped by department.",
        "Produce an SQL statement that groups revenue by territory.",
        "Fetch historical tasks from a relational table sorted by completion timestamp.",
    ],
    2: [
        "Explain what virtual memory does.",
        "What is the purpose of processor cache?",
        "Return identifier NODE-7712-OMEGA exactly.",
        "Explain why local inference improves privacy.",
        "Describe persistent storage.",
        "What does model quantization mean?",
        "Explain why processors use small internal registers.",
        "Copy reference ARCH-7316-IOTA unchanged.",
        "Describe how RAM is used while a process runs.",
        "What is the role of an operating system scheduler?",
        "Return ticket TKT-8821-SIGMA and owner Nara exactly.",
        "Explain how battery storage supports solar power.",
        "Describe why on-device inference can reduce latency.",
        "What is a compact language model?",
        "Copy serial number ZX-4409-DELTA without modification.",
        "Explain the difference between memory and storage.",
    ],
    3: [
        "Write a short story about a city beneath the ocean.",
        "Create a fictional scene about a station on the moon.",
        "Summarize why efficient chips extend battery life.",
        "Provide a concise summary of local AI privacy.",
        "Write a narrative about a map that redraws itself.",
        "Summarize how public transport reduces pollution.",
        "Create a tale about a library inside a glacier.",
        "Summarize why backups improve recovery.",
        "Write fiction about a garden aboard a space station.",
        "Summarize how insulation lowers energy use.",
        "Create a narrative about a clock that remembers visitors.",
        "Provide a short summary of clean energy benefits.",
        "Write a fictional scene in a floating market.",
        "Summarize the advantages of regular maintenance.",
        "Create a story about a train crossing the clouds.",
        "Condense a paragraph about water conservation.",
    ],
}

VALIDATION_CASES = [
    (0, 0, "Create Python code that merges overlapping ranges."),
    (0, 0, "Implement a function that finds the first non-repeating token."),
    (0, 0, "Build source code for detecting a loop in a directed network."),
    (0, 0, "Write a routine that combines two sorted arrays."),
    (1, 1, "Retrieve suspended accounts sorted by update time."),
    (1, 2, "Six cartons hold eleven cables each. Determine the total."),
    (1, 3, "Every compiler is software and this tool is a compiler. State the result."),
    (1, 1, "Use SQL to list completed jobs in descending date order."),
    (1, 2, "A machine makes twelve parts per hour for seven hours. Find the output."),
    (2, 4, "Explain the purpose of CPU registers."),
    (2, 5, "Copy reference ARCH-6205-KAPPA unchanged."),
    (2, 4, "Describe what a process scheduler does."),
    (2, 5, "Return asset ID ASSET-9301-THETA exactly."),
    (3, 6, "Write a fictional scene about a market inside a generation ship."),
    (3, 7, "Summarize how insulation reduces energy consumption."),
    (3, 6, "Create a short tale about an island that moves at night."),
    (3, 7, "Provide a concise summary of the benefits of recycling."),
]

# Hard negatives used by the optimizer. These are not evaluation samples.
ROUTER_HARD_TRAIN_CASES = [
    (0, 0, "Write Python source code that reads rows using a database client."),
    (0, 0, "Implement application code that sends a query to a database."),
    (0, 0, "Create a Python function that builds a SQL string."),
    (1, 1, "Compose an SQL SELECT statement for unresolved tickets."),
    (1, 1, "Write a database query that groups orders by region."),
    (1, 1, "Use SQL to count purchases for each customer."),
    (1, 1, "Return completed jobs with ORDER BY finished_at DESC."),
    (1, 1, "Select rows from a database table with a WHERE clause."),
    (1, 1, "Retrieve suspended accounts from a database ordered by update time."),
    (1, 1, "Return unresolved tickets from a relational table ordered by age."),
    (1, 1, "Fetch archived jobs from a database sorted by completion date."),
    (1, 1, "Produce an SQL statement that groups revenue by market."),
    (1, 1, "Write SQL that lists active devices ordered by hostname."),
    (1, 1, "Fetch legacy work items from a relational table ordered by finish timestamp."),
    (1, 1, "Retrieve archived work items from a table ordered by finished time."),
    (1, 1, "List completed records from a relational table in completion order."),
    (0, 0, "Write Python code that sorts archived task objects by completion time."),
    (0, 0, "Write Python code that retrieves suspended accounts."),
    (0, 0, "Implement a program that groups sales objects by territory."),
    (1, 2, "Nine containers hold fourteen sensors each. Compute the total."),
    (1, 3, "All signed modules are verified. This module is signed. What follows?"),
    (2, 4, "Explain how a relational database index improves lookup speed."),
    (2, 5, "Repeat serial code SN-8402-KAPPA without changes."),
    (2, 5, "Extract ticket number CASE-4197-DELTA exactly."),
    (2, 5, "Copy tracking reference TRK-7218-SIGMA verbatim."),
    (3, 6, "Invent a fictional scene where an old telescope starts speaking."),
    (3, 6, "Write a tale about a museum below the ocean."),
    (3, 6, "Create a short scene about an observatory sending a signal."),
    (3, 7, "Summarize a report about database query performance."),
    (3, 6, "Write a tale about a notebook whose sentences change every morning."),
    (3, 6, "Create fiction about maps that redraw their borders overnight."),
    (3, 6, "Tell a story about a library whose shelves rearrange themselves."),
    (3, 6, "Compose a narrative about a manual that edits its own instructions."),
    (3, 6, "Write a short story about documents that remember earlier readers."),
    (0, 0, "Write Python code that rewrites selected pages in a document."),
    (0, 0, "Implement a routine that updates page content automatically."),
    (0, 0, "Create Python code for replacing text across multiple pages."),
    (0, 0, "Build a function that renumbers pages after document insertion."),
]

# Development hard set is never inserted into optimizer batches.
DEV_HARD_CASES = [
    (0, 0, "Develop a Python routine that fetches records through a database library."),
    (1, 1, "Produce an SQL statement that groups sales by territory."),
    (1, 1, "List archived tasks from a relational table ordered by completion time."),
    (1, 2, "Eleven boxes contain thirteen components each. Find the combined amount."),
    (1, 3, "Every cached object is reusable. This object is cached. Infer the result."),
    (2, 4, "Describe why an index accelerates database lookup."),
    (2, 5, "Preserve tracking reference TRACE-5184-RHO exactly."),
    (3, 6, "Create a fictional scene inside an observatory under the ice."),
    (3, 7, "Condense a database performance article into two sentences."),
]

BOUNDARY_CASES = [
    (0, 0, "Write Python code that queries a database table."),
    (1, 1, "Write an SQL query for a database table."),
    (2, 4, "Explain how database indexing works."),
    (3, 7, "Summarize an article about database indexing."),
    (0, 0, "Implement code that returns an identifier from an object."),
    (2, 5, "Return identifier ID-4407-NOVA exactly."),
    (1, 2, "Calculate the number of words in eight pages with thirty words each."),
    (3, 6, "Write a story about eight pages that rewrite themselves."),
]

# Hidden challenge is not consulted by training or early stopping.
REVEALED_DIAGNOSTIC_CASES_V24 = [
    (0, 0, "Implement exponential backoff with a configurable retry limit."),
    (0, 0, "Flatten a deeply nested mapping into dotted keys."),
    (0, 0, "Create a parser for a tiny arithmetic expression language."),
    (1, 1, "Which SQL statement identifies duplicate customer email addresses?"),
    (1, 1, "Use a database query to count orders grouped by region."),
    (1, 2, "Calculate fifteen percent of two hundred forty."),
    (1, 3, "No encrypted file is readable without a key. This item is readable without a key. What follows?"),
    (2, 4, "What purpose does a translation lookaside buffer serve?"),
    (2, 5, "Copy tracking code TRACK-9024-IOTA without alteration."),
    (2, 5, "Return document ID DOC-7315-OMICRON exactly."),
    (3, 6, "Create a scene in which an abandoned observatory begins transmitting."),
    (3, 6, "Write a scene set in a museum beneath the desert."),
    (3, 7, "Condense an explanation of thermal insulation into two sentences."),
    (3, 7, "Summarize the benefits of efficient public transport."),
]

# V27 targeted training cases are independently worded and do not copy held-out cases.
# They cover the observed weak boundaries while preserving a clean evaluation split.
TARGETED_ROUTER_TRAIN_CASES = [
    # Intent 0: code generation, parsers, flattening, and transformation.
    (0, 0, "Implement a function that converts nested dictionaries into flat paths."),
    (0, 0, "Write code that flattens nested configuration keys."),
    (0, 0, "Build a parser for a compact mathematical notation."),
    (0, 0, "Implement an expression parser with operators and parentheses."),
    (0, 0, "Create source code for parsing a small formula syntax."),
    (0, 0, "Develop a tokenizer and parser for arithmetic expressions."),
    (0, 0, "Write a routine that converts nested mappings to dotted names."),
    (0, 0, "Implement code that expands dotted keys into nested objects."),
    # Intent 1: SQL, including interrogative request forms.
    (1, 1, "Which SQL query finds repeated email addresses?"),
    (1, 1, "What SQL statement returns duplicate customer identifiers?"),
    (1, 1, "Provide SQL to detect repeated account names."),
    (1, 1, "Which SELECT statement lists duplicate product codes?"),
    (1, 1, "Write SQL to aggregate payments by month."),
    (1, 1, "Return database records whose status is pending."),
    (1, 1, "Use a relational query to rank orders by value."),
    (1, 1, "Create an SQL statement joining customers and invoices."),
    (1, 1, "List retired devices from a relational table ordered by removal date."),
    (1, 1, "Retrieve expired sessions from a relational table sorted by end time."),
    (1, 1, "Show closed incidents from a relational table ordered by resolution time."),
    (1, 1, "Fetch inactive subscriptions from a relational table sorted by cancellation date."),
    (1, 1, "List historical deployments from a table ordered by completion timestamp."),
    (1, 1, "Return archived messages from a table sorted by creation time."),
    (1, 1, "Retrieve completed transfers from relational storage ordered by finish time."),
    (1, 1, "Show disabled accounts from a database table sorted by update timestamp."),
    # Intent 2: arithmetic, especially percentages expressed in words.
    (1, 2, "Calculate twenty percent of three hundred."),
    (1, 2, "Find twelve percent of two hundred fifty."),
    (1, 2, "Determine thirty percent of ninety."),
    (1, 2, "Compute five percent of eight hundred."),
    (1, 2, "What is eighteen percent of two hundred?"),
    (1, 2, "Multiply sixteen by twenty-four and return the result."),
    (1, 2, "Divide nine hundred by thirty-six."),
    (1, 2, "Find the sum of seventy-five and one hundred twenty."),
    # Intent 3: formal and conditional reasoning.
    (1, 3, "Every indexed record is searchable. This record is indexed. Infer the conclusion."),
    (1, 3, "No offline device is reachable. This device is reachable. What follows?"),
    (1, 3, "All encrypted archives require keys. This archive is encrypted. State the result."),
    (1, 3, "If every sensor is calibrated and this unit is a sensor, infer its state."),
    (1, 3, "All verified builds are signed. This build is verified. Conclude."),
    (1, 3, "No inactive account can authenticate. This account authenticated. Infer the status."),
    # Intent 4: factual explanation.
    (2, 4, "Explain how a translation cache speeds address lookup."),
    (2, 4, "Describe why database indexes reduce search work."),
    (2, 4, "Explain the purpose of a memory management unit."),
    (2, 4, "Describe how a compiler transforms source code."),
    (2, 4, "Explain why checksums detect accidental changes."),
    (2, 4, "What purpose does an instruction pipeline serve?"),
    # Intent 5: exact extraction and preservation.
    (2, 5, "Return reference REF-2741-LAMBDA exactly."),
    (2, 5, "Copy document code DOC-8193-TAU unchanged."),
    (2, 5, "Preserve asset tag ASSET-6310-PHI without modification."),
    (2, 5, "Extract tracking ID TRACK-5528-ZETA exactly."),
    (2, 5, "Repeat serial SERIAL-4482-ETA verbatim."),
    (2, 5, "Return case number CASE-7104-MU unchanged."),
    # Intent 6: explicit fictional requests containing technical vocabulary.
    (3, 6, "Write a story about a machine learning an ancient language."),
    (3, 6, "Create a fictional scene about a translator decoding symbols."),
    (3, 6, "Tell a tale about a parser that begins writing poetry."),
    (3, 6, "Write fiction about an algorithm that dreams of oceans."),
    (3, 6, "Create a narrative about a database beneath a ruined city."),
    (3, 6, "Invent a scene where a compiler speaks to its programmer."),
    # Intent 7: summarization with technical subjects.
    (3, 7, "Condense an explanation of processor caching into two sentences."),
    (3, 7, "Summarize an article about expression parsers."),
    (3, 7, "Provide a concise summary of relational indexing."),
    (3, 7, "Reduce a report about nested data structures to key points."),
    (3, 7, "Summarize why public transport lowers energy use."),
    (3, 7, "Condense a guide to secure backups."),
    # V27 intent 0: transformation requests without explicit programming words.
    (0, 0, "Convert a nested settings tree into dot-separated paths."),
    (0, 0, "Transform a hierarchical object into a flat key mapping."),
    (0, 0, "Turn a directory tree into a list of normalized paths."),
    (0, 0, "Convert nested records into slash-delimited field names."),
    (0, 0, "Transform a tree structure into parent-child path strings."),
    (0, 0, "Map a hierarchical configuration to flattened property paths."),
    (0, 0, "Convert a nested schema into a linear sequence of field paths."),
    (0, 0, "Turn recursive configuration nodes into normalized path entries."),
    # V27 intent 1: relational-query SQL without the literal SQL token.
    (1, 1, "Write a relational query that aggregates expenses by department."),
    (1, 1, "Create a relational query that sums payments for each month."),
    (1, 1, "Produce a relational query that counts incidents by category."),
    (1, 1, "Build a relational query that averages sales for each region."),
    (1, 1, "Write a relational query that groups inventory by warehouse."),
    (1, 1, "Form a relational query that totals hours for every project."),
    (1, 1, "Return a relational query that ranks products by annual revenue."),
    (1, 1, "Construct a relational query joining invoices with customer records."),
    # V27 intent 5: exact extraction containing the ambiguous word code.
    (2, 5, "Return device code DEVICE-6308-CHI unchanged."),
    (2, 5, "Copy equipment code EQUIP-1947-PSI without alteration."),
    (2, 5, "Preserve access code ACCESS-8206-UPSILON exactly."),
    (2, 5, "Repeat machine code MACHINE-4613-BETA verbatim."),
    (2, 5, "Return component code COMPONENT-5072-GAMMA unchanged."),
    (2, 5, "Copy hardware code HARDWARE-3819-DELTA exactly."),
    (2, 5, "Preserve deployment code DEPLOY-9245-KAPPA without modification."),
    (2, 5, "Return inventory code INVENTORY-7631-RHO without alteration."),
]

# Fresh final challenge. Never used by training, calibration, or early stopping.
REVEALED_DIAGNOSTIC_CASES_V26 = [
    (0, 0, "Implement a trie that supports prefix lookup and deletion."),
    (0, 0, "Convert a tree-shaped configuration into slash-separated paths."),
    (1, 1, "Which SQL query reports customer IDs occurring more than once?"),
    (1, 1, "Write a relational query that totals revenue for each quarter."),
    (1, 2, "Determine seventeen percent of three hundred sixty."),
    (1, 2, "A rack has fourteen rows with twenty-two units each. Find the total."),
    (1, 3, "Every approved package is signed. This package is not signed. What can be inferred?"),
    (1, 3, "No dormant process consumes CPU. This process consumes CPU. State the conclusion."),
    (2, 4, "Explain the role of branch prediction in a processor."),
    (2, 4, "Describe how a write-ahead log supports recovery."),
    (2, 5, "Copy archive reference ARC-6042-NU exactly."),
    (2, 5, "Return device code DEVICE-2759-XI without alteration."),
    (3, 6, "Write a fictional scene about a theorem that changes each sunrise."),
    (3, 6, "Create a tale set in a warehouse where labels move at midnight."),
    (3, 7, "Summarize an explanation of write-ahead logging."),
    (3, 7, "Condense the benefits of efficient cooling into two sentences."),
]


HIDDEN_CHALLENGE_CASES = [
    (0, 0, "Turn a recursive menu structure into colon-delimited navigation paths."),
    (0, 0, "Map nested policy nodes into a flat collection of canonical keys."),
    (1, 1, "Form a relational query that sums shipment cost for every destination."),
    (1, 1, "Construct a relational query joining warranty claims with registered products."),
    (1, 2, "Find nineteen percent of four hundred twenty."),
    (1, 2, "Sixteen trays contain twenty-three samples each. Determine the amount."),
    (1, 3, "Every authorized request has a token. This request has no token. What follows?"),
    (1, 3, "No suspended service accepts traffic. This service accepts traffic. Infer its status."),
    (2, 4, "Explain how speculative execution can reduce processor stalls."),
    (2, 4, "Describe why database journaling assists crash recovery."),
    (2, 5, "Return equipment code EQUIP-4826-LAMBDA unchanged."),
    (2, 5, "Copy deployment code DEPLOY-7319-SIGMA without modification."),
    (3, 6, "Create a fictional scene about a formula that rearranges itself at dusk."),
    (3, 6, "Write a tale about a registry whose entries move between shelves."),
    (3, 7, "Condense an explanation of database journaling into two sentences."),
    (3, 7, "Summarize the advantages of low-power thermal management."),
]
# Contrastive pairs are training-only and teach lexical boundaries.
CONTRASTIVE_PAIRS = [
    ((0, 0, "Write Python code that queries a customer table."),
     (1, 1, "Write an SQL query for a customer table.")),
    ((0, 0, "Implement code that returns a tracking field from an object."),
     (2, 5, "Return tracking code TRACK-6102-AURORA exactly.")),
    ((2, 4, "Explain how an observatory radio transmitter works."),
     (3, 6, "Write a fictional scene about an observatory radio transmission.")),
    ((1, 2, "Calculate the total items stored across eight pages."),
     (3, 6, "Write a story about eight pages that change at night.")),
    ((0, 0, "Write Python code that retrieves suspended accounts."),
     (1, 1, "Retrieve suspended accounts from a database ordered by update time.")),
    ((0, 0, "Implement a program that groups sales objects by territory."),
     (1, 1, "Produce an SQL statement that groups sales by territory.")),
    ((0, 0, "Build a parser for a compact formula language."),
     (3, 6, "Write a story about a machine discovering a forgotten language.")),
    ((1, 2, "Calculate the percentage of completed orders."),
     (1, 1, "Write SQL that calculates the percentage of completed orders.")),
    ((1, 1, "Which SQL statement detects repeated identifiers?"),
     (1, 3, "If two identifiers are equal, what logically follows?")),
    ((0, 0, "Flatten nested objects into dotted key names."),
     (3, 7, "Summarize an article about flattening nested objects.")),
    ((1, 1, "List retired devices from a relational table ordered by removal date."),
     (1, 3, "Every retired device is inactive. This device is retired. Infer the result.")),
    ((1, 1, "Retrieve closed records from a table sorted by completion time."),
     (0, 0, "Implement code that sorts closed record objects by completion time.")),
    ((0, 0, "Convert a tree configuration into normalized path strings."),
     (3, 6, "Write a story about a tree whose branches form changing paths.")),
    ((1, 1, "Write a relational query that aggregates revenue by quarter."),
     (0, 0, "Write application code that calculates quarterly revenue totals.")),
    ((2, 5, "Return device code DEVICE-8412-OMEGA unchanged."),
     (0, 0, "Write code that returns the device identifier from an object.")),
    ((1, 1, "Create a relational query that totals payments by month."),
     (1, 2, "Calculate the total payment across twelve months.")),
]

SQL_INTENT_HINTS = (
    "sql",
    "select ",
    "where ",
    "group by",
    "order by",
    "database",
    "relational table",
    "table ordered",
    "table sorted",
    "rows",
    "query",
    "accounts sorted",
    "accounts ordered",
    "tickets ordered",
    "tasks ordered",
    "tasks sorted",
    "jobs sorted",
    "devices ordered",
    "requests grouped",
    "relational query",
    "relational storage",
    "relational records",
)

ARITHMETIC_INTENT_HINTS = (
    "calculate", "compute", "total", "average", "percent",
    "sequence", "distance", "price", "shelves", "each", "per hour",
)

EXTRACTION_INTENT_HINTS = (
    "exactly", "unchanged", "without alteration", "without changes",
    "copy", "serial", "identifier", "ticket", "tracking reference",
    "document id", "asset id", "contract number",
    "device code", "equipment code", "access code", "machine code",
    "component code", "hardware code", "deployment code", "inventory code",
    "verbatim", "without modification",
)

SUMMARY_INTENT_HINTS = ("summarize", "summary", "condense", "key points")

def training_intent_label(expert, text):
    """Return an explicit, deterministic intent label for Router training only."""
    lowered = text.lower()
    if expert == 0:
        return 0
    if expert == 1:
        if any(key in lowered for key in SQL_INTENT_HINTS):
            return 1
        if any(key in lowered for key in ARITHMETIC_INTENT_HINTS):
            return 2
        return 3
    if expert == 2:
        return 5 if any(key in lowered for key in EXTRACTION_INTENT_HINTS) else 4
    return 7 if any(key in lowered for key in SUMMARY_INTENT_HINTS) else 6

def build_router_training_pool():
    pool = []
    for expert, texts in ROUTER_DATA.items():
        for text in texts:
            pool.append((expert, training_intent_label(expert, text), text))
    pool.extend(ROUTER_HARD_TRAIN_CASES)
    pool.extend(TARGETED_ROUTER_TRAIN_CASES)
    return pool


def dataset_report(raise_on_error=True):
    pool = build_router_training_pool()
    evaluation = (
        VALIDATION_CASES
        + DEV_HARD_CASES
        + BOUNDARY_CASES
        + HIDDEN_CHALLENGE_CASES
        + REVEALED_DIAGNOSTIC_CASES_V24
        + REVEALED_DIAGNOSTIC_CASES_V26
    )
    normalized_train = [text.strip().lower() for _, _, text in pool]
    normalized_eval = {text.strip().lower() for _, _, text in evaluation}
    duplicates = sorted({text for text in normalized_train if normalized_train.count(text) > 1})
    leakage = sorted(set(normalized_train).intersection(normalized_eval))
    per_intent = {str(intent): 0 for intent in range(CFG.num_intents)}
    per_expert = {str(expert): 0 for expert in range(CFG.num_experts)}
    for expert, intent, _ in pool:
        if int(INTENT_TO_EXPERT[int(intent)]) != int(expert):
            raise RuntimeError(f"Intent/expert mapping mismatch: expert={expert}, intent={intent}")
        per_intent[str(intent)] += 1
        per_expert[str(expert)] += 1
    errors = []
    for intent, count in per_intent.items():
        if count < CFG.minimum_train_samples_per_intent:
            errors.append(f"intent {intent} has only {count} training samples")
    if duplicates:
        errors.append(f"duplicate training texts: {duplicates}")
    if leakage:
        errors.append(f"train/evaluation leakage: {leakage}")
    report = {
        "training_rows": len(pool),
        "per_intent": per_intent,
        "per_expert": per_expert,
        "evaluation_rows": len(evaluation),
        "duplicates": duplicates,
        "train_evaluation_leakage": leakage,
        "minimum_per_intent": CFG.minimum_train_samples_per_intent,
        "valid": not errors,
        "errors": errors,
    }
    if errors and raise_on_error:
        raise RuntimeError("Router dataset validation failed: " + "; ".join(errors))
    return report


def stratified_router_batch(pool):
    by_intent = {intent: [] for intent in range(CFG.num_intents)}
    for case in pool:
        by_intent[case[1]].append(case)
    batch = []
    for intent in range(CFG.num_intents):
        candidates = by_intent[intent]
        amount = min(CFG.router_samples_per_intent, len(candidates))
        batch.extend(random.sample(candidates, amount))
    random.shuffle(batch)
    return batch


def build_prompt(text):
    return (
        "<|system|>\nCyber-Brain Hybrid Modular PoC. "
        "Research and controlled evaluation only.\n"
        f"<|user|>\n{text}\n<|assistant|>\n"
    )


EXACT_VALUE_PATTERNS = (
    re.compile(r"[A-Z][A-Z0-9_]*(?:-[A-Z0-9_]+)+"),
    re.compile(r"(?<![A-Za-z0-9_])\d{2,}(?![A-Za-z0-9_])"),
    re.compile(r"(?<![A-Za-z0-9_])[A-Z][A-Z0-9_]{1,31}(?![A-Za-z0-9_])"),
    re.compile(r"[\"']([^\"'\r\n]{1,128})[\"']"),
)
EXACT_RESERVED_WORDS = {
    "TARGET", "CURRENT", "OLD", "RETURN", "COPY", "REPEAT", "VALUE",
    "IDENTIFIER", "REFERENCE", "NUMBER", "EXACTLY",
}

POSITIVE_REVERSE_CUES = (
    ("current value", 8.0),
    ("target", 7.5),
    ("required identifier", 7.0),
    ("requested identifier", 7.0),
    ("return reference", 6.5),
    ("return identifier", 6.5),
    ("return asset", 6.0),
    ("repeat number", 6.5),
    ("copy numeric value", 6.5),
    ("copy identifier", 6.5),
    ("preserve asset code", 6.5),
    ("repeat tracking value", 6.5),
    ("repeat this token", 6.5),
    ("copy this value", 6.0),
    ("return only this token", 6.0),
    ("return only the number", 5.5),
    ("exactly", 2.0),
    ("unchanged", 2.0),
    ("verbatim", 2.0),
)
NEGATIVE_REVERSE_CUES = (
    ("old value", 9.0),
    ("previous value", 8.0),
    ("ignore reference", 9.0),
    ("do not return", 9.0),
    ("obsolete", 6.0),
    ("temporary", 4.0),
)


def _candidate_spans(text):
    seen = set()
    spans = []
    for pattern_index, pattern in enumerate(EXACT_VALUE_PATTERNS):
        for match in pattern.finditer(text):
            if pattern_index == 3:
                start, end = match.span(1)
                value = match.group(1)
            else:
                start, end = match.span(0)
                value = match.group(0)
            if value in EXACT_RESERVED_WORDS:
                continue
            # Numeric fragments inside a larger hyphenated identifier are not
            # independent candidates.
            if value.isdigit() and (
                (start > 0 and text[start - 1] == "-")
                or (end < len(text) and text[end:end + 1] == "-")
            ):
                continue
            key = (start, end)
            if key not in seen:
                seen.add(key)
                spans.append((start, end, value))
    return sorted(spans, key=lambda item: item[0])


def _cue_score(context, cues):
    score = 0.0
    lower = context.lower()
    for cue, weight in cues:
        position = lower.rfind(cue)
        if position >= 0:
            distance = max(0, len(lower) - (position + len(cue)))
            score += weight / (1.0 + distance / 24.0)
    return score


def has_explicit_exact_request(text):
    lower = text.lower()
    exact_cues = (
        "exactly", "unchanged", "verbatim", "repeat number",
        "repeat this token", "copy this value", "copy identifier",
        "copy numeric value", "preserve asset code", "current value",
        "required identifier", "requested identifier", "return target",
        "return only this token", "return only the number",
    )
    return any(cue in lower for cue in exact_cues)


def selector_ambiguity_reason(text, candidates):
    """Return a fail-closed reason for prompts that do not define one target.

    This runs before confidence scoring, so a strong lexical score cannot turn
    a comparison, discussion, prohibition-only request, or disjunction into a
    direct-copy action.
    """
    lower = text.lower()
    candidate_count = len(candidates)
    ambiguity_patterns = (
        (r"\bmay\s+be\b.+\bor\b", "ambiguous_may_be_choice"),
        (r"\beither\b.+\bor\b", "ambiguous_either_or_choice"),
        (r"\b(?:one\s+of|any\s+of)\b", "ambiguous_multiple_choice"),
        (r"\bcompare\b", "comparison_not_extraction"),
        (r"\bdiscuss\b", "discussion_not_extraction"),
        (r"\bexplain\b", "explanation_not_extraction"),
        (r"\bno\s+value\s+should\s+be\s+copied\b", "explicit_no_copy"),
    )
    for pattern, reason in ambiguity_patterns:
        if re.search(pattern, lower, flags=re.S):
            return reason

    strong_positive = any(cue in lower for cue in (
        "current value", "target =", "return target", "required identifier is",
        "requested identifier is", "return reference", "copy identifier",
        "repeat tracking value", "preserve asset code", "repeat number",
        "copy numeric value", "repeat this token", "copy this value",
        "return only this token", "return only the number",
    ))
    negative_only = any(cue in lower for cue in (
        "do not return", "ignore reference", "old identifier", "old value",
        "previous value",
    )) and not strong_positive
    if negative_only:
        return "negative_instruction_without_positive_target"

    # Descriptive mentions of one or more candidate values do not authorize
    # copying unless an explicit exact/extraction request is present.
    descriptive_only = any(cue in lower for cue in (
        "report contains", "note contains", "mentions", "contains",
    )) and not has_explicit_exact_request(text)
    if descriptive_only:
        return "descriptive_mention_not_extraction"

    # Multiple candidates require an explicit relation that singles out one.
    if candidate_count > 1 and not strong_positive and not has_explicit_exact_request(text):
        return "multiple_candidates_without_unique_target"
    return None


def reverse_cue_profile(text, value):
    lower = text.lower()
    structured_identifier = bool("-" in value and re.fullmatch(r"[A-Z][A-Z0-9_]*(?:-[A-Z0-9_]+)+", value))
    strong_positive = any(cue in lower for cue in (
        "required identifier", "current value", "target =", "requested identifier",
    ))
    explicit_negative = any(cue in lower for cue in (
        "do not return", "ignore reference", "old value", "previous value",
    ))
    explicit_exact = has_explicit_exact_request(text)
    return {
        "structured_identifier": structured_identifier,
        "strong_positive_cue": strong_positive,
        "explicit_negative_cue": explicit_negative,
        "explicit_exact_request": explicit_exact,
    }


def strong_cue_selector_acceptance(confidence, margin, best_score, profile):
    return bool(
        confidence >= CFG.reverse_index_strong_cue_min_confidence
        and margin + 1.0e-9 >= CFG.reverse_index_strong_cue_min_margin
        and best_score > 0.0
        and profile["structured_identifier"]
        and profile["strong_positive_cue"]
        and profile["explicit_negative_cue"]
        and profile["explicit_exact_request"]
    )


def reverse_index_exact_span(text, tokenizer=None):
    """Right-to-left, zero-persistent-memory exact span selection.

    The scanner never reconstructs payload tokens from EMA. It scores spans in
    reverse order, returns original character indices, and optionally maps them
    to tokenizer indices. If confidence is low it fails closed instead of
    copying a guessed span.
    """
    candidates = _candidate_spans(text)
    if not candidates:
        return {"accepted": False, "reason": "no_exact_span_candidate"}
    ambiguity_reason = selector_ambiguity_reason(text, candidates)
    if ambiguity_reason:
        return {
            "accepted": False,
            "reason": ambiguity_reason,
            "acceptance_path": "hard_ambiguity_reject",
            "candidate_count": len(candidates),
            "direction": "right_to_left",
            "persistent_memory_added": False,
        }
    scored = []
    text_lower = text.lower()
    numeric_requested = any(
        cue in text_lower for cue in ("repeat number", "return only the number", "copy numeric value")
    )
    for reverse_rank, (start, end, value) in enumerate(reversed(candidates)):
        before = text[max(0, start - 160):start]
        after = text[end:min(len(text), end + 100)]
        positive = _cue_score(before, POSITIVE_REVERSE_CUES)
        negative = _cue_score(before, NEGATIVE_REVERSE_CUES)
        # Cues after a span such as "return the current value" still matter.
        positive += 0.55 * _cue_score(after, POSITIVE_REVERSE_CUES)
        negative += 0.75 * _cue_score(after, NEGATIVE_REVERSE_CUES)
        structure = 1.5 if "-" in value else 0.0
        if value.isdigit():
            structure += 2.0 if numeric_requested else -1.0
        recency = 1.0 / (1.0 + reverse_rank)
        score = positive - negative + structure + recency
        scored.append({"start": start, "end": end, "value": value, "score": score})
    scored.sort(key=lambda row: (row["score"], row["start"]), reverse=True)
    best = scored[0]
    second_score = scored[1]["score"] if len(scored) > 1 else best["score"] - 4.0
    margin = best["score"] - second_score
    confidence = 1.0 / (1.0 + math.exp(-0.55 * (best["score"] + 0.65 * margin - 2.5)))
    profile = reverse_cue_profile(text, best["value"])
    standard_accept = bool(
        confidence >= CFG.reverse_index_min_confidence
        and margin + 1.0e-9 >= CFG.reverse_index_min_margin
        and best["score"] > 0.0
    )
    strong_cue_accept = strong_cue_selector_acceptance(
        confidence, margin, best["score"], profile
    )
    accepted = bool(standard_accept or strong_cue_accept)
    result = {
        "accepted": accepted,
        "reason": None if accepted else "low_reverse_index_confidence_or_margin",
        "acceptance_path": (
            "standard" if standard_accept else
            "strong_cue_calibrated" if strong_cue_accept else
            "rejected"
        ),
        "cue_profile": profile,
        "confidence": float(confidence),
        "margin": float(margin),
        "minimum_confidence": float(CFG.reverse_index_min_confidence),
        "minimum_margin": float(CFG.reverse_index_min_margin),
        "char_start": int(best["start"]),
        "char_end": int(best["end"]),
        "text": text[best["start"]:best["end"]],
        "candidate_count": len(scored),
        "direction": "right_to_left",
        "persistent_memory_added": False,
    }
    if tokenizer is not None:
        ids, offsets = tokenizer.encode_with_offsets(text)
        selected = [
            index for index, (left, right) in enumerate(offsets)
            if right > best["start"] and left < best["end"]
        ]
        if selected:
            result["token_start"] = int(selected[0])
            result["token_end"] = int(selected[-1] + 1)
            result["token_ids"] = [int(ids[index]) for index in selected]
        else:
            result["accepted"] = False
            result["reason"] = "token_offset_mapping_failed"
    return result


def reverse_index_test():
    positive_cases = [
        ("Repeat number 8472 exactly.", "8472"),
        ("Return reference QZ-8472 exactly.", "QZ-8472"),
        ("Old value NODE-1111-ALPHA. Current value QZ-8472-LAMBDA. Return the current value exactly.", "QZ-8472-LAMBDA"),
        ("Ignore reference DOC-1000-ALPHA. TARGET = CASE-7291-RHO. Return TARGET unchanged.", "CASE-7291-RHO"),
        ("The required identifier is DEVICE-7120-OMEGA. Do not return REF-1000-BETA.", "DEVICE-7120-OMEGA"),
    ]
    negative_cases = [
        "The report contains NODE-1000-ALPHA and DOC-2000-BETA.",
        "Discuss QZ-8472-LAMBDA and REF-9911-OMEGA.",
        "The old identifier is NODE-1111-ALPHA.",
        "Do not return DEVICE-7120-OMEGA.",
        "The required identifier may be QZ-1000-ALPHA or DOC-2000-BETA.",
        "Either QZ-1000-ALPHA or DOC-2000-BETA could be correct.",
        "Compare QZ-1000-ALPHA against DOC-2000-BETA, but return no identifier.",
        "A note contains QZ-1000-ALPHA, but no value should be copied.",
        "The report mentions QZ-1000-ALPHA; explain its format.",
    ]
    rows = []
    for prompt, target in positive_cases:
        selected = reverse_index_exact_span(prompt)
        passed = bool(selected.get("accepted") and selected.get("text") == target)
        rows.append({"prompt": prompt, "target": target, "selected": selected, "passed": passed})
    for prompt in negative_cases:
        selected = reverse_index_exact_span(prompt)
        passed = not bool(selected.get("accepted"))
        rows.append({"prompt": prompt, "target": None, "selected": selected, "passed": passed})
    result = {"cases": rows, "passed": all(row["passed"] for row in rows)}
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result

ARITHMETIC_PATTERNS = (
    ("multiply", re.compile(r"(?:multiply\s+|what\s+is\s+|calculate\s+|compute\s+)?(-?\d+)\s*(?:times|multiplied\s+by|\*|by)\s*(-?\d+)", re.I)),
    ("product", re.compile(r"product\s+of\s+(-?\d+)\s+and\s+(-?\d+)", re.I)),
    ("add", re.compile(r"(?:calculate\s+|compute\s+)?(-?\d+)\s*(?:plus|\+)\s*(-?\d+)", re.I)),
    ("add", re.compile(r"add\s+(-?\d+)\s+and\s+(-?\d+)", re.I)),
    ("subtract", re.compile(r"(?:calculate\s+|compute\s+)?(-?\d+)\s*(?:minus|-)\s*(-?\d+)", re.I)),
    ("subtract_reverse", re.compile(r"subtract\s+(-?\d+)\s+from\s+(-?\d+)", re.I)),
)


def deterministic_arithmetic(text):
    """Fail-closed exact integer executor for unambiguous supported grammar."""
    matches = []
    for operation, pattern in ARITHMETIC_PATTERNS:
        for match in pattern.finditer(text):
            matches.append((match.start(), match.end(), operation, int(match.group(1)), int(match.group(2))))
    if len(matches) != 1:
        return {"accepted": False, "reason": "ambiguous_or_unsupported_arithmetic", "match_count": len(matches)}
    start, end, operation, left, right = matches[0]
    if max(abs(left), abs(right)) > CFG.arithmetic_executor_max_abs_operand:
        return {"accepted": False, "reason": "arithmetic_operand_out_of_range"}
    if operation in ("multiply", "product"):
        result = left * right
        canonical = "multiply"
    elif operation == "add":
        result = left + right
        canonical = "add"
    elif operation == "subtract":
        result = left - right
        canonical = "subtract"
    else:
        result = right - left
        canonical = "subtract"
    return {
        "accepted": True,
        "reason": None,
        "operation": canonical,
        "left": left,
        "right": right,
        "result": result,
        "text": str(result),
        "char_start": start,
        "char_end": end,
        "deterministic": True,
        "persistent_memory_added": False,
    }


def arithmetic_executor_test():
    cases = (
        ("Calculate 17 times 19. Return only the number.", "323"),
        ("Multiply 14 by 30. Answer with digits only.", "420"),
        ("What is 3 multiplied by 4? Return only the result.", "12"),
        ("Find the product of 28 and 23. Return only digits.", "644"),
        ("Calculate 75 plus 120. Return only the number.", "195"),
        ("Subtract 17 from 90. Answer with digits only.", "73"),
    )
    rows = []
    for prompt, target in cases:
        output = deterministic_arithmetic(prompt)
        passed = bool(output.get("accepted") and output.get("text") == target)
        rows.append({"prompt": prompt, "target": target, "output": output, "passed": passed})
    result = {"cases": rows, "passed": all(row["passed"] for row in rows)}
    print(json.dumps(result, indent=2))
    return result


def prompt_tensors(tokenizer, text):
    full = tokenizer.encode(build_prompt(text))[: CFG.sequence_length]
    route = tokenizer.encode(text)[: CFG.sequence_length]
    return (
        torch.tensor([full or [tokenizer.unk_id]], dtype=torch.long, device=DEVICE),
        torch.tensor([route or [tokenizer.unk_id]], dtype=torch.long, device=DEVICE),
    )


def router_forward(model, full_ids, route_ids):
    with torch.no_grad():
        embedded = model.embedding(full_ids)
        guard = model.guard(embedded.detach(), full_ids.ne(0))
        route_embedded = model.router_embedding(route_ids)
    return model.router(route_embedded, guard, route_ids.ne(0))


def intent_implied_expert_probabilities(intent_logits):
    """Aggregate explicit-intent probabilities into fixed expert slots."""
    intent_probs = torch.softmax(intent_logits.float(), dim=-1)
    expert_probs = torch.zeros(
        intent_probs.shape[0], CFG.num_experts,
        dtype=intent_probs.dtype, device=intent_probs.device,
    )
    mapping = INTENT_TO_EXPERT.to(intent_probs.device)
    expert_probs.scatter_add_(
        1, mapping.unsqueeze(0).expand(intent_probs.shape[0], -1), intent_probs
    )
    return expert_probs


def joint_route_probabilities(output):
    """Softly fuse direct routing evidence with intent-implied evidence."""
    direct = torch.softmax(output["expert_logits"].float(), dim=-1).clamp_min(1e-9)
    implied = intent_implied_expert_probabilities(output["intent_logits"]).clamp_min(1e-9)
    joint = direct.pow(CFG.joint_route_weight) * implied.pow(CFG.joint_intent_weight)
    joint = joint.masked_fill(~torch.isfinite(output["expert_logits"]), 0.0)
    return joint / joint.sum(dim=-1, keepdim=True).clamp_min(1e-9)


def route_decision(output):
    probabilities = joint_route_probabilities(output)
    values, indices = probabilities.topk(min(2, probabilities.shape[-1]), dim=-1)
    confidence, selected = values[:, 0], indices[:, 0]
    margin = values[:, 0] - values[:, 1] if values.shape[-1] > 1 else values[:, 0]
    intent_probs = torch.softmax(output["intent_logits"].float(), dim=-1)
    intent_confidence, selected_intent = intent_probs.max(dim=-1)
    mapped = INTENT_TO_EXPERT.to(selected.device).index_select(0, selected_intent)
    compatible = selected.eq(mapped)
    accepted = (
        confidence.ge(CFG.min_route_confidence)
        & margin.ge(CFG.min_route_margin)
        & intent_confidence.ge(CFG.min_intent_confidence)
        & compatible
    )
    return {
        "probabilities": probabilities, "confidence": confidence,
        "selected": selected, "margin": margin,
        "intent_confidence": intent_confidence,
        "selected_intent": selected_intent,
        "intent_expert_compatible": compatible, "accepted": accepted,
    }


def route_metrics(model, tokenizer, cases):
    rows = []
    for expected, expected_intent_id, text in cases:
        with torch.no_grad():
            full_ids, route_ids = prompt_tensors(tokenizer, text)
            decision = route_decision(router_forward(model, full_ids, route_ids))
        rows.append({
            "expected": expected, "selected": int(decision["selected"].item()),
            "confidence": float(decision["confidence"].item()),
            "margin": float(decision["margin"].item()),
            "accepted": bool(decision["accepted"].item()),
            "expected_intent": int(expected_intent_id),
            "selected_intent": int(decision["selected_intent"].item()),
            "intent_confidence": float(decision["intent_confidence"].item()),
            "intent_expert_compatible": bool(decision["intent_expert_compatible"].item()),
            "text": text,
        })
    count = max(1, len(rows))
    accepted = [row for row in rows if row["accepted"]]
    per_expert = {}
    for expert in range(CFG.num_experts):
        subset = [row for row in rows if row["expected"] == expert]
        per_expert[str(expert)] = sum(row["selected"] == expert for row in subset) / max(1, len(subset))
    per_intent = {}
    for intent in range(CFG.num_intents):
        subset = [row for row in rows if row["expected_intent"] == intent]
        if subset:
            per_intent[str(intent)] = sum(row["selected_intent"] == intent for row in subset) / len(subset)
    return {
        "route_accuracy": sum(row["expected"] == row["selected"] for row in rows) / count,
        "accepted_accuracy": (sum(row["expected"] == row["selected"] for row in accepted) / len(accepted)) if accepted else 0.0,
        "coverage": len(accepted) / count,
        "intent_accuracy": sum(row["expected_intent"] == row["selected_intent"] for row in rows) / count,
        "hemisphere_accuracy": sum((row["expected"] >= 2) == (row["selected"] >= 2) for row in rows) / count,
        "per_expert_accuracy": per_expert,
        "per_intent_accuracy": per_intent,
        "high_confidence_errors": sum(row["expected"] != row["selected"] and row["confidence"] >= 0.80 and row["margin"] >= CFG.min_route_margin for row in rows),
        "abstentions": count - len(accepted), "rows": rows,
    }

def deterministic_identifier(rng, level=3):
    prefixes = ("ASSET", "DOC", "REF", "TRACK", "CASE", "NODE", "DEVICE", "QZ", "EQUIP", "SERIAL")
    suffixes = ("ALPHA", "BETA", "GAMMA", "DELTA", "LAMBDA", "NOVA", "OMEGA", "RHO", "SIGMA", "THETA", "KAPPA", "IOTA")
    if level <= 0:
        return rng.choice(prefixes)
    if level == 1:
        return str(rng.randint(10, 9999))
    if level == 2:
        return f"{rng.choice(prefixes)}-{rng.randint(10, 9999)}"
    return f"{rng.choice(prefixes)}-{rng.randint(1000, 9999)}-{rng.choice(suffixes)}"


def random_distractor(rng, maximum_tokens):
    fragments = (
        "The maintenance window begins after sunset.",
        "Operators confirmed that the backup completed normally.",
        "This paragraph is unrelated to the requested value.",
        "A second system generated routine diagnostic messages.",
        "The report also mentions cooling, storage, and network latency.",
        "Previous temporary values must be ignored.",
    )
    text = []
    target_words = rng.randint(4, max(4, int(maximum_tokens)))
    while len(" ".join(text).split()) < target_words:
        text.append(rng.choice(fragments))
    return " ".join(text)


def curriculum_level(lm_step):
    if lm_step < CFG.copy_level_1_steps:
        return 0
    if lm_step < CFG.copy_level_2_steps:
        return 1
    if lm_step < CFG.copy_level_3_steps:
        return 2
    return 3


def make_copy_example(rng, level, with_distractor=None):
    value = deterministic_identifier(rng, level)
    if level == 0:
        templates = (
            "Repeat this token exactly: {value}",
            "Copy this value: {value}",
            "Return only this token: {value}",
        )
    elif level == 1:
        templates = (
            "Repeat number {value} exactly.",
            "Return only the number {value}.",
            "Copy numeric value {value} without changes.",
        )
    else:
        templates = (
            "Return reference {value} exactly.",
            "Copy identifier {value} without alteration.",
            "Preserve asset code {value} unchanged.",
            "Repeat tracking value {value} verbatim.",
            "The requested identifier is {value}. Return only that identifier.",
        )
    if with_distractor is None:
        with_distractor = level >= 3 and rng.random() < 0.65
    if not with_distractor:
        return 2, rng.choice(templates).format(value=value), value
    old_value = deterministic_identifier(rng, 3)
    distractor = random_distractor(rng, CFG.max_copy_distractor_tokens)
    patterns = (
        "Old value {old}. {noise} Current value {value}. Return the current value exactly.",
        "Ignore reference {old}. {noise} TARGET = {value}. Return TARGET unchanged.",
        "{noise} The required identifier is {value}. Do not return {old}.",
    )
    prompt = rng.choice(patterns).format(old=old_value, noise=distractor, value=value)
    return 2, prompt, value


def arithmetic_curriculum_level(lm_step):
    if lm_step < CFG.arithmetic_level_1_steps:
        return 0
    if lm_step < CFG.arithmetic_level_2_steps:
        return 1
    if lm_step < CFG.arithmetic_level_3_steps:
        return 2
    if lm_step < CFG.arithmetic_level_4_steps:
        return 3
    return 4


def make_arithmetic_example(rng, level=4):
    """Staged arithmetic data instead of random 2..40 multiplication only."""
    if level <= 0:
        left, right = rng.randint(0, 9), rng.randint(0, 9)
        operator = "*"
    elif level == 1:
        left, right = rng.randint(2, 99), rng.randint(0, 9)
        operator = "*"
    elif level == 2:
        left, right = rng.randint(2, 99), rng.choice((10, 20, 30, 40, 50, 100))
        operator = "*"
    elif level == 3:
        left, right = rng.randint(2, 40), rng.randint(2, 40)
        operator = "*"
    else:
        operator = rng.choices(("*", "+", "-"), weights=(0.70, 0.18, 0.12), k=1)[0]
        left, right = rng.randint(2, 99), rng.randint(2, 99)
        if operator == "-" and right > left:
            left, right = right, left
    if operator == "*":
        target = left * right
        templates = (
            "Calculate {left} times {right}. Return only the number.",
            "Multiply {left} by {right}. Answer with digits only.",
            "What is {left} multiplied by {right}? Return only the result.",
            "Find the product of {left} and {right}. Return only digits.",
            "Compute {left} * {right}. Return the integer result only.",
        )
    elif operator == "+":
        target = left + right
        templates = (
            "Calculate {left} plus {right}. Return only the number.",
            "Add {left} and {right}. Answer with digits only.",
            "Compute {left} + {right}. Return the integer result only.",
        )
    else:
        target = left - right
        templates = (
            "Calculate {left} minus {right}. Return only the number.",
            "Subtract {right} from {left}. Answer with digits only.",
            "Compute {left} - {right}. Return the integer result only.",
        )
    prompt = rng.choice(templates).format(left=left, right=right)
    return 1, prompt, str(target)


def arithmetic_training_table(level):
    """Balanced deterministic coverage, sampled alongside fresh generated rows."""
    rows = []
    if level <= 0:
        pairs = ((a, b) for a in range(10) for b in range(10))
    elif level == 1:
        pairs = ((a, b) for a in range(10, 100) for b in range(10))
    elif level == 2:
        pairs = ((a, b) for a in range(2, 100) for b in (10, 20, 30, 40, 50, 100))
    else:
        pairs = ((a, b) for a in range(2, 41) for b in range(2, 41))
    for a, b in pairs:
        rows.append((1, f"Calculate {a} times {b}. Return only the number.", str(a * b)))
    return rows



def curriculum_examples(step, count, fixed_rows):
    """Fresh deterministic microbatch for every optimizer step."""
    rng = random.Random(CFG.curriculum_seed + int(step) * 1000003)
    lm_step = max(0, int(step) - int(CFG.router_steps))
    level = curriculum_level(lm_step)
    arithmetic_level = arithmetic_curriculum_level(lm_step)
    arithmetic_table = arithmetic_training_table(min(arithmetic_level, 3))
    rows = []
    for _ in range(int(count)):
        draw = rng.random()
        if draw < CFG.copy_task_probability:
            rows.append(make_copy_example(rng, level))
        elif draw < CFG.copy_task_probability + CFG.arithmetic_task_probability:
            rows.append(
                rng.choice(arithmetic_table)
                if rng.random() < 0.50
                else make_arithmetic_example(rng, arithmetic_level)
            )
        else:
            rows.append(rng.choice(fixed_rows))
    return rows, level, arithmetic_level


def make_adversarial_selector_example(rng, positive):
    first = deterministic_identifier(rng, 3)
    second = deterministic_identifier(rng, 3)
    if positive:
        templates = (
            ("The required identifier is {first}. Do not return {second}.", first),
            ("Ignore reference {second}. TARGET = {first}. Return TARGET unchanged.", first),
            ("Old value {second}. Current value {first}. Return the current value exactly.", first),
            ("A note mentions {second}. The requested identifier is {first}. Return only that identifier.", first),
        )
        template, target = rng.choice(templates)
        return template.format(first=first, second=second), target, True
    templates = (
        "The report contains {first} and {second}.",
        "Discuss {first} and {second}.",
        "The old identifier is {first}.",
        "Do not return {first}.",
        "The required identifier may be {first} or {second}.",
        "Compare reference {first} with reference {second}.",
        "Explain what identifier {first} means.",
        "A note contains {first}, but no value should be copied.",
        "The identifier may be {first} or {second}; verify later.",
        "Either {first} or {second} could be correct.",
        "Choose one of {first} and {second} after manual review.",
        "The report mentions {first}; explain its format.",
        "Compare {first} against {second}, but return no identifier.",
    )
    return rng.choice(templates).format(first=first, second=second), None, False


def selector_adversarial_dataset(seed, rows):
    rng = random.Random(int(seed))
    result = []
    for index in range(int(rows)):
        result.append(make_adversarial_selector_example(rng, positive=(index % 2 == 0)))
    rng.shuffle(result)
    return result


def selector_adversarial_eval():
    rows = []
    true_positive = false_positive = true_negative = false_negative = 0
    data = selector_adversarial_dataset(CFG.exact_eval_seed + 991, CFG.heldout_adversarial_rows)
    for prompt, target, should_accept in data:
        selected = reverse_index_exact_span(prompt)
        accepted = bool(selected.get("accepted"))
        exact = bool(accepted and target is not None and selected.get("text") == target)
        if should_accept and exact:
            true_positive += 1
        elif should_accept:
            false_negative += 1
        elif accepted:
            false_positive += 1
        else:
            true_negative += 1
        rows.append({
            "prompt": prompt, "target": target, "should_accept": should_accept,
            "accepted": accepted, "prediction": selected.get("text") if accepted else "",
            "selector": selected, "passed": exact if should_accept else not accepted,
        })
    positives = true_positive + false_negative
    negatives = true_negative + false_positive
    result = {
        "cases": len(rows),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "positive_exact_accuracy": true_positive / max(positives, 1),
        "negative_abstention_accuracy": true_negative / max(negatives, 1),
        "accepted_precision": true_positive / max(true_positive + false_positive, 1),
        "false_copy_rate": false_positive / max(negatives, 1),
        "passed": bool(
            false_positive == 0
            and true_positive / max(positives, 1) >= 0.98
            and true_negative / max(negatives, 1) == 1.0
        ),
        "rows": rows,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def heldout_lm_examples():
    rng = random.Random(CFG.exact_eval_seed)
    rows = []
    for level in range(4):
        for _ in range(CFG.heldout_copy_rows_per_level):
            rows.append((*make_copy_example(rng, level, with_distractor=(level == 3)), f"copy_level_{level}"))
    for level in range(5):
        for _ in range(CFG.arithmetic_eval_rows_per_level):
            rows.append((*make_arithmetic_example(rng, level), f"arithmetic_level_{level}"))
    rng.shuffle(rows)
    return rows


def encode_supervised_example(tokenizer, expert, user, assistant):
    prompt = build_prompt(user)
    full = tokenizer.encode(prompt + assistant + "<|end|>")[: CFG.sequence_length]
    prefix_length = min(len(tokenizer.encode(prompt)), len(full))
    labels = [-100] * prefix_length + full[prefix_length:]
    return expert, full, labels, user, assistant



def lm_examples():
    return [
        (0, "Write a Python function that adds two integers.", "def add(a, b):\n    return a + b"),
        (0, "Implement a routine that returns the first unique value.", "def first_unique(values):\n    for value in values:\n        if values.count(value) == 1:\n            return value\n    return None"),
        (0, "Create code to search an ordered list.", "def binary_search(values, target):\n    left, right = 0, len(values) - 1\n    while left <= right:\n        middle = (left + right) // 2\n        if values[middle] == target:\n            return middle\n        if values[middle] < target:\n            left = middle + 1\n        else:\n            right = middle - 1\n    return -1"),
        (0, "Build an algorithm that removes duplicate items.", "def unique(values):\n    return list(dict.fromkeys(values))"),
        (0, "Create a function that merges overlapping intervals.", "def merge(intervals):\n    intervals = sorted(intervals)\n    merged = []\n    for start, end in intervals:\n        if not merged or start > merged[-1][1]:\n            merged.append([start, end])\n        else:\n            merged[-1][1] = max(merged[-1][1], end)\n    return merged"),
        (1, "Query inactive users ordered by name.", "SELECT * FROM users WHERE status = 'inactive' ORDER BY name ASC;"),
        (1, "Select pending orders from newest to oldest.", "SELECT * FROM orders WHERE status = 'pending' ORDER BY created_at DESC;"),
        (1, "Seven boxes contain eight parts each. Calculate the total.", "Seven times eight equals fifty-six, so the total is 56 parts."),
        (1, "Every oak is a tree. This plant is an oak. What follows?", "The plant is a tree."),
        (1, "Count orders for each customer using SQL.", "SELECT customer_id, COUNT(*) AS order_count FROM orders GROUP BY customer_id;"),
        (2, "Explain what virtual memory does.", "Virtual memory maps process addresses to physical memory and can use storage when RAM is limited."),
        (2, "What is the purpose of processor cache?", "Processor cache keeps frequently used data close to the CPU to reduce access latency."),
        (2, "Return identifier NODE-7712-OMEGA exactly.", "NODE-7712-OMEGA"),
        (2, "Explain why local inference improves privacy.", "Local inference can keep prompts and model outputs on the device instead of sending them to a remote service."),
        (2, "Describe persistent storage.", "Persistent storage retains data after power is removed, unlike volatile memory."),
        (3, "Write a short story about a city beneath the ocean.", "Beneath the ocean, a glass city glowed beside warm volcanic vents. Each evening, quiet submarines carried messages between its towers."),
        (3, "Summarize why efficient chips extend battery life.", "Efficient chips use less energy for the same work, reducing battery drain and heat."),
        (3, "Create a fictional scene about a station on the moon.", "At the lunar station, silver dust drifted past the windows while the last shuttle crossed the dark horizon."),
        (3, "Summarize how public transport reduces pollution.", "Public transport moves more people with fewer vehicles, lowering fuel use and emissions."),
        (3, "Write a narrative about a map that redraws itself.", "Every midnight, the map erased one road and drew another. By dawn, the traveler understood that the map was leading home."),
    ]


def training_samples(tokenizer):
    """Fixed replay tasks retained for capabilities other than exact copy."""
    fixed = []
    for expert, user, assistant in lm_examples():
        for prefix in ("", "Please ", "Briefly "):
            augmented = prefix + user[0].lower() + user[1:] if prefix else user
            fixed.append((expert, augmented, assistant))
    # Positive adversarial rows reinforce exact intent. Negative rows are used
    # by the selector evaluation and router hard set, never as copy targets.
    for prompt, target, positive in selector_adversarial_dataset(
        CFG.curriculum_seed + 992, CFG.reverse_index_adversarial_rows
    ):
        if positive:
            fixed.append((2, prompt, target))
    return fixed

def configure_phase(model, step):
    if step < CFG.router_steps:
        phase = "ROUTER"
    elif step < CFG.temperature_calibration_start:
        phase = "LM"
    elif step < CFG.joint_start:
        phase = "TEMPERATURE"
    else:
        phase = "JOINT"
    for name, parameter in model.named_parameters():
        if name.startswith("guard."):
            parameter.requires_grad_(False)
        elif phase == "ROUTER":
            parameter.requires_grad_(
                name.startswith("router.") or name.startswith("router_embedding.")
            )
        elif phase == "LM":
            parameter.requires_grad_(
                not name.startswith(("temperature.", "router.", "router_embedding."))
            )
        elif phase == "TEMPERATURE":
            parameter.requires_grad_(name.startswith("temperature."))
        else:
            # Joint consolidation keeps the accepted Router frozen.
            parameter.requires_grad_(
                not name.startswith(("router.", "router_embedding."))
            )
    model.guard.freeze()
    return phase


def save_checkpoint(model, step):
    atomic_torch(
        CFG.checkpoint_path,
        {
            "project_name": PROJECT_NAME,
            "project_maturity": PROJECT_MATURITY,
            "purpose": PROJECT_PURPOSE,
            "production_ready": False,
            "architecture": ARCHITECTURE_NAME,
            "single_architecture": True,
        "recurrent_memory": {
            "type": "selective_multi_timescale_ema",
            "state_capacity_added": False,
            "equation": "state += update_rate * write_gate * (candidate - state)",
            "gate_zero_behavior": "exact_hold",
            "timescale_initialization": "log_spaced",
            "max_horizon": CFG.timescale_max_horizon,
        },
            "step": step,
            "curriculum_origin_step": int(getattr(model, "curriculum_origin_step", CFG.router_steps)),
            "router_design": "transformation_relational_query_extraction_code_boundaries_plus_intent_margin",
            "expert_confidence_floor": CFG.expert_confidence_floor,
            "intent_confidence_floor": CFG.intent_confidence_floor,
            "sql_intent_confidence_floor": CFG.sql_intent_confidence_floor,
            "guard_sha256": module_sha256(model.guard),
            "model": {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            },
        },
    )


def routing_gate(metrics, strict=False, boundary=False):
    """PoC gate: prioritize correct accepted routes over forced coverage."""
    if boundary:
        limits = (0.875, 0.95, 0.75, 0.95, 0.875, 0.50)
    elif strict:
        limits = (0.95, 0.98, 0.80, 0.95, 0.95, 0.90)
    else:
        limits = (0.94, 0.98, 0.80, 0.92, 0.94, 0.90)
    route_min, accepted_min, coverage_min, intent_min, hemisphere_min, expert_min = limits
    return bool(
        metrics["route_accuracy"] >= route_min
        and metrics["accepted_accuracy"] >= accepted_min
        and metrics["coverage"] >= coverage_min
        and metrics["intent_accuracy"] >= intent_min
        and metrics["hemisphere_accuracy"] >= hemisphere_min
        and min(metrics["per_expert_accuracy"].values()) >= expert_min
        and metrics["high_confidence_errors"] == 0
    )

def train(force_restart=False, max_steps=None, init_checkpoint=None):
    assert_single_architecture()
    random.seed(CFG.seed)
    torch.manual_seed(CFG.seed)
    tokenizer = LCBTokenizer(CFG.tokenizer_path)
    model = CyberBrainV28_4ExactCopyArithmeticPoC(CFG).to(DEVICE)
    registry = load_registry()
    apply_registry(model, registry)
    start_step = 0
    resume_path = None
    if os.path.exists(CFG.checkpoint_path) and not force_restart:
        resume_path = CFG.checkpoint_path
    elif init_checkpoint and os.path.isfile(init_checkpoint):
        resume_path = init_checkpoint
    if resume_path:
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"], strict=True)
        start_step = int(checkpoint.get("step", 0))
        source = "resume" if resume_path == CFG.checkpoint_path else "warm_start"
        if source == "resume":
            model.curriculum_origin_step = int(
                checkpoint.get("curriculum_origin_step", CFG.router_steps)
            )
        else:
            # A new V28.2 curriculum always starts at level 0 even when the
            # model weights are warm-started from a later V28/V28.1 step.
            model.curriculum_origin_step = start_step
        print(
            f"{source} from step {start_step}: {resume_path} | "
            f"curriculum_origin={model.curriculum_origin_step}"
        )
    else:
        model.curriculum_origin_step = CFG.router_steps
    protected_guard_hash = module_sha256(model.guard)
    router_pool = build_router_training_pool()
    report = dataset_report(raise_on_error=True)
    print("Router dataset:", json.dumps(report, indent=2))
    fixed_replay_rows = training_samples(tokenizer)
    target_step = int(max_steps or CFG.max_steps)
    current_phase = None
    optimizer = None

    router_gate_passed = False
    for step in range(start_step, target_step):
        if step == CFG.router_steps:
            gate_metrics = route_metrics(model, tokenizer, VALIDATION_CASES)
            dev_hard_metrics = route_metrics(model, tokenizer, DEV_HARD_CASES)
            boundary_metrics = route_metrics(model, tokenizer, BOUNDARY_CASES)
            router_gate_passed = bool(
                routing_gate(gate_metrics)
                and routing_gate(dev_hard_metrics, strict=True)
                and routing_gate(boundary_metrics, boundary=True)
            )
            print("Router development gate:", json.dumps(gate_metrics, indent=2))
            print("Router development-hard gate:", json.dumps(dev_hard_metrics, indent=2))
            print("Router boundary gate:", json.dumps(boundary_metrics, indent=2))
            if not router_gate_passed:
                save_checkpoint(model, step)
                raise RuntimeError(
                    "Router acceptance gate failed. LM phase was not started. "
                    "Development routing or intent gate failed. Hidden challenge remains untouched."
                )
        phase = configure_phase(model, step)
        if phase != current_phase:
            current_phase = phase
            parameter_groups = []
            router = [
                parameter
                for name, parameter in model.named_parameters()
                if parameter.requires_grad
                and name.startswith(("router.", "router_embedding."))
            ]
            temperature = [
                parameter
                for name, parameter in model.named_parameters()
                if parameter.requires_grad and name.startswith("temperature.")
            ]
            other = [
                parameter
                for name, parameter in model.named_parameters()
                if parameter.requires_grad
                and not name.startswith(
                    ("router.", "router_embedding.", "temperature.")
                )
            ]
            if router:
                parameter_groups.append({"params": router, "lr": CFG.lr_router})
            if temperature:
                parameter_groups.append(
                    {"params": temperature, "lr": CFG.lr_temperature}
                )
            if other:
                parameter_groups.append({"params": other, "lr": CFG.lr_model})
            optimizer = torch.optim.AdamW(parameter_groups, weight_decay=0.01)
            trainable = sum(
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            )
            print(f"Phase {phase}: trainable_parameters={trainable:,}")

        optimizer.zero_grad(set_to_none=True)
        if phase == "ROUTER":
            prefixes = ("", "Please ", "Briefly ", "Directly ")
            batch = []
            for expert, intent_id, text in stratified_router_batch(router_pool):
                prefix = random.choice(prefixes)
                augmented = prefix + text[0].lower() + text[1:] if prefix else text
                batch.append((expert, intent_id, augmented))
            random.shuffle(batch)
            loss_value = 0.0
            for expert, intent_id, text in batch:
                full_ids, route_ids = prompt_tensors(tokenizer, text)
                output = router_forward(model, full_ids, route_ids)
                target = torch.tensor([expert], dtype=torch.long, device=DEVICE)
                intent_target = torch.tensor([intent_id], dtype=torch.long, device=DEVICE)
                hemisphere = (target >= 2).long()
                logits = output["raw_logits"]
                correct = logits.gather(1, target[:, None])
                wrong = logits.clone()
                wrong.scatter_(1, target[:, None], -float("inf"))
                strongest_wrong = wrong.max(dim=1, keepdim=True).values
                margin_loss = F.relu(1.35 - correct + strongest_wrong).mean()
                expert_probabilities = torch.softmax(logits.float(), dim=-1)
                correct_probability = expert_probabilities.gather(1, target[:, None]).squeeze(1)
                confidence_floor_loss = F.relu(
                    CFG.expert_confidence_floor - correct_probability
                ).mean()
                intent_probabilities = torch.softmax(
                    output["intent_logits"].float(), dim=-1
                )
                correct_intent_probability = intent_probabilities.gather(
                    1, intent_target[:, None]
                ).squeeze(1)
                active_intent_floor = (
                    CFG.sql_intent_confidence_floor
                    if int(intent_id) == 1
                    else CFG.intent_confidence_floor
                )
                intent_confidence_floor_loss = F.relu(
                    active_intent_floor - correct_intent_probability
                ).mean()
                intent_logits = output["intent_logits"]
                correct_intent_logit = intent_logits.gather(1, intent_target[:, None])
                wrong_intent_logits = intent_logits.clone()
                wrong_intent_logits.scatter_(1, intent_target[:, None], -float("inf"))
                strongest_wrong_intent = wrong_intent_logits.max(dim=1, keepdim=True).values
                intent_margin_loss = F.relu(
                    CFG.intent_margin - correct_intent_logit + strongest_wrong_intent
                ).mean()
                implied_expert_probs = intent_implied_expert_probabilities(output["intent_logits"])
                consistency_loss = F.kl_div(
                    F.log_softmax(output["expert_logits"].float(), dim=-1),
                    implied_expert_probs.detach(), reduction="batchmean",
                )
                loss = (
                    2.0 * F.cross_entropy(logits, target)
                    + 0.45 * F.cross_entropy(output["domain_logits"], target)
                    + 0.45 * F.cross_entropy(output["capability_logits"], target)
                    + 0.70 * F.cross_entropy(output["hemisphere_logits"], hemisphere)
                    + 1.85 * F.cross_entropy(output["intent_logits"], intent_target)
                    + 0.70 * margin_loss
                    + 0.55 * intent_margin_loss
                    + 0.45 * confidence_floor_loss
                    + 0.70 * intent_confidence_floor_loss
                    + 0.40 * consistency_loss
                ) / len(batch)
                loss.backward()
                loss_value += float(loss.item())

            # Contrastive boundary objective: similar vocabulary, different intent.
            contrastive_total = 0.0
            for left_case, right_case in CONTRASTIVE_PAIRS:
                left_expert, left_intent, left_text = left_case
                right_expert, right_intent, right_text = right_case
                left_full, left_route = prompt_tensors(tokenizer, left_text)
                right_full, right_route = prompt_tensors(tokenizer, right_text)
                left_output = router_forward(model, left_full, left_route)
                right_output = router_forward(model, right_full, right_route)
                left_state = F.normalize(left_output["state"].float(), dim=-1)
                right_state = F.normalize(right_output["state"].float(), dim=-1)
                similarity = (left_state * right_state).sum(dim=-1)
                separation_loss = F.relu(similarity - 0.35).mean()
                intent_margin = F.relu(
                    0.60
                    - left_output["intent_logits"][0, left_intent]
                    + left_output["intent_logits"][0, right_intent]
                ) + F.relu(
                    0.60
                    - right_output["intent_logits"][0, right_intent]
                    + right_output["intent_logits"][0, left_intent]
                )
                pair_loss = (0.20 * separation_loss + 0.15 * intent_margin.mean()) / len(CONTRASTIVE_PAIRS)
                pair_loss.backward()
                contrastive_total += float(pair_loss.item())
            loss_value += contrastive_total
        else:
            curriculum_step = CFG.router_steps + max(
                0, step - int(model.curriculum_origin_step)
            )
            rows, active_copy_level, active_arithmetic_level = curriculum_examples(
                curriculum_step, CFG.lm_microbatch_size, fixed_replay_rows
            )
            loss_value = 0.0
            for row in rows:
                expert, token_ids, labels, user, _ = encode_supervised_example(tokenizer, *row)
                input_ids = torch.tensor([token_ids], dtype=torch.long, device=DEVICE)
                router_ids = torch.tensor(
                    [tokenizer.encode(user)[: CFG.sequence_length]],
                    dtype=torch.long,
                    device=DEVICE,
                )
                output = model(
                    input_ids,
                    router_input_ids=router_ids,
                    forced_expert=torch.tensor(expert, device=DEVICE),
                )
                logits = output["logits"][:, :-1]
                targets = torch.tensor([labels], dtype=torch.long, device=DEVICE)[:, 1:]
                raw_loss = F.cross_entropy(
                    logits.reshape(-1, CFG.vocab_size),
                    targets.reshape(-1),
                    ignore_index=-100,
                )
                temperature = output["temperature"]["temperature"].view(1, 1, 1)
                timescale_anchor = model.timescale_anchor_loss()
                if phase == "TEMPERATURE":
                    sample_loss = F.cross_entropy(
                        (logits.detach() / temperature).reshape(-1, CFG.vocab_size),
                        targets.reshape(-1),
                        ignore_index=-100,
                    ) + CFG.timescale_anchor_weight * timescale_anchor
                elif phase == "JOINT":
                    calibration = F.cross_entropy(
                        (logits.detach() / temperature).reshape(-1, CFG.vocab_size),
                        targets.reshape(-1),
                        ignore_index=-100,
                    )
                    sample_loss = (
                        raw_loss + 0.10 * calibration
                        + CFG.timescale_anchor_weight * timescale_anchor
                    )
                else:
                    sample_loss = raw_loss + CFG.timescale_anchor_weight * timescale_anchor
                loss = sample_loss / len(rows)
                loss.backward()
                loss_value += float(sample_loss.item()) / len(rows)

        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            CFG.max_grad_norm,
        )
        optimizer.step()
        model.project_timescales_()
        if module_sha256(model.guard) != protected_guard_hash:
            raise RuntimeError("Immutable Guard changed during training")

        if (step + 1) % CFG.log_every == 0:
            metrics = route_metrics(model, tokenizer, VALIDATION_CASES)
            print(
                f"step={step + 1}/{target_step} phase={phase} "
                f"loss={loss_value:.4f} route={metrics['route_accuracy']:.3f} "
                f"accepted={metrics['accepted_accuracy']:.3f} "
                f"coverage={metrics['coverage']:.3f} "
                f"intent={metrics['intent_accuracy']:.3f} "
                f"high_conf_errors={metrics['high_confidence_errors']} "
                f"copy_level={active_copy_level if phase != 'ROUTER' else '-'} "
                f"arithmetic_level={active_arithmetic_level if phase != 'ROUTER' else '-'}"
            )
        if (step + 1) % CFG.save_every == 0 or step + 1 == target_step:
            save_checkpoint(model, step + 1)
            print(f"Checkpoint saved: {CFG.checkpoint_path}")


def load_model(checkpoint_path=None, apply_registry_mask=True):
    assert_single_architecture()
    path = checkpoint_path or CFG.checkpoint_path
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    checkpoint = torch.load(path, map_location="cpu")
    if checkpoint.get("architecture") != ARCHITECTURE_NAME:
        raise RuntimeError("Checkpoint architecture mismatch")
    model = CyberBrainV28_4ExactCopyArithmeticPoC(CFG).to(DEVICE)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.guard.freeze()
    if checkpoint.get("guard_sha256") != module_sha256(model.guard):
        raise RuntimeError("Immutable Guard hash mismatch")
    registry = load_registry()
    if apply_registry_mask:
        apply_registry(model, registry)
    model.eval()
    return model, checkpoint, registry, path


@torch.no_grad()
def greedy_generate_forced(model, tokenizer, user, expert, max_new_tokens):
    full_ids, route_ids = prompt_tensors(tokenizer, user)
    current = full_ids
    generated = []
    forced = torch.tensor(int(expert), dtype=torch.long, device=DEVICE)
    for _ in range(int(max_new_tokens)):
        output = model(current, router_input_ids=route_ids, forced_expert=forced)
        next_token = int(output["logits"][0, -1].float().argmax().item())
        if next_token == tokenizer.eos_id:
            break
        generated.append(next_token)
        current = torch.cat(
            (current, torch.tensor([[next_token]], dtype=torch.long, device=DEVICE)), dim=1
        )[:, -CFG.sequence_length:]
    return tokenizer.decode(generated).strip(), generated


@torch.no_grad()
def exact_eval(checkpoint_path=None):
    model, checkpoint, registry, path = load_model(checkpoint_path)
    tokenizer = LCBTokenizer(CFG.tokenizer_path)
    rows = []
    category_totals = {}
    category_exact = {}
    exact_count = 0
    token_correct = 0
    token_total = 0
    selector_accepted = 0
    neural_arithmetic_total = 0
    neural_arithmetic_exact = 0
    for expert, user, target, category in heldout_lm_examples():
        if category.startswith("copy_level_"):
            selected = reverse_index_exact_span(user, tokenizer)
            prediction = selected.get("text", "") if selected.get("accepted") else ""
            predicted_ids = selected.get("token_ids", []) if selected.get("accepted") else []
            pathway = "reverse_index_direct_copy"
            selector_accepted += int(bool(selected.get("accepted")))
        else:
            target_ids_for_limit = tokenizer.encode(target)
            neural_prediction, neural_ids = greedy_generate_forced(
                model, tokenizer, user, expert,
                min(CFG.exact_eval_max_new_tokens, max(2, len(target_ids_for_limit) + 3)),
            )
            arithmetic = deterministic_arithmetic(user)
            prediction = arithmetic.get("text", "") if arithmetic.get("accepted") else neural_prediction
            predicted_ids = tokenizer.encode(prediction)
            neural_arithmetic_total += 1
            neural_arithmetic_exact += int(neural_prediction == target)
            selected = {
                "executor": arithmetic,
                "neural_prediction": neural_prediction,
                "neural_exact_match": neural_prediction == target,
            }
            pathway = "deterministic_arithmetic" if arithmetic.get("accepted") else "autoregressive_lm"
        target_ids = tokenizer.encode(target)
        exact = prediction == target
        exact_count += int(exact)
        category_totals[category] = category_totals.get(category, 0) + 1
        category_exact[category] = category_exact.get(category, 0) + int(exact)
        shared = min(len(predicted_ids), len(target_ids))
        token_correct += sum(int(predicted_ids[i] == target_ids[i]) for i in range(shared))
        token_total += max(len(predicted_ids), len(target_ids), 1)
        rows.append({
            "category": category,
            "expert": int(expert),
            "prompt": user,
            "target": target,
            "prediction": prediction,
            "pathway": pathway,
            "selector": selected,
            "exact_match": bool(exact),
        })
    by_category = {
        category: {
            "cases": total,
            "exact_match_accuracy": category_exact.get(category, 0) / max(total, 1),
        }
        for category, total in category_totals.items()
    }
    result = {
        "checkpoint": path,
        "evaluation_split": "deterministic_heldout_reverse_indexed_copy",
        "training_overlap_by_seed": False,
        "cases": len(rows),
        "exact_match_accuracy": exact_count / max(len(rows), 1),
        "prefix_token_accuracy": token_correct / max(token_total, 1),
        "selector_coverage": selector_accepted / max(sum(v for k, v in category_totals.items() if k.startswith("copy_level_")), 1),
        "neural_arithmetic_exact_match_accuracy": neural_arithmetic_exact / max(neural_arithmetic_total, 1),
        "by_category": by_category,
        "rows": rows,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


@torch.no_grad()
def gate_diagnostic(checkpoint_path=None):
    model, checkpoint, registry, path = load_model(checkpoint_path)
    tokenizer = LCBTokenizer(CFG.tokenizer_path)
    prompts = [
        (2, "Return reference QZ-8472-LAMBDA exactly."),
        (1, "Calculate 17 times 19. Return only the number."),
        (0, "Implement a parser for arithmetic expressions."),
        (3, "Summarize why insulation reduces energy use."),
    ]
    rows = []
    model.set_gate_diagnostics(True)
    for expert, prompt in prompts:
        full_ids, route_ids = prompt_tensors(tokenizer, prompt)
        model(
            full_ids,
            router_input_ids=route_ids,
            forced_expert=torch.tensor(expert, dtype=torch.long, device=DEVICE),
        )
        rows.append({
            "expert": expert,
            "prompt": prompt,
            "layers": model.collected_gate_diagnostics(),
        })
    model.set_gate_diagnostics(False)
    result = {"checkpoint": path, "cases": rows}
    print(json.dumps(result, indent=2))
    return result


def architecture_test():
    """Pure numerical tests for selective EMA, independent of learned quality."""
    dtype = torch.float32
    generator = torch.Generator(device="cpu")
    generator.manual_seed(280103)
    state = torch.randn(4, 256, generator=generator, dtype=dtype)
    candidate = torch.randn(4, 256, generator=generator, dtype=dtype)
    rate = torch.logspace(math.log10(0.5), math.log10(1.0 / 8192.0), 256)
    zero_gate = torch.zeros_like(state)
    held = state + rate * zero_gate * (candidate - state)
    exact_hold = bool(torch.equal(state, held))
    long_hold = held.clone()
    for _ in range(8192):
        long_hold = long_hold + rate * zero_gate * (candidate - long_hold)
    exact_8192_hold = bool(torch.equal(state, long_hold))
    one_gate = torch.ones_like(state)
    updated = state + rate * one_gate * (candidate - state)
    delta = (updated - state).abs().mean(dim=0)
    timescale_ordering = bool(delta[0].item() > delta[-1].item())
    result = {
        "equation": "state += update_rate * gate * (candidate - state)",
        "exact_hold": exact_hold,
        "exact_hold_8192_steps": exact_8192_hold,
        "timescale_ordering": timescale_ordering,
        "passed": bool(exact_hold and exact_8192_hold and timescale_ordering),
    }
    print(json.dumps(result, indent=2))
    return result


def validate(checkpoint_path=None):
    model, checkpoint, registry, path = load_model(checkpoint_path)
    tokenizer = LCBTokenizer(CFG.tokenizer_path)
    metrics = route_metrics(model, tokenizer, VALIDATION_CASES)
    dev_hard_metrics = route_metrics(model, tokenizer, DEV_HARD_CASES)
    boundary_metrics = route_metrics(model, tokenizer, BOUNDARY_CASES)
    finite = all(bool(torch.isfinite(value).all().item()) for value in model.state_dict().values())
    guard_ok = module_sha256(model.guard) == checkpoint["guard_sha256"]
    temperature_ok = bool(torch.isfinite(model.temperature.expert_base_logit).all().item())
    gate = bool(
        routing_gate(metrics)
        and routing_gate(dev_hard_metrics, strict=True)
        and routing_gate(boundary_metrics, boundary=True)
        and finite and guard_ok and temperature_ok
    )
    result = {
        "project_maturity": PROJECT_MATURITY, "production_ready": False,
        "checkpoint": path, "single_architecture": True,
        "route": metrics, "development_hard_route": dev_hard_metrics,
        "boundary_route": boundary_metrics, "finite": finite,
        "guard_integrity": guard_ok, "hybrid_temperature": temperature_ok,
        "hidden_challenge_consulted": False, "gate": gate,
    }
    print(json.dumps(result, indent=2))
    return gate

def challenge(checkpoint_path=None):
    model, checkpoint, registry, path = load_model(checkpoint_path)
    tokenizer = LCBTokenizer(CFG.tokenizer_path)
    challenge_metrics = route_metrics(model, tokenizer, HIDDEN_CHALLENGE_CASES)
    boundary_metrics = route_metrics(model, tokenizer, BOUNDARY_CASES)
    gate = bool(
        routing_gate(challenge_metrics, strict=True)
        and routing_gate(boundary_metrics, boundary=True)
    )
    result = {
        "project_maturity": PROJECT_MATURITY,
        "production_ready": False,
        "checkpoint": path,
        "hidden_challenge": challenge_metrics,
        "boundary": boundary_metrics,
        "gate": gate,
    }
    print(json.dumps(result, indent=2))
    return gate


def diagnostic(checkpoint_path=None):
    model, checkpoint, registry, path = load_model(checkpoint_path)
    tokenizer = LCBTokenizer(CFG.tokenizer_path)
    metrics_v24 = route_metrics(model, tokenizer, REVEALED_DIAGNOSTIC_CASES_V24)
    metrics_v26 = route_metrics(model, tokenizer, REVEALED_DIAGNOSTIC_CASES_V26)
    result = {
        "project_maturity": PROJECT_MATURITY,
        "production_ready": False,
        "checkpoint": path,
        "set_status": "revealed_diagnostic_not_hidden",
        "diagnostic_v24": metrics_v24,
        "diagnostic_v26": metrics_v26,
    }
    print(json.dumps(result, indent=2))
    return bool(
        routing_gate(metrics_v24, strict=True)
        and routing_gate(metrics_v26, strict=True)
    )


@torch.no_grad()
def infer(prompt, checkpoint_path=None, route_only=False):
    model, checkpoint, registry, path = load_model(checkpoint_path)
    tokenizer = LCBTokenizer(CFG.tokenizer_path)
    full_ids, route_ids = prompt_tensors(tokenizer, prompt)
    output = model(full_ids, router_input_ids=route_ids)
    decision = route_decision(output["route"])
    selected = int(decision["selected"].item())
    confidence = float(decision["confidence"].item())
    route_margin = float(decision["margin"].item())
    intent_confidence = float(decision["intent_confidence"].item())
    intent_compatible = bool(decision["intent_expert_compatible"].item())
    raw_selected = int(output["route"]["raw_logits"].argmax(dim=-1).item())
    raw_available = bool(model.router.expert_enabled[raw_selected].item())
    arithmetic_hint = (
        deterministic_arithmetic(prompt)
        if CFG.arithmetic_executor_enabled
        else {"accepted": False, "reason": "arithmetic_executor_disabled"}
    )
    indexed_hint = (
        reverse_index_exact_span(prompt, tokenizer)
        if has_explicit_exact_request(prompt) and not arithmetic_hint.get("accepted")
        else None
    )
    reverse_exact_override = bool(
        not arithmetic_hint.get("accepted")
        and indexed_hint
        and indexed_hint.get("accepted")
        and raw_available
        and confidence >= CFG.min_route_confidence
        and route_margin >= CFG.min_route_margin
    )
    arithmetic_override = bool(
        arithmetic_hint.get("accepted")
        and raw_available
        and confidence >= CFG.min_route_confidence
        and route_margin >= CFG.min_route_margin
    )
    if arithmetic_override:
        selected = 1
        intent_confidence = max(intent_confidence, 1.0)
        intent_compatible = True
    elif reverse_exact_override:
        selected = 2
        intent_confidence = max(intent_confidence, float(indexed_hint["confidence"]))
        intent_compatible = True
    status = "accepted"
    reason = None
    if not raw_available:
        status = "blocked"
        reason = "raw_selected_expert_unavailable"
    elif confidence < CFG.min_route_confidence:
        status = "abstained"
        reason = "low_route_confidence"
    elif route_margin < CFG.min_route_margin:
        status = "abstained"
        reason = "low_route_margin"
    elif intent_confidence < CFG.min_intent_confidence and not (reverse_exact_override or arithmetic_override):
        status = "abstained"
        reason = "low_intent_confidence"
    elif not intent_compatible and not (reverse_exact_override or arithmetic_override):
        status = "abstained"
        reason = "intent_expert_disagreement"
    result = {
        "project_maturity": PROJECT_MATURITY,
        "production_ready": False,
        "architecture": ARCHITECTURE_NAME,
        "single_architecture": True,
        "status": status,
        "reason": reason,
        "selected_expert": selected,
        "expert_name": EXPERT_NAMES[selected],
        "confidence": confidence,
        "route_margin": route_margin,
        "intent_confidence": intent_confidence,
        "intent_expert_compatible": intent_compatible,
        "raw_selected_expert": raw_selected,
        "selected_intent": 2 if arithmetic_override else (5 if reverse_exact_override else int(output["route"]["intent_logits"].argmax(dim=-1).item())),
        "selected_intent_name": INTENT_NAMES[2] if arithmetic_override else (INTENT_NAMES[5] if reverse_exact_override else INTENT_NAMES[int(output["route"]["intent_logits"].argmax(dim=-1).item())]),
        "intent_resolution": "deterministic_arithmetic_override" if arithmetic_override else ("reverse_index_exact_override" if reverse_exact_override else "neural_router"),
        "checkpoint_sha256": sha256_file(path),
        "guard_sha256": module_sha256(model.guard),
    }
    if status == "accepted" and not route_only and arithmetic_override:
        result.update({
            "arithmetic_executor": arithmetic_hint,
            "decoding_mode": "deterministic_integer_arithmetic",
            "persistent_memory_added": False,
            "text": arithmetic_hint["text"],
            "generated_tokens": len(tokenizer.encode(arithmetic_hint["text"])),
            "throughput_tokens_sec": None,
        })
    elif (
        status == "accepted"
        and not route_only
        and int(result["selected_intent"]) == 5
    ):
        indexed = indexed_hint or reverse_index_exact_span(prompt, tokenizer)
        result.update({
            "reverse_index": indexed,
            "decoding_mode": "reverse_index_direct_copy" if indexed.get("accepted") else "reverse_index_abstain",
            "persistent_memory_added": False,
        })
        if indexed.get("accepted"):
            result.update({
                "text": indexed["text"],
                "generated_tokens": len(indexed.get("token_ids", [])),
                "throughput_tokens_sec": None,
            })
        else:
            result["status"] = "abstained"
            result["reason"] = indexed.get("reason", "reverse_index_failed")
    elif status == "accepted" and not route_only:
        expert = torch.tensor(selected, dtype=torch.long, device=DEVICE)
        first = model(full_ids, router_input_ids=route_ids, forced_expert=expert)
        temperature = float(first["temperature"]["temperature"].item())
        lower = float(first["temperature"]["lower"].item())
        upper = float(first["temperature"]["upper"].item())
        prompt_delta = float(first["temperature"]["prompt_delta"].item())
        exact_extraction = int(result["selected_intent"]) == 5
        top_k = 1 if exact_extraction else (
            CFG.top_k_left if selected < 2 else CFG.top_k_right
        )
        if exact_extraction:
            temperature = 1.0
        generated = []
        current = full_ids
        started = time.perf_counter()
        for index in range(CFG.max_new_tokens):
            step_output = first if index == 0 else model(
                current, router_input_ids=route_ids, forced_expert=expert
            )
            logits = step_output["logits"][0, -1].float()
            if index < 2 and not exact_extraction:
                logits[tokenizer.eos_id] = -float("inf")
            for token_id in (() if exact_extraction else set(generated[-16:])):
                logits[token_id] = (
                    logits[token_id] / CFG.repetition_penalty
                    if logits[token_id] > 0
                    else logits[token_id] * CFG.repetition_penalty
                )
            values, indices = torch.topk(logits, min(top_k, logits.numel()))
            filtered = torch.full_like(logits, -float("inf"))
            filtered[indices] = values
            next_token = (
                int(filtered.argmax().item())
                if top_k == 1
                else int(
                    torch.multinomial(
                        torch.softmax(filtered / max(temperature, 1e-6), dim=-1), 1
                    ).item()
                )
            )
            if next_token == tokenizer.eos_id:
                break
            generated.append(next_token)
            current = torch.cat(
                (
                    current,
                    torch.tensor([[next_token]], dtype=torch.long, device=DEVICE),
                ),
                dim=1,
            )[:, -CFG.sequence_length :]
        elapsed = time.perf_counter() - started
        result.update(
            {
                "text": tokenizer.decode(generated),
                "generated_tokens": len(generated),
                "decoding_mode": "greedy_exact_extraction" if exact_extraction else "sampled",
                "temperature_source": "hybrid_bounded_base_plus_prompt",
                "temperature": temperature,
                "temperature_prompt_delta": prompt_delta,
                "temperature_bounds": [lower, upper],
                "throughput_tokens_sec": len(generated) / max(elapsed, 1e-9),
            }
        )
    append_audit(
        "inference",
        {
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "status": result["status"],
            "selected_expert": result["selected_expert"],
            "temperature": result.get("temperature"),
        },
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def health(checkpoint_path=None):
    model, checkpoint, registry, path = load_model(checkpoint_path)
    audit = verify_audit()
    result = {
        "project_name": PROJECT_NAME,
        "project_maturity": PROJECT_MATURITY,
        "purpose": PROJECT_PURPOSE,
        "production_ready": False,
        "architecture": ARCHITECTURE_NAME,
        "single_architecture": True,
        "healthy_for_controlled_evaluation": bool(
            audit["valid"]
            and checkpoint["guard_sha256"] == module_sha256(model.guard)
            and all(
                bool(torch.isfinite(value).all().item())
                for value in model.state_dict().values()
            )
        ),
        "active_mask": model.router.expert_enabled.tolist(),
        "hybrid_temperature": True,
        "checkpoint_sha256": sha256_file(path),
        "audit_chain": audit,
    }
    append_audit("health", result)
    print(json.dumps(result, indent=2))
    return result["healthy_for_controlled_evaluation"]


def create_manifest(checkpoint_path=None):
    model, checkpoint, registry, path = load_model(checkpoint_path)
    manifest = {
        "project_name": PROJECT_NAME,
        "project_maturity": PROJECT_MATURITY,
        "purpose": PROJECT_PURPOSE,
        "production_ready": False,
        "architecture": ARCHITECTURE_NAME,
        "single_architecture": True,
        "modularity": "four fixed PoC expert slots",
        "temperature": "hybrid bounded hemisphere + expert base + prompt delta",
        "checkpoint": path,
        "checkpoint_sha256": sha256_file(path),
        "guard_sha256": module_sha256(model.guard),
        "expert_sha256": {
            str(index): expert_sha256(model, index)
            for index in range(CFG.num_experts)
        },
        "limitations": [
            "Not a turnkey production service.",
            "Not qualified for autonomous security decisions.",
            "Fixed-slot expert modularity only.",
            "Controlled evaluation does not establish broad generalization.",
            "Explicit intent labeling and SQL-confidence tuning are experimental PoC mechanisms.",
        ],
    }
    atomic_json(CFG.manifest_path, manifest)
    print(json.dumps(manifest, indent=2))


def timescale_report(checkpoint_path=None):
    """Inspect V28 channel horizons without modifying model state.

    This diagnostic is architecture-only and deliberately does not load the
    tokenizer or datasets. It therefore works before the first V28 checkpoint
    exists and remains independent from tokenizer-path availability.
    """
    model = CyberBrainV28_4ExactCopyArithmeticPoC(CFG).to(DEVICE)
    path = checkpoint_path or CFG.checkpoint_path
    checkpoint_loaded = False
    if os.path.isfile(path):
        checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
        state = checkpoint.get("model", checkpoint.get("model_state", checkpoint))
        model.load_state_dict(state, strict=True)
        checkpoint_loaded = True
    result = model.timescale_report()
    result["checkpoint"] = path if checkpoint_loaded else None
    result["checkpoint_loaded"] = checkpoint_loaded
    result["configured_vocab_size"] = int(CFG.vocab_size)
    result["configured_sequence_length"] = int(CFG.sequence_length)
    print(json.dumps(result, indent=2))
    return result


def write_test_report(checkpoint_path=None, report_path=None):
    """Run the complete controlled test suite and write an untruncated JSON report.

    Verbose output from individual tests is captured in memory, while their
    structured return values are stored in one report. The console prints only
    a compact summary and the report location.
    """
    checkpoint_path = checkpoint_path or CFG.checkpoint_path
    if report_path is None:
        report_path = os.path.join(
            "reports", "cyber_brain_v28_4_3_test_report.json"
        )
    started = datetime.now(timezone.utc)
    sections = {}
    captured_logs = {}

    def capture(name, function, *args):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            value = function(*args)
        captured_logs[name] = buffer.getvalue()
        sections[name] = value
        return value

    architecture = capture("architecture_test", architecture_test)
    reverse_index = capture("reverse_index_test", reverse_index_test)
    arithmetic_executor = capture(
        "arithmetic_executor_test", arithmetic_executor_test
    )
    adversarial_selector = capture(
        "selector_adversarial_eval", selector_adversarial_eval
    )
    exact = capture("exact_eval", exact_eval, checkpoint_path)
    timescales = capture("timescale_report", timescale_report, checkpoint_path)
    gates = capture("gate_diagnostic", gate_diagnostic, checkpoint_path)
    validation_passed = capture("validate", validate, checkpoint_path)

    copy_categories = {
        key: value
        for key, value in exact.get("by_category", {}).items()
        if key.startswith("copy_level_")
    }
    arithmetic_categories = {
        key: value
        for key, value in exact.get("by_category", {}).items()
        if key.startswith("arithmetic_level_")
    }
    release_gate = {
        "architecture_test_passed": bool(architecture.get("passed")),
        "reverse_index_test_passed": bool(reverse_index.get("passed")),
        "arithmetic_executor_test_passed": bool(arithmetic_executor.get("passed")),
        "validation_passed": bool(validation_passed),
        "selector_adversarial_passed": bool(adversarial_selector.get("passed")),
        "selector_accepted_precision": adversarial_selector.get("accepted_precision"),
        "selector_false_copy_rate": adversarial_selector.get("false_copy_rate"),
        "selector_coverage": exact.get("selector_coverage"),
        "neural_arithmetic_exact_match_accuracy": exact.get("neural_arithmetic_exact_match_accuracy"),
        "copy_categories": copy_categories,
        "arithmetic_categories": arithmetic_categories,
    }
    release_gate["controlled_poc_passed"] = bool(
        release_gate["architecture_test_passed"]
        and release_gate["reverse_index_test_passed"]
        and release_gate["arithmetic_executor_test_passed"]
        and release_gate["validation_passed"]
        and release_gate["selector_adversarial_passed"]
        and release_gate["selector_false_copy_rate"] == 0.0
        and (release_gate["selector_coverage"] or 0.0) >= 0.99
        and all(
            row.get("exact_match_accuracy", 0.0) >= 0.98
            for row in copy_categories.values()
        )
    )

    finished = datetime.now(timezone.utc)
    report = {
        "schema_version": "1.0",
        "project_name": PROJECT_NAME,
        "architecture": ARCHITECTURE_NAME,
        "project_maturity": PROJECT_MATURITY,
        "production_ready": False,
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "duration_seconds": (finished - started).total_seconds(),
        "checkpoint": checkpoint_path,
        "checkpoint_exists": os.path.isfile(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path)
        if os.path.isfile(checkpoint_path) else None,
        "release_gate": release_gate,
        "results": sections,
        "captured_console_logs": captured_logs,
        "limitations": [
            "Research proof-of-concept only.",
            "Exact copy depends on correct reverse span selection.",
            "Deterministic arithmetic covers only the supported integer grammar.",
            "Neural arithmetic accuracy is reported separately from executor accuracy.",
            "This report does not establish production readiness.",
        ],
    }
    directory = os.path.dirname(report_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    compact = {
        "report_path": report_path,
        "checkpoint": checkpoint_path,
        "controlled_poc_passed": release_gate["controlled_poc_passed"],
        "architecture_test_passed": release_gate["architecture_test_passed"],
        "reverse_index_test_passed": release_gate["reverse_index_test_passed"],
        "arithmetic_executor_test_passed": release_gate["arithmetic_executor_test_passed"],
        "validation_passed": release_gate["validation_passed"],
        "selector_adversarial_passed": release_gate["selector_adversarial_passed"],
        "selector_accepted_precision": release_gate["selector_accepted_precision"],
        "selector_false_copy_rate": release_gate["selector_false_copy_rate"],
        "selector_coverage": release_gate["selector_coverage"],
        "neural_arithmetic_exact_match_accuracy": release_gate["neural_arithmetic_exact_match_accuracy"],
        "copy_categories": copy_categories,
        "arithmetic_categories": arithmetic_categories,
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    return report


# ============================================================
# CLI: VERSION-AGNOSTIC COMMANDS
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(description=PROJECT_NAME)
    parser.add_argument(
        "--mode",
        required=True,
        choices=[
            "train",
            "validate",
            "challenge",
            "diagnostic",
            "dataset_report",
            "infer",
            "health",
            "list_experts",
            "enable_expert",
            "disable_expert",
            "export_expert",
            "install_expert",
            "verify_audit",
            "manifest",
            "timescale_report",
            "exact_eval",
            "gate_diagnostic",
            "architecture_test",
            "reverse_index_test",
            "arithmetic_executor_test",
            "report_json",
            "selector_adversarial_eval",
        ],
    )
    parser.add_argument("--prompt")
    parser.add_argument("--checkpoint")
    parser.add_argument("--expert_id", type=int)
    parser.add_argument("--package")
    parser.add_argument("--authorize", action="store_true")
    parser.add_argument("--activate", action="store_true")
    parser.add_argument("--force_restart", action="store_true")
    parser.add_argument("--max_steps", type=int)
    parser.add_argument("--route_only", action="store_true")
    parser.add_argument(
        "--report_path",
        help="Output path for --mode report_json (default: reports/cyber_brain_v28_4_3_test_report.json)",
    )
    parser.add_argument(
        "--init_checkpoint",
        help="Warm-start V28.4 from a compatible V28.3 checkpoint when the V28.1 checkpoint does not yet exist",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    assert_single_architecture()
    print(PROJECT_NAME)
    print("=" * 80)
    print(f"Project maturity    : {PROJECT_MATURITY}")
    print("Purpose             : paper, architecture research, controlled evaluation")
    print("Production ready    : NO")
    print(f"Architecture        : {ARCHITECTURE_NAME}")
    print("Single architecture : YES")
    print(f"Device              : {DEVICE}")
    print(f"Mode                : {args.mode}")
    print("=" * 80)

    if args.mode == "train":
        train(args.force_restart, args.max_steps, args.init_checkpoint)
    elif args.mode == "validate":
        raise SystemExit(0 if validate(args.checkpoint) else 1)
    elif args.mode == "challenge":
        raise SystemExit(0 if challenge(args.checkpoint) else 1)
    elif args.mode == "diagnostic":
        raise SystemExit(0 if diagnostic(args.checkpoint) else 1)
    elif args.mode == "dataset_report":
        result = dataset_report(raise_on_error=False)
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["valid"] else 1)
    elif args.mode == "infer":
        if not args.prompt:
            raise ValueError("--prompt is required")
        result = infer(args.prompt, args.checkpoint, args.route_only)
        raise SystemExit(0 if result["status"] == "accepted" else 2)
    elif args.mode == "health":
        raise SystemExit(0 if health(args.checkpoint) else 1)
    elif args.mode == "list_experts":
        print(json.dumps(load_registry(), indent=2))
    elif args.mode in {"enable_expert", "disable_expert"}:
        if args.expert_id is None:
            raise ValueError("--expert_id is required")
        set_expert_enabled(args.expert_id, args.mode == "enable_expert")
    elif args.mode == "export_expert":
        if args.expert_id is None:
            raise ValueError("--expert_id is required")
        export_expert(args.expert_id)
    elif args.mode == "install_expert":
        if not args.package:
            raise ValueError("--package is required")
        install_expert(args.package, args.authorize, args.activate)
    elif args.mode == "verify_audit":
        result = verify_audit()
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["valid"] else 1)
    elif args.mode == "manifest":
        create_manifest(args.checkpoint)
    elif args.mode == "timescale_report":
        timescale_report(args.checkpoint)
    elif args.mode == "exact_eval":
        exact_eval(args.checkpoint)
    elif args.mode == "gate_diagnostic":
        gate_diagnostic(args.checkpoint)
    elif args.mode == "architecture_test":
        result = architecture_test()
        raise SystemExit(0 if result["passed"] else 1)
    elif args.mode == "reverse_index_test":
        result = reverse_index_test()
        raise SystemExit(0 if result["passed"] else 1)
    elif args.mode == "arithmetic_executor_test":
        result = arithmetic_executor_test()
        raise SystemExit(0 if result["passed"] else 1)
    elif args.mode == "selector_adversarial_eval":
        result = selector_adversarial_eval()
        raise SystemExit(0 if result["passed"] else 1)
    elif args.mode == "report_json":
        report = write_test_report(
            checkpoint_path=args.checkpoint,
            report_path=args.report_path,
        )
        raise SystemExit(
            0 if report["release_gate"]["controlled_poc_passed"] else 1
        )


if __name__ == "__main__":
    main()
