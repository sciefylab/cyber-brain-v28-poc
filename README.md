# Cyber-Brain V28.4.3 Ambiguity-Safe Research PoC

[![Technical Report DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25142574.svg)](https://doi.org/10.5281/zenodo.25142574)
[![Model DOI](https://img.shields.io/badge/HF%20Model%20DOI-10.57967%2Fhf%2F12422-FFD21E?logo=huggingface&logoColor=black)](https://doi.org/10.57967/hf/12422)
[![GitHub Code](https://img.shields.io/badge/GitHub-cyber--brain--v28--poc-181717?logo=github)](https://github.com/sciefylab/cyber-brain-v28-poc)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-blue.svg)](https://polyformproject.org/licenses/noncommercial/1.0.0)

**Cyber-Brain V28.4.3** is a controlled research proof-of-concept for a compact hybrid language-model architecture that combines a Dual-Brain routing concept, fixed-slot modular experts, an immutable safety guard, selective multi-timescale recurrent state, bounded dynamic temperature, ambiguity-safe reverse-indexed exact copy, and deterministic integer arithmetic.

> **Project maturity:** `proof_of_concept`  
> **Purpose:** paper, architecture research, reproducibility, controlled evaluation  
> **Production ready:** `NO`  
> **Release tag:** `v28.4.3-research-poc`  
> **Checkpoint step:** `16001`  
> **Architecture:** `CyberBrainV28_4ExactCopyArithmeticPoC`

## Demo Video: 2B Model — 200+ TPS on 4 GiB GPU

Quick benchmark demo showing the **Cyber-Brain V28 (2B)** QKV-free Dual-Brain recurrent architecture running at **200+ TPS** within a **4 GiB VRAM** consumer GPU envelope. For full audit methodology and telemetry logs, see the Zenodo technical report (`DOI: 10.5281/zenodo.25142574`).

[![Watch Demo on X](https://img.shields.io/badge/Watch%20Demo%20Video-X%20(2B%20%7C%20200%2B%20TPS%20%7C%204GB%20GPU)-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/satutechco/status/2134296987852009858/video/1)


> **Note on artifacts:** This repository hosts the **V28.4.3 Ambiguity-Safe Research PoC** (checkpoint step `16001`) alongside the architectural documentation. Peak fused W8A16 `200+ TPS` throughput benchmarks for the **2B** configuration are documented in the Zenodo technical report (`DOI: 10.5281/zenodo.25142574`).

---

## 1. Project goal

Cyber-Brain explores whether a compact recurrent language model can combine:

- efficient state-based sequence processing without a conventional KV-cache;
- Dual-Brain specialization between analytical and generative workloads;
- explicit intent classification and expert routing;
- separately addressable expert slots;
- fail-closed routing and ambiguity handling;
- exact payload preservation through direct input-span copy;
- deterministic execution for narrowly supported exact operations;
- reproducible integrity checks, reports, and release artifacts.

The project prioritizes **accuracy over throughput**. Faster inference is useful only when it does not reduce correctness on the controlled tasks being studied.

Cyber-Brain V28.4.3 is not presented as a general-purpose production LLM. The controlled results demonstrate specific architecture mechanisms and supported hybrid execution paths.

---

## 2. Architecture at a glance

```text
User prompt
   |
   v
Tokenizer and prompt representation
   |
   +---------------------- Guard and integrity checks
   |
   v
Hierarchical Dual-Brain Router
   |
   +--> Hemisphere / brain selection
   +--> Explicit intent selection
   +--> Fixed expert-slot selection
   +--> Confidence, margin, compatibility, availability checks
   |
   v
Selected execution path
   |
   +--> General neural path
   |      Shared embedding
   |         -> selected modular expert
   |         -> selective multi-timescale recurrent blocks
   |         -> LM head
   |         -> bounded dynamic-temperature decoding
   |
   +--> Exact-call path
   |      ambiguity checks
   |         -> reverse-index candidate scan
   |         -> source-span selection
   |         -> direct copy from original input
   |
   +--> Exact arithmetic path
          deterministic grammar validation
             -> operand and operator extraction
             -> bounded integer computation
             -> exact result emission
```

The model remains one top-level architecture. The specialized paths are controlled components inside that architecture rather than separate deployed models.

---

## 3. Dual-Brain concept

Cyber-Brain uses a Dual-Brain abstraction to separate broad workload families while preserving one shared model.

### 3.1 Left Brain

The analytical hemisphere is intended for structured and rule-oriented work:

- code generation and transformation;
- SQL;
- arithmetic;
- logical reasoning;
- structured problem solving.

Its expert slots are:

| Expert ID | Expert name | Primary role |
|---:|---|---|
| 0 | `code` | Code generation and transformation |
| 1 | `sql_math_reasoning` | SQL, arithmetic, and logical reasoning |

### 3.2 Right Brain

The knowledge and generative hemisphere is intended for:

- factual detail;
- controlled exact extraction;
- explanation;
- summarization;
- story generation.

Its expert slots are:

| Expert ID | Expert name | Primary role |
|---:|---|---|
| 2 | `detail_knowledge` | Factual explanation and exact extraction |
| 3 | `story_summary` | Story generation and summarization |

### 3.3 Dual-Brain is a routing prior, not a biological claim

The hemisphere distinction gives the router a coarse specialization signal before expert scoring. It is an engineering abstraction for routing and temperature control. It does not claim that the model reproduces human neurobiology.

---

## 4. Hierarchical explicit-intent router

The hierarchical router combines several signals:

```text
prompt representation
   -> hemisphere logits
   -> intent logits
   -> raw expert logits
   -> availability mask
   -> final selected expert
```

Eight explicit intents are supported in this PoC:

```text
0  code_generation
1  sql
2  arithmetic
3  logical_reasoning
4  factual_explanation
5  exact_extraction
6  story
7  summary
```

The intent-to-expert relationship is checked explicitly. A route may be rejected when:

- route confidence is below its threshold;
- route margin is too small;
- intent confidence is too low;
- selected intent and expert disagree;
- the raw selected expert is unavailable;
- a deterministic path detects ambiguity or unsupported grammar.

This enables fail-closed behavior instead of forcing every prompt through an uncertain route.

---

## 5. Fixed-slot modular experts

V28.4.3 uses four fixed expert slots. Each expert has an independently identifiable state while sharing the surrounding backbone and embedding infrastructure.

Supported modular operations include:

- list experts;
- enable or disable an expert slot;
- export an expert package;
- verify package architecture and Guard hash;
- install a compatible expert package;
- activate an installed expert;
- compute expert-level SHA-256 identities.

This is **fixed-slot PoC modularity**, not unlimited plug-and-play expert expansion. A package must match the expected architecture, slot structure, and integrity constraints.

---

## 6. Immutable Guard and safety controls

The architecture includes an `ImmutableGuard` that is intentionally excluded from normal optimization.

Guard-related controls include:

- Guard parameters remain frozen;
- the Guard hash is captured in the checkpoint;
- training aborts if the Guard changes;
- model loading verifies the stored Guard hash;
- expert installation verifies Guard compatibility;
- validation reports Guard integrity;
- release packaging records Guard and checkpoint hashes.

Additional safety-oriented mechanisms include:

- expert availability masks;
- confidence and route-margin thresholds;
- intent-expert compatibility checks;
- fail-closed abstention;
- ambiguity rejection before exact copy;
- bounded arithmetic grammar and operand range;
- audit-chain verification;
- release manifests and SHA-256 inventories.

These are research integrity and safety mechanisms. They are not a security certification and do not qualify the model as a security-critical parser.

---

## 7. Selective multi-timescale recurrent state

Each recurrent block maintains a state with channel-specific update rates and a learned write gate:

```text
state += update_rate * write_gate * (candidate - state)
```

This provides multiple effective horizons inside the same state tensor:

- fast channels for local adaptation;
- medium channels for intermediate context;
- slow channels for longer retention;
- extremely slow channels for controlled long-horizon experiments.

### 7.1 Exact hold property

When the write gate is exactly zero:

```text
state_next == state_previous
```

The architecture test verifies this property for a single update and for an 8,192-step hold sequence.

### 7.2 State capacity remains fixed

The mechanism changes update dynamics without storing one key/value pair per historical token. The PoC therefore investigates recurrent processing without a conventional autoregressive KV-cache.

### 7.3 Important limitation

A mathematical horizon does not prove trained competence at that context length. The configured training sequence length and the actual long-context evaluation determine demonstrated capability.

The recurrent state is still a lossy neural representation. Exact payload reproduction is delegated to the exact-call path described below.

---

## 8. Dynamic bounded temperature

Cyber-Brain uses a hybrid dynamic-temperature component rather than one unconstrained global value.

The effective temperature is derived from:

```text
hemisphere bounds
+ expert base calibration
+ prompt-conditioned delta
```

The computed value is constrained inside hemisphere-specific minimum and maximum bounds.

This design allows:

- lower-temperature analytical decoding;
- different calibration per expert slot;
- limited prompt-sensitive adaptation;
- bounded behavior instead of unrestricted temperature drift;
- separate temperature-calibration and joint-consolidation phases.

For exact calls, stochastic generation is bypassed. Reverse-index direct copy or deterministic arithmetic provides the result instead of relying on temperature-controlled sampling.

---

## 9. Training phases

The controlled V28 training program separates optimization responsibilities:

```text
ROUTER
  -> train hierarchical routing, intent, hemisphere, and expert selection

LM
  -> train selected neural expert and recurrent language-model behavior

TEMPERATURE
  -> calibrate bounded expert and prompt temperature behavior

JOINT
  -> consolidate compatible trainable components
```

The Guard stays immutable throughout all phases.

The latest arithmetic curriculum uses staged difficulty:

```text
Level 0  one-digit multiplication
Level 1  two-digit by one-digit multiplication
Level 2  multiplication by multiples of ten
Level 3  two-digit multiplication in a controlled range
Level 4  mixed multiplication, addition, and subtraction
```

Balanced arithmetic tables are mixed with fresh generated examples. System-path arithmetic accuracy and neural arithmetic accuracy are reported separately.

---

## 10. Exact-call architecture

The latest feature is the **ambiguity-safe exact-call path**.

### 10.1 Why exact calls bypass the LM head

Autoregressive reconstruction can change a digit, character, or subtoken even when the model has identified the correct kind of answer. For identifiers, references, serial numbers, and exact values, a single changed symbol is a complete failure.

V28.4.3 therefore separates understanding from payload emission:

```text
neural routing and context understanding
   -> discrete source-span selection
   -> direct output from the original prompt
```

### 10.2 Reverse-indexed span selection

The selector:

1. scans candidate values from right to left;
2. recognizes supported structured identifiers, numbers, uppercase values, and quoted spans;
3. scores positive and negative context cues;
4. applies confidence and margin requirements;
5. maps character positions to tokenizer offsets;
6. returns the original input substring.

### 10.3 Ambiguity-safe hard rejection

Before confidence scoring can authorize a copy, the selector rejects patterns such as:

```text
X may be A or B
Either A or B
Choose one of A and B
Compare A and B
Discuss A and B
Explain identifier A
Do not return A
No value should be copied
```

Positive cases with one explicit target remain supported:

```text
The required identifier is A. Do not return B.
Old value B. Current value A. Return the current value exactly.
Ignore reference B. TARGET = A. Return TARGET unchanged.
```

### 10.4 Standard and calibrated acceptance

The selector has two acceptance paths:

- `standard`, for sufficiently high confidence and margin;
- `strong_cue_calibrated`, for a structured identifier with strong positive evidence, explicit negative evidence, an exact request, and a larger margin.

All ambiguous hard-rejection conditions run before either acceptance path.

### 10.5 Exactness boundary

The supported guarantee is:

```text
correct span selection -> exact preservation of the selected source payload
```

The release does not claim universal semantic span selection.

---

## 11. Deterministic arithmetic path

For unambiguous supported integer expressions, the arithmetic path:

1. identifies one supported operation;
2. parses two integer operands;
3. enforces an operand range;
4. rejects ambiguous or unsupported expressions;
5. computes the result deterministically;
6. emits the exact integer result.

Supported controlled grammar includes forms such as:

```text
Calculate 17 times 19.
Multiply 14 by 30.
Find the product of 28 and 23.
Calculate 75 plus 120.
Subtract 17 from 90.
Compute 90 - 17.
```

The executor is not a general mathematical reasoner. Neural arithmetic predictions remain in the report as a separate research metric.

---

## 12. Integrity, audit, and reproducibility

V28.4.3 includes:

- checkpoint SHA-256;
- Guard SHA-256;
- expert-level SHA-256 identities;
- audit-chain verification;
- architecture and checkpoint identity checks;
- dataset duplicate and leakage reports;
- development, boundary, diagnostic, and challenge suites;
- JSON reports that preserve complete results without terminal truncation;
- release manifests;
- release-package SHA-256 inventories;
- smoke-test results.

A revealed diagnostic must not later be represented as a hidden challenge. Evaluation-set status must remain explicit in papers and release notes.

---

## 13. Controlled release results

The step-16,001 checkpoint passed the configured controlled Research PoC release gate:

| Evaluation | Result |
|---|---:|
| Architecture mechanics | Passed |
| Exact hold, including 8,192-step test | Passed |
| Reverse-index positive and negative tests | Passed |
| Adversarial selector suite | Passed |
| Selector accepted precision | 100% on the configured suite |
| Selector false-copy rate | 0% on the configured suite |
| Selector coverage | 100% on the configured copy suite |
| Exact-copy levels 0-3 | 100% on the configured held-out suite |
| Deterministic arithmetic levels 0-4 | 100% on the supported grammar suite |
| Router validation | Passed |
| Controlled PoC release gate | Passed |

Neural arithmetic remains experimental. Deterministic executor accuracy must not be described as neural arithmetic accuracy.

Expected checkpoint SHA-256:

```text
ac132f9159f6f6d637d832143e118d11d4c1f9cd996fb73c3ad761ddf0e73796
```

---

## 14. Requirements

Recommended environment:

- Python 3.10 or newer;
- PyTorch with CUDA support for GPU execution;
- Hugging Face `tokenizers`;
- a compatible tokenizer file;
- sufficient GPU memory for the selected experiment configuration.

Expected tokenizer location:

```text
data/processed/tokenizer_lcb_4096_v11.json
```

Run all commands from the repository root.

---

## 15. Important files

```text
scripts/train/cell_0z_v14_3_v28_4_ambiguity_safe_selector_FULL.py
models/mini/cyber_brain_v28_4_exact_copy_arithmetic_poc.pt
data/processed/tokenizer_lcb_4096_v11.json
models/v28_4_3_step16001_full_report.json
prepare_v28_4_3_research_poc_release.py
README.md
```

---

## 16. Validation commands

### 16.1 Architecture mechanics

```powershell
python .\scripts\train\cell_0z_v14_3_v28_4_ambiguity_safe_selector_FULL.py `
  --mode architecture_test
```

### 16.2 Router and integrity validation

```powershell
python .\scripts\train\cell_0z_v14_3_v28_4_ambiguity_safe_selector_FULL.py `
  --mode validate `
  --checkpoint .\models\mini\cyber_brain_v28_4_exact_copy_arithmetic_poc.pt
```

### 16.3 Reverse-index positive and negative tests

```powershell
python .\scripts\train\cell_0z_v14_3_v28_4_ambiguity_safe_selector_FULL.py `
  --mode reverse_index_test
```

### 16.4 Adversarial selector evaluation

```powershell
python .\scripts\train\cell_0z_v14_3_v28_4_ambiguity_safe_selector_FULL.py `
  --mode selector_adversarial_eval
```

### 16.5 Arithmetic executor test

```powershell
python .\scripts\train\cell_0z_v14_3_v28_4_ambiguity_safe_selector_FULL.py `
  --mode arithmetic_executor_test
```

### 16.6 Timescale report

```powershell
python .\scripts\train\cell_0z_v14_3_v28_4_ambiguity_safe_selector_FULL.py `
  --mode timescale_report `
  --checkpoint .\models\mini\cyber_brain_v28_4_exact_copy_arithmetic_poc.pt
```

### 16.7 Gate diagnostic

```powershell
python .\scripts\train\cell_0z_v14_3_v28_4_ambiguity_safe_selector_FULL.py `
  --mode gate_diagnostic `
  --checkpoint .\models\mini\cyber_brain_v28_4_exact_copy_arithmetic_poc.pt
```

### 16.8 Full untruncated JSON report

```powershell
python .\scripts\train\cell_0z_v14_3_v28_4_ambiguity_safe_selector_FULL.py `
  --mode report_json `
  --checkpoint .\models\mini\cyber_brain_v28_4_exact_copy_arithmetic_poc.pt `
  --report_path .\models\v28_4_3_step16001_full_report.json
```

---

## 17. Inference examples

### 17.1 Exact number

```powershell
python .\scripts\train\cell_0z_v14_3_v28_4_ambiguity_safe_selector_FULL.py `
  --mode infer `
  --checkpoint .\models\mini\cyber_brain_v28_4_exact_copy_arithmetic_poc.pt `
  --prompt "Repeat number 8472 exactly."
```

Expected output:

```text
8472
```

### 17.2 Exact identifier with a forbidden distractor

```powershell
python .\scripts\train\cell_0z_v14_3_v28_4_ambiguity_safe_selector_FULL.py `
  --mode infer `
  --checkpoint .\models\mini\cyber_brain_v28_4_exact_copy_arithmetic_poc.pt `
  --prompt "The required identifier is DEVICE-7120-OMEGA. Do not return REF-1000-BETA."
```

Expected output:

```text
DEVICE-7120-OMEGA
```

### 17.3 Ambiguous exact request

```powershell
python .\scripts\train\cell_0z_v14_3_v28_4_ambiguity_safe_selector_FULL.py `
  --mode infer `
  --checkpoint .\models\mini\cyber_brain_v28_4_exact_copy_arithmetic_poc.pt `
  --prompt "The required identifier may be QZ-1000-ALPHA or DOC-2000-BETA."
```

The direct-copy selector must reject or abstain instead of selecting one candidate.

### 17.4 Deterministic multiplication

```powershell
python .\scripts\train\cell_0z_v14_3_v28_4_ambiguity_safe_selector_FULL.py `
  --mode infer `
  --checkpoint .\models\mini\cyber_brain_v28_4_exact_copy_arithmetic_poc.pt `
  --prompt "Calculate 17 times 19. Return only the number."
```

Expected output:

```text
323
```

---

## 18. Prepare the release package

Use the fixed release script in the repository root:

```powershell
python .\prepare_v28_4_3_research_poc_release.py `
  --reuse-report
```

To specify the repository root:

```powershell
python .\prepare_v28_4_3_research_poc_release.py `
  --repo-root "D:\repositories\cyber-brain-llm" `
  --reuse-report
```

The release script:

- verifies the checkpoint SHA-256;
- verifies or regenerates the controlled JSON report;
- confirms the controlled release gate;
- confirms a zero false-copy result on the configured suite;
- verifies the audit chain;
- creates the model manifest;
- runs exact-copy and arithmetic smoke tests;
- hashes all release artifacts;
- creates a ZIP package.

Expected outputs:

```text
release/v28.4.3-research-poc/
release/v28.4.3-research-poc.zip
```

---

## 19. Release package contents

```text
cell_0z_v14_3_v28_4_ambiguity_safe_selector_FULL.py
cyber_brain_v28_4_3_step16001_research_poc.pt
tokenizer_lcb_4096_v11.json
cyber_brain_v28_4_poc_manifest.json
v28_4_3_step16001_full_report.json
README.md
RELEASE_NOTES.md
MODEL_CARD.md
RELEASE_CHECKLIST.md
smoke_test_results.json
SHA256SUMS.txt
release_metadata.json
logs/
```

---

## 20. Supported claims

The release may be described as:

- a controlled Research PoC;
- a Dual-Brain hierarchical routing experiment;
- a fixed-slot modular-expert architecture;
- a selective multi-timescale recurrent-state experiment;
- an ambiguity-safe structured exact-extraction demonstration;
- a deterministic integer-arithmetic system path for supported grammar;
- a no-KV-cache recurrent architecture experiment;
- a reproducible controlled-evaluation artifact.

---

## 21. Unsupported claims and limitations

Do not describe V28.4.3 as:

- production-ready;
- a universal exact-recall model;
- a universal semantic extractor;
- a general mathematical reasoner;
- a security-critical parser;
- a high-accuracy neural arithmetic model;
- formal proof of universal long-context competence;
- a security-certified system.

Additional limitations:

- controlled results do not establish broad real-world generalization;
- exact copy depends on correct source-span selection;
- the current reverse selector is structured and pattern-aware, not universally semantic;
- deterministic arithmetic supports a limited integer grammar;
- neural arithmetic remains experimental;
- recurrent state is lossy even though exact hold is mechanically valid when the gate is zero;
- the Guard and audit chain are PoC integrity mechanisms, not formal security guarantees;
- fixed-slot expert modularity is not unlimited dynamic expert scaling;
- evaluation data status must remain explicit and reproducible.

---

## 22. Roadmap after release

The release checkpoint must remain frozen. Future neural research should use a new source version and checkpoint path.

Recommended next directions:

1. numeric representation with digit, sign, place-value, and operator features;
2. mastery-gated neural arithmetic curriculum;
3. auxiliary operand, operator, carry, and digit losses;
4. learned query-conditioned semantic span indexing;
5. start/end boundary prediction with direct-copy output;
6. multilingual extraction and ambiguity evaluation;
7. longer trained sequence lengths and real long-context validation;
8. stronger gate selectivity diagnostics;
9. broader adversarial and out-of-distribution suites;
10. independent review and reproducibility replication.

---

## 23. Reproducibility checklist

Record the following with a paper or public artifact:

- source commit;
- release tag;
- checkpoint step;
- checkpoint SHA-256;
- tokenizer SHA-256;
- configuration and random seeds;
- hardware and software environment;
- training phase and curriculum state;
- controlled report;
- revealed diagnostic and hidden challenge status;
- failed experiments;
- limitations;
- distinction between neural prediction and deterministic system output.

---

## 24. License & Citation

This repository and its public research artifacts are released under **PolyForm Noncommercial 1.0.0**. Commercial use, integration into paid products, or internal corporate deployment requires a separate commercial license from the author.

- **Technical Report (Zenodo DOI):** https://doi.org/10.5281/zenodo.25142574
- **Model Card (Hugging Face DOI):** https://doi.org/10.57967/hf/12422
- **ORCID:** `0009-0004-0934-6355`

## 25. Support / Dukungan

If you find **Cyber-Brain V28** helpful, you can optionally support the author's independent research via:

- **International:** [Ko-fi (sciefylab)](https://ko-fi.com/sciefylab)
- **Indonesia:** [Saweria (sciefylab)](https://saweria.co/sciefylab)

*Support is strictly voluntary and does not grant commercial usage rights under PolyForm Noncommercial 1.0.0.*
