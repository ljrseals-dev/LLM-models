# Tundra Backend Integration

**Status:** upstream evaluated; integration contract proposed; runtime adapter not implemented or validated.

## Upstream

- Project: [alesha-pro/Tundra](https://github.com/alesha-pro/Tundra)
- Purpose: Ampere-first local LLM inference engine.
- Upstream release reviewed: [v0.1.0](https://github.com/alesha-pro/Tundra/releases/tag/v0.1.0)
- Upstream default-branch commit observed on 2026-12-28: [b93c07edcc91b69ce8d4b66e5c6493f076dea89c](https://github.com/alesha-pro/Tundra/commit/b93c07edcc91b69ce8d4b66e5c6493f076dea89c)
- Upstream license: MIT; retain the upstream LICENSE, NOTICE, and THIRD_PARTY_LICENSES notices when redistributing any Tundra material.
- This repository records Tundra as an external backend. It does not vendor, fork, patch, or redistribute Tundra source, binaries, model weights, or dependencies.

The commit above is an observation for reproducibility, not a claim that the mutable upstream `main` branch is a stable release. Runtime deployments must pin a reviewed release or immutable commit and verify the actual downloaded artifact independently.

## Why this backend

Tundra is a candidate backend for NVIDIA Ampere systems. Its documented targets include:

- GeForce RTX 30-series GPUs using NVIDIA `sm_86`.
- NVIDIA A100 using `sm_80`.
- Linux x86_64 and Windows x86_64 release packages.
- CUDA 12.8 runtime requirements for the documented prebuilt packages.
- GGUF model workflows, RAM/NVMe offload, and multi-GPU tensor-parallel options.
- An OpenAI-compatible local API at `/v1`; the upstream README also documents an Anthropic-compatible API.

Upstream performance figures are publisher-reported measurements and must not be treated as LLM-models benchmark results. LLM-models will only publish locally reproduced results with host inventory, pinned software, exact model/artifact hashes, workload, configuration, raw measurements, and run provenance.

## Compatibility boundary

Tundra is **not** a universal inference backend.

| Dimension | Integration policy |
|---|---|
| NVIDIA Ampere `sm_86` | Candidate supported target; verify exact GPU, driver, and build |
| NVIDIA A100 `sm_80` | Candidate build target; verify exact build and runtime |
| Linux x86_64 | Upstream prebuilt package documented |
| Windows x86_64 | Upstream prebuilt package documented |
| macOS / Apple Silicon | Not supported by this Tundra integration |
| AMD / Intel GPUs | Not established by reviewed upstream documentation |
| Other NVIDIA architectures | Do not infer compatibility from Ampere support |
| GGUF | Upstream model workflow documented; validate each model architecture and quant |
| Model-specific extensions | Require explicit capability declarations and tests |

The registry must not mark a model/backend pair compatible based only on a model name, file extension, or upstream marketing statement.

## Adapter contract

The future adapter should implement the common LLM-models runtime interface without taking ownership of model identity or artifact trust:

1. **Discover:** report the installed Tundra executable, version, pinned release/commit, build target, CUDA runtime, and detected GPU capability.
2. **Plan:** resolve a manifest artifact to a Tundra-compatible format, architecture, quantization, and model profile. Return a structured incompatibility reason instead of guessing.
3. **Validate:** require the model artifact to be independently verified by LLM-models before launch. Validate configuration paths and reject path traversal or untrusted command fragments.
4. **Launch:** invoke only an explicitly configured executable with argument arrays (never shell-concatenated commands). Bind the service to loopback by default.
5. **Probe:** use a bounded local health request and record backend version, endpoint, model/artifact digest, and observed capabilities.
6. **Stop / rollback:** terminate only the process owned by this adapter and restore the last known healthy deployment only after explicit operator policy permits it.

Tundra's API compatibility is a transport contract, not proof of feature parity. Tool calling, vision, reasoning controls, prompt caching, context length, and model-specific features must be advertised only when tested for the selected Tundra build and model profile.

## Security and supply-chain requirements

- Treat Tundra source, release archives, model files, profiles, and dependencies as untrusted inputs until independently reviewed.
- Pin a release tag and immutable commit; do not deploy from a moving branch.
- Require a trusted SHA-256 digest for every downloaded release archive and executable. If no independently trustworthy digest is available, keep the package in an unverified state and block managed deployment.
- Preserve upstream MIT, NOTICE, and third-party license obligations. Tundra's MIT license does not relicense its bundled third-party components or any model weights.
- Do not automatically run upstream setup scripts, profile generators, or model download commands during registry installation.
- Do not import or execute Python/CUDA extensions, native modules, or model-provided code without a separate review and explicit operator approval.
- Keep inference bound to loopback unless a separate network-exposure policy explicitly authorizes otherwise.
- Do not transmit model prompts, user data, or telemetry to external services as part of backend discovery or health checks.
- Do not claim security certification, model safety, license suitability, or production readiness from a successful process launch.

## Model and artifact ownership

LLM-models remains authoritative for:

- Model IDs, immutable versions, publishers, source revisions, and license metadata.
- Artifact hashes, signatures, provenance, quarantine, and validation evidence.
- Hardware feasibility estimates and locally measured compatibility results.
- Derived-artifact lineage and benchmark records.

Tundra remains an external runtime dependency. Model weights remain separately licensed artifacts and must be registered and verified individually. Tundra's own example profiles are references, not automatic authorization to download or redistribute the referenced weights.

## Implementation sequence

1. Add a Tundra backend descriptor to the runtime capability registry.
2. Define a versioned adapter interface shared with other backends.
3. Implement read-only discovery and compatibility planning.
4. Add offline fixture tests for capability parsing, path validation, and incompatibility handling.
5. Add a launch adapter behind an explicit opt-in feature flag; enforce verified artifacts and loopback binding.
6. Add lifecycle, health, stop, and rollback tests using a controlled test runtime.
7. Reproduce performance measurements on declared hardware before publishing benchmark records.

Until those steps pass, Tundra is a documented integration candidate only. The existing `deploy` scaffold must not report it as installed, available, verified, or deployable.
