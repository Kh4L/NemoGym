# APEX-Agents Pro

[Mercor's public split](https://huggingface.co/datasets/mercor/apex-agents-pro/tree/bf0de4575ba21dd0e51eeac45e23d194b9fc9012)
has 100 Harbor tasks in 10 domains, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Gym runs the original instructions, MCP apps, artifact collection and RewardKit 0.2.3 grader.
The presets use **OpenCode 1.19.6** through Gym's Harbor environment server. Mercor used
Archipelago ReAct Toolbelt with dynamic tool selection, a different prompt and `final_answer`.
These runs do not reproduce its leaderboard harness. The release contains no oracle solutions.

## Setup

Run from the repository root with uv 0.13.4+, Git LFS, Docker Compose v2 and BuildKit. Use an isolated builder
with PID namespaces. The apps seed script stops processes during the image build. Never run it on the host.
Allow access to GitHub and npm for OpenCode setup on the driver and in the task sandbox.

```bash
uv sync --frozen --extra dev --extra sandbox
export APEX_JUDGE_API_KEY="${OPENROUTER_API_KEY:?set the judge key}"
: "${POLICY_URL:?set the Super 4 vLLM URL including /v1}"
```

Serve Super 4 with `--max-model-len 262144`, tool calling and reasoning parsing enabled.
The presets include Gym's vLLM model server. Set `POLICY_API_KEY` if required and use
`--model <served-name>` if the endpoint uses a name other than `super-4`. The model server pins
temperature 1.0 and top-p 0.95. OpenCode gets 131,072 output tokens per call, 1,000 steps and
21,600 seconds per task (Mercor's 2× agent timeout). Task-specific verifier limits are unchanged.
For a vision-enabled policy, append `++policy_image_input=true` so OpenCode forwards tool images
such as PDF pages. The default assumes a text-only policy.

Preparation fetches revision `bf0de4575ba21dd0e51eeac45e23d194b9fc9012` once, checks the pinned
SHA-256 of `dataset.toml` and each published task digest, then writes `apex_agents_pro.jsonl`,
`source.json` and `apex_agents_pro/` under `benchmarks/apex_agents_pro/data/<backend>/`.
Pass `--source /path/to/hydrated/checkout` for offline preparation. Gym builds the images and
rematerializes the rows with the dataset digest on launch.

## Local Docker smoke

Gym's Docker provider runs one container per sandbox. This preset combines the agent workspace
and apps in one image and redirects app captures to that container. The agent can access app
state, so use it for smoke tests only. The verifier still runs separately.

```bash
unset NEMO_GYM_BUILD_REPOSITORY
uv run --no-sync python benchmarks/apex_agents_pro/prepare.py --backend docker
uv run --no-sync gym eval run --benchmark apex_agents_pro/harbor_docker --sandbox docker \
  --model-url "$POLICY_URL" --only-tasks task-02d66704dd184c7a9068c53616102f1c \
  --num-repeats 1 --concurrency 1 --output results/apex-pro-smoke/rollouts.jsonl
uv run --no-sync python benchmarks/apex_agents_pro/score.py results/apex-pro-smoke/rollouts.jsonl --tasks 1 --repeats 1
```

## AGA with OpenSandbox

Use an existing allocation or driver with Docker BuildKit, registry write access, and a reachable
Super 4 endpoint. The OpenSandbox deployment needs direct pod-to-pod TCP, shared host storage
and a route back to Gym's model server. If the driver hostname does not resolve to a reachable
address, append `++default_host="$GYM_HOST_IP"` with that address. The agent reaches the apps
container's MCP ports through loopback forwarding. Both containers mount the workspace and readiness volumes.
Budget 4 CPUs and 24,000 MiB **each**. The separate verifier needs outbound judge access.
The presets target Linux AMD64. The base manifests include ARM64, but task dependencies still
need an ARM64 build check. AGA's policy GPU and sandbox workers may have different architectures.
Gym's Singularity path cannot run these Compose groups.

```bash
: "${OPENSANDBOX_DOMAIN:?}" "${OPENSANDBOX_API_KEY:?}"
: "${APEX_SHARED_STORAGE:?absolute shared host path}" "${NEMO_GYM_BUILD_REPOSITORY:?writable registry prefix}"
uv run --no-sync python benchmarks/apex_agents_pro/prepare.py --backend opensandbox
uv run --no-sync gym eval run --benchmark apex_agents_pro/harbor_opensandbox --sandbox opensandbox \
  --model-url "$POLICY_URL" --concurrency 4 --output results/apex-pro/rollouts.jsonl
uv run --no-sync python benchmarks/apex_agents_pro/score.py results/apex-pro/rollouts.jsonl
```

## Judge and Rubric Score

The separate verifier defaults to `openrouter/deepseek/deepseek-v4.1-flash` with low reasoning effort.
The judge must support strict JSON schema responses and the configured reasoning effort.
For a compatible custom endpoint, set `APEX_JUDGE_API_KEY` to its own key and append
`++judge_model_name=openai/<model> ++judge_base_url=https://host/v1 ++judge_reasoning_effort=low`
to the run command. Only the verifier receives that key.

Each run scores the fraction of binary criteria met, including automatic failures in the denominator.
Any missed criterion tagged `studio_severity_level = "Critical"` zeros that run. The release has
3,087 criteria, 215 explicitly critical. Untagged criteria, including Python database checks,
are counted without a critical flag. Mercor's weighted reward with penalties for failed core
criteria is a different metric, preserved as `verifier_rewards.upstream_reward`.

`score.py` averages the four runs of each task, then the 100 task means. Its 95% percentile
interval resamples whole tasks with replacement (10,000 draws, seed 0). It excludes masked
attempts and rejects incomplete, duplicate or ungraded runs. A judge failure exits 75 without
a reward, which the separate verifier path masks. A missing deliverable can earn a genuine zero.
