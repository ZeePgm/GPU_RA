# 在 Linux GPU 上复跑 OLMoE W2 / Linux GPU reproduction

本页从一次新的 stock 路由审计开始，在同一台 GPU 上生成分拆原生参考、CUPTI 成本表和两份受控记录。若只需核对已发布的数值与终态，从首页的 CPU 回放开始。下列命令在同一个 Bash 会话中执行。[中文首页](../../README.zh-CN.md) · [English overview](../../README.md) · [L20 验收报告](../../reports/platform-moe-001/README.md)

Run the Bash blocks in order on one Linux x86-64 SM89 GPU. Use a fresh checkout of the platform tag, a new experiment ID and a new data directory. The native reference, exclusion proof and compute profile must come from this run. The replay companion supplies the pinned dependency list, build headers and the earlier TinyLlama header used to identify EventLab's media configuration.

## 环境与模型 / Environment and model

正式端点使用 L20（46,068 MiB 显存）、驱动 595.112.07、CUDA Toolkit 13.2.86、Python 3.12.3、vLLM 0.11.2、PyTorch 2.9.0（CUDA 12.8）及 Triton 3.5.0。实测 KV 预算为 512 MiB，正式进程的 PyTorch 峰值分配 / 预留为 13.41 / 13.45 GiB。模型索引登记 13,838,323,712 字节张量。另需 Git、C/C++ 编译器、CMake 3.24+、PowerShell 7、jq、可读的 GPU 活动计数器，以及存放模型、软件包、构建产物和新运行的空间。[环境与包身份](../../reports/platform-moe-001/l20/environment.json) · [模型文件及哈希](../../reports/platform-moe-001/l20/model-identity.json)

在已检出的平台标签根目录运行。将首页的同名 ZIP 放在检出目录旁，或将 `asset` 指向本地副本。使用完整 Git 历史，环境登记会核对平台基线的祖先提交。此处使用单卡、短主机名，与现有端点检查一致。

```bash
set -euo pipefail
source_root="$(pwd -P)"
asset="$source_root/../olmoe-l20-replay-v1.zip"
id="olmoe-l20-$(date -u +%Y%m%d%H%M%S)"
scratch="$source_root/../$id-data"
mkdir "$scratch"
scratch="$(cd "$scratch" && pwd -P)"
export GPU_RA_DATA_ROOT="$scratch/bundles"
mkdir -p "$GPU_RA_DATA_ROOT"
export CUDA_PATH=/usr/local/cuda-13.2 CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0
export PATH="$CUDA_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
pws="$(realpath "$(command -v pwsh)")"

printf '%s  %s\n' fa4774b0cecf208ca546e2b27e60b93f4da02b48cafc1cd59c09b03cac8c4f01 "$asset" | sha256sum -c -
python3.12 -m zipfile -e "$asset" "$scratch/inputs"
inputs="$scratch/inputs"
python3.12 -m venv --copies "$scratch/venv"
source "$scratch/venv/bin/activate"
py="$scratch/venv/bin/python"
jq -r '.[] | .name + "==" + .version' "$inputs/gpu/packages.json" > "$scratch/requirements.txt"
"$py" -m pip install --no-deps -r "$scratch/requirements.txt"

model="$scratch/OLMoE-1B-7B-0924"
cp reports/platform-moe-001/l20/model-identity.json "$model.sources.json"
"$py" - "$model" <<'PY'
import json, sys
from pathlib import Path
from huggingface_hub import snapshot_download
model = Path(sys.argv[1])
source = json.loads(model.with_suffix(".sources.json").read_bytes())
snapshot_download(repo_id=source["repository"], revision=source["revision"],
                  allow_patterns=list(source["files"]), local_dir=model)
PY
```

The model is downloaded separately at its recorded revision. The environment preparer verifies the downloaded files, the installed package versions, the GPU identity and the instrumented module pair. Keep the original model and the virtual environment outside the source checkout.

## 构建、接入和登记 / Build and register

vLLM 的接入发生在项目的 worker 中。它在运行时接管第 0 层的 W2 分派，并保留 Triton 的原生补集。下列 `ptx/olmoe_w2.py` 命令从同一份编译器 PTX 生成原生和受控模块，核对唯一被改写的 2 字节权重读取。上游 vLLM wheel 按锁文件安装。项目随附的 llama.cpp 补丁用于 Qwen 路径。[运行时分派](../../src/adapters/olmoe/partition.py) · [PTX 改写](../../ptx/olmoe_w2.py) · [第三方声明](../../THIRD_PARTY_NOTICES.md)

从新标签检出派生本次实验。将新配置的主机、GPU UUID、名称和驱动改为本机实测值，其余固定算术及调度条件沿用 L20 用例。命令保留完整 GPU 身份核对。在其他架构上使用此流程前，需先提供适配该架构并通过审计的模块对。

```bash
if ! git show-ref --verify --quiet refs/heads/feat/Platform; then
    git branch feat/Platform HEAD
fi
test "$(git rev-parse feat/Platform)" = "$(git rev-parse HEAD)"
created=$("$py" reproduction/experiment.py new --id "$id" --version platform \
    --title 'OLMoE L20 reproduction' --purpose 'Repeat the routed W2 reference, cost and record checks')
cd "$(jq -er .worktree <<< "$created")"
cfg="experiments/$id/config.json"
gpu_fields=$(nvidia-smi --query-gpu=name,uuid,compute_cap,driver_version --format=csv,noheader)
test "$(wc -l <<< "$gpu_fields")" -eq 1
IFS=, read -r gpu uuid sm driver <<< "$gpu_fields"
test "$(xargs <<< "$sm")" = 8.9
jq --arg id "$id" --arg host "$(hostname)" --arg gpu "$(xargs <<< "$gpu")" \
   --arg uuid "$(xargs <<< "$uuid")" --arg driver "$(xargs <<< "$driver")" \
   '.experiment_id=$id | .environment += {endpoint:$host,gpu:$gpu,gpu_uuid:$uuid,driver_version:$driver}' \
   experiments/platform-moe-001/config.json > "$cfg"
git add "experiments/$id" "reports/$id"
git commit -m "Register $id on the measured endpoint"

cupti="$CUDA_PATH/include"
if [ ! -f "$cupti/cupti.h" ]; then cupti="$CUDA_PATH/extras/CUPTI/include"; fi
test -f "$cupti/cupti.h"
cmake -S adapters/vllm -B "$scratch/bridge" -DCMAKE_BUILD_TYPE=Release \
    -DCUDAToolkit_ROOT="$CUDA_PATH" -DGPU_RA_TOOLKIT_HEADERS="$cupti" \
    -DLLAMA_VENDOR="$inputs/llama.cpp/vendor"
cmake --build "$scratch/bridge" --parallel 4 --target gpu_ra_cuda_bridge gpu-ra-activity gpu-ra-host-cli
"$py" ptx/olmoe_w2.py --nvcc "$CUDA_PATH/bin/nvcc" --output "$scratch/pair"
```

## 原生参考、校准和正式请求 / Reference, calibration and records

`launch` 只负责登记命令并执行生成的 `launch.ps1`。模型运行时使用原科学入口。每次登记引用本次生成的输入。中断或失败后保留该次运行并使用新的运行 ID。[实验流程](../../reproduction/EXPERIMENTS.md) · [实际分派入口](../../src/adapters/olmoe/cli.py)

```bash
export PYTHONDONTWRITEBYTECODE=1
launch() {
    local run_id="$1" prepared
    shift
    prepared=$("$py" -B reproduction/experiment.py start --id "$id" --run "$run_id" "$@" --output '{run_dir}')
    "$pws" -NoProfile -File "$(jq -er .launcher <<< "$prepared")"
}
runroot="$scratch/runs/$id"
launch env --input "$model.sources.json" --input "$inputs/gpu/packages.json" \
    --input "$scratch/pair/module-pair.json" --input "$inputs/gpu/prior-media/header.json" \
    -- "$py" -B src/adapters/olmoe/prepare.py --case '{config}' --packages-lock "$inputs/gpu/packages.json" \
    --model "$model" --pair "$scratch/pair/module-pair.json" --bin "$scratch/bridge/bin" \
    --prior-trace "$inputs/gpu/prior-media" --toolkit "$CUDA_PATH"

export GPU_RA_MOE_ENV="$runroot/env/data/environment-lock.json"
export GPU_RA_ADAPTERS="$runroot/env/data/adapters.local.json"
lock=(--input "$GPU_RA_MOE_ENV" --input "$GPU_RA_ADAPTERS")
entry=("$pws" -NoProfile -File "$PWD/scripts/gpu-ra.ps1")
launch stock "${lock[@]}" -- "${entry[@]}" native-audit --framework vllm --case '{config}' --reference stock
resolved="$runroot/stock/data/resolved-case.json"
native="$runroot/native/data"
launch native "${lock[@]}" --input "$resolved" -- "${entry[@]}" native-audit --framework vllm \
    --case "$resolved" --reference native-partitioned
launch proof "${lock[@]}" --input "$native/request-0/witness.json" -- "$py" -B tests/olmoe/exclusion.py \
    --request "$native/request-0"
proof="$runroot/proof/data/native-exclusion-proof.json"
plan_args=(plan --framework vllm --case "$resolved" --audit "$native")
launch plan "${lock[@]}" --input "$resolved" --input "$native/worker-0.json" -- "${entry[@]}" "${plan_args[@]}"
pending="$runroot/plan/data/plan.json"
launch calibration "${lock[@]}" --input "$pending" -- "${entry[@]}" calibrate --framework vllm --plan "$pending"
profile="$runroot/calibration/data/profile.json"
launch ready "${lock[@]}" --input "$resolved" --input "$native/worker-0.json" --input "$profile" --input "$proof" \
    -- "${entry[@]}" "${plan_args[@]}" --compute-table "$profile" --exclusion-proof "$proof"
ready="$runroot/ready/data/plan.json"
formal=(run-plan --framework vllm --plan "$ready" --compute-table "$profile" --mode record)
launch base "${lock[@]}" --input "$ready" --input "$profile" -- "${entry[@]}" "${formal[@]}" --host-hold-ns 0
launch hold "${lock[@]}" --input "$ready" --input "$profile" -- "${entry[@]}" "${formal[@]}" --host-hold-ns 20000000
for mode in base hold; do
    "${entry[@]}" replay --trace "$runroot/$mode/data/request-0/trace"
done
```

固定输入为 ID 100–115 重复两次，贪心生成两步。对同一台设备上的 base、hold 和各自回放，核对目标时间、终点、语义哈希、选中范围的实际读取，以及相对本机分拆原生参考的完整 logits 和有效 KV。每份新成本表独立采样。原始 L20 的精确目标和窗口分布可作同表复核的参考。[原生成本](../../reports/platform-moe-001/l20/compute-profile.json) · [数值逐项比较](../../reports/platform-moe-001/l20/numeric-comparison.json) · [时钟与终态](../../reports/platform-moe-001/l20/replay.json)

按每次运行的实测结果填写 `finish` 的判定和结论，提交报告 B 后逐次执行 `verify`。交付回执应给出 `report_committed=true` 及对应 B。下例中的 `RUN`、`VERDICT`、`CONCLUSION` 由本次核对填写。完整 C01–C10 另含短用例、拒绝路径和兼容性检查。[47 项原始判据](../../tests/olmoe/cases-v1.json) · [逐项结果](../../reports/platform-moe-001/l20/case-matrix.json)

```bash
"$py" reproduction/experiment.py finish --id "$id" --run "$RUN" --verdict "$VERDICT" --conclusion "$CONCLUSION"
git add DATASETS.json "reports/$id" "evidence/$id"
git commit -m "Seal $id $RUN"
"$py" reproduction/experiment.py verify --id "$id" --run "$RUN"
```
