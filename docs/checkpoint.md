# Prepare the Qwen3 checkpoint

The supported GGUF is 1,509,347,712 bytes with SHA-256 `74878aba1d10648eae3d6cfef822f8c59ce3217b3808b35fce2dd02d975952a2`. If you already have the file, only the hash check is needed.

**Linux**

```bash
sha256sum ./models/Qwen3-0.6B-F16.gguf
```

**Windows**

```powershell
(Get-FileHash ./models/Qwen3-0.6B-F16.gguf -Algorithm SHA256).Hash.ToLowerInvariant()
```

To reproduce it from the published weights, start in the project root after running the build. Use a separate Python environment for the converter. Keep the source directory name `Qwen3-0.6B` because the converter can use it in GGUF metadata. [Pinned Qwen3 source](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)

**Linux**

```bash
python3 -m venv ./build/conversion-env
python_exe=./build/conversion-env/bin/python
"$python_exe" -m pip install -r ./build/dependencies/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
"$python_exe" ./scripts/prepare_model.py --download --input-dir ./models/Qwen3-0.6B --output ./models/Qwen3-0.6B-F16.gguf
```

**Windows**

```powershell
python -m venv ./build/conversion-env
$python = './build/conversion-env/Scripts/python.exe'
$llama = './build/dependencies/llama.cpp'
& $python -m pip install -r "$llama/requirements/requirements-convert_hf_to_gguf.txt"
& $python ./scripts/prepare_model.py --download --input-dir ./models/Qwen3-0.6B --output ./models/Qwen3-0.6B-F16.gguf
```

The script checks the sizes and SHA-256 digests of nine pinned source files before conversion, then verifies the resulting GGUF. With existing source files, omit `--download`. With a custom build directory, supply `--llama-source <build>/dependencies/llama.cpp`. [Checkpoint identity](../configs/checkpoint.json)

The converter comes from the same pinned llama.cpp revision as the inference runtime. [llama.cpp conversion source](https://github.com/ggml-org/llama.cpp/blob/b3fa69955ea81c3b60e77e3c1e2224c4a826ffb9/convert_hf_to_gguf.py)
