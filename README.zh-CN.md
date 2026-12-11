# MLX-IndexTTS

[English](README.md) ｜ 中文

在 Apple Silicon Mac 上用 MLX 运行 IndexTTS 1.5、2.0 和 2.5。提供零样本文字转语音、参考音色复刻、CLI 和本机 WebUI。

## 功能

- 支持 1.5、2.0、2.5，CLI 自动识别模型版本。
- 支持 GPT 量化、预制 NPZ 音色、分段合成和同步播放。
- 2.0 和 2.5 支持八种情绪及混合情绪。2.5 新增独立情绪参考音频、模型时长控制，以及中文、英文、日文、西班牙文、阿拉伯文合成。
- WebUI 支持中英文、常驻模型、音色搜索试听和删除自建 NPZ。

## 安装

需要 Apple Silicon Mac、Python 3.10 或更新版本，以及 [uv](https://docs.astral.sh/uv/)。

```bash
git clone https://github.com/solar2ain/mlx-indextts.git
cd mlx-indextts
uv sync
```

默认的 `inference` 组已经包含 `v25`，也能运行 2.0 和 1.5。下文示例使用默认依赖，直接运行 `uv run`。

只运行或转换 2.0，可以用 `uv sync --no-default-groups --extra v2`。只转换 1.5，可以用 `uv sync --no-default-groups --extra convert`。已有转换好的 1.5 权重时，用 `uv sync --no-default-groups` 即可合成。使用轻量环境时，`uv run` 也传入安装时的依赖选项。CLI 用 `-m` 选择模型，WebUI 用模型下拉框选择。

## 转换与合成

在仓库根目录执行。

### IndexTTS 2.5

下载官方权重，转换为 8-bit MLX 模型，再用内置的温暖少女参考音频合成。

```bash
uv run hf download IndexTeam/IndexTTS-2.5 --revision d0aa86e75bb6f3437f3831e95056fa72842d89ef --local-dir models/IndexTTS-2.5-source
uv run mlx-indextts convert --model-dir models/IndexTTS-2.5-source -o models/mlx-IndexTTS-2.5-8bit --quantize 8 --dtype float16
uv run mlx-indextts generate -m models/mlx-IndexTTS-2.5-8bit -r "mlx_indextts/webui_static/samples/温暖少女.mp3" -t "清晨下过一阵小雨。石板路还湿着。" --language zh --seed 42 --play -o output-girl.wav
```

### IndexTTS 2.0

```bash
uv run mlx-indextts convert --model-dir /path/to/indexTTS-2 -o models/mlx-indexTTS-2.0
uv run mlx-indextts generate -m models/mlx-indexTTS-2.0 -r "mlx_indextts/webui_static/samples/温暖少女.mp3" -t "风停以后，河面安静了下来。" --emotion calm --emo-alpha 0.65 --seed 42 -q 8 -o output-v20.wav
```

### IndexTTS 1.5

```bash
uv run mlx-indextts convert --model-dir /path/to/indexTTS-1.5 -o models/mlx-indexTTS-1.5
uv run mlx-indextts generate -m models/mlx-indexTTS-1.5 -r "mlx_indextts/webui_static/samples/温暖少女.mp3" -t "你好，这是一个语音合成测试。" --seed 42 -o output-v15.wav
```

### 合成同时播放

```bash
# 2.5
uv run mlx-indextts generate -m models/mlx-IndexTTS-2.5-8bit -r mlx_indextts/webui_static/samples/voice_01.wav -t "清晨下过一阵小雨。石板路还湿着。我们沿着河边慢慢往前走。远处传来几声鸟叫。" --language zh --seed 42 --max-text-tokens 16 --interval-silence 200 --play -o output-voice01.wav

# 2.0
uv run mlx-indextts generate -m models/mlx-indexTTS-2.0 -r mlx_indextts/webui_static/samples/voice_01.wav -t "清晨下过一阵小雨。石板路还湿着。我们沿着河边慢慢往前走。远处传来几声鸟叫。" --seed 42 --max-text-tokens 16 --interval-silence 200 --play -o output-play-v20.wav

# 1.5
uv run mlx-indextts generate -m models/mlx-indexTTS-1.5 -r mlx_indextts/webui_static/samples/voice_01.wav -t "清晨下过一阵小雨。石板路还湿着。我们沿着河边慢慢往前走。远处传来几声鸟叫。" --seed 42 --max-text-tokens 16 --interval-silence 200 --play -o output-play-v15.wav
```

### 预制音色

先生成 NPZ，再用它合成可以跳过参考音频处理。每个版本使用各自的 NPZ，2.5 还会校验模型修订版本。

```bash
# 2.5
uv run mlx-indextts speaker -m models/mlx-IndexTTS-2.5-8bit -r "mlx_indextts/webui_static/samples/温暖少女.mp3" -o speaker-v25.npz
uv run mlx-indextts generate -m models/mlx-IndexTTS-2.5-8bit -r speaker-v25.npz -t "窗外渐渐安静下来。" --language zh --seed 42 -o output-npz-v25.wav

# 2.0
uv run mlx-indextts speaker -m models/mlx-indexTTS-2.0 -r "mlx_indextts/webui_static/samples/温暖少女.mp3" -o speaker-v20.npz
uv run mlx-indextts generate -m models/mlx-indexTTS-2.0 -r speaker-v20.npz -t "窗外渐渐安静下来。" --seed 42 -o output-npz-v20.wav

# 1.5
uv run mlx-indextts speaker -m models/mlx-indexTTS-1.5 -r "mlx_indextts/webui_static/samples/温暖少女.mp3" -o speaker-v15.npz
uv run mlx-indextts generate -m models/mlx-indexTTS-1.5 -r speaker-v15.npz -t "窗外渐渐安静下来。" --seed 42 -o output-npz-v15.wav
```

2.0 离线运行前可以准备好 Hugging Face 缓存并使用 `HF_HUB_OFFLINE=1`。也可以将 W2V-BERT、MaskGCT SemanticCodec、CAMPPlus 和用于转换的 BigVGAN 文件放在 `<模型目录>/hf_cache` 或 `INDEXTTS_HF_CACHE` 指定的目录中，保留原仓库的目录结构。已有的 2.0 音色 NPZ 可以跳过参考音频模型。详细文件路径见 [英文文档](README.md#1-convert-model-auto-detects-version)。

## 本机 WebUI

```bash
uv run mlx-indextts webui --resident
```

在模型下拉框里选择 2.5、2.0 或 1.5。[打开本机声音工作台](http://127.0.0.1:7860)

界面默认跟随浏览器语言，也可以从顶部的语言下拉框切换为中文或英文。界面语言和 2.5 的合成语言分别设置。

- 模型下拉框下方的 **MLX 缓存上限** 滑条范围为 1–8 GiB，默认 2 GiB。CLI 可用 `--cache-limit` 设置，`0` 关闭缓存。进程实际占用还包括模型权重、活跃张量和参考音频处理。
- 开启 **常驻模型** 后，首次合成加载模型，后续复用。点击 **释放模型** 可以回收工作进程的内存。调整缓存滑条时，已加载的模型可以继续复用。
- 音色库可以搜索、试听或使用内置的预制音色。默认使用温暖少女。自建 NPZ 可从 **我的 NPZ** 下载、复用和删除。要隐藏本地音色，在参考音频目录的 `.webui-ignore` 里逐行列出不带扩展名的文件名。
- **高级合成参数** 提供温度、Top-p、Top-k、重复惩罚、随机种子、量化、分段、语速和停顿等设置。支持情绪的模型还提供扩散步数、CFG 和情绪强度。
- **合成同时播放** 会在第一段完成时开始播放，后续段继续生成。点击 **停止合成** 会停止工作进程和实时播放。点击或拖动顶部波形可以定位已生成的音频。

默认读取 `models/`，输出到 `test_outputs/webui/`。使用 `--models-dir`、`--output-dir`、`--references-dir` 或 `--port` 修改路径和端口。

## 常用参数

| 参数 | 用途 |
|---|---|
| `--play` | 合成同时播放。macOS 优先用 `ffplay` 连续送入 PCM，无 `ffplay` 时使用 `afplay`。 |
| `--max-text-tokens` | 每段文本 token 上限。优先在句号等句末标点处分段。 |
| `--interval-silence` | 段间停顿，单位毫秒。设为 0 时可以交叠段落边缘。 |
| `--padding mlx` / `--padding numpy` | MLX 优先速度，NumPy 可降低部分模型的 MLX 活跃内存。 |
| `--language` | 2.5 合成语言，默认 `auto`，也可选 `zh`、`en`、`ja`、`es` 或 `ar`。 |
| `--duration-factor` | 2.5 模型时长倍率，默认 1，增大时加长模型生成的语音。 |
| `--speed` | 后处理语速，可在基本保留音高的情况下改变时长。 |
| `--emotion` | 2.0 和 2.5 的指定情绪，包括 `happy`、`angry`、`sad`、`afraid`、`disgusted`、`melancholic`、`surprised`、`calm`，也可用 `happy:0.6,sad:0.4` 混合。 |
| `--emotion-reference-audio` | 2.5 的独立情绪参考音频。 |
| `--verbose` / `--quiet` | 查看详细日志和计时，或隐藏加载和生成进度。 |

命令完整参数可通过 `mlx-indextts generate --help` 查看。

## Python API

```python
# 2.5
from mlx_indextts import IndexTTSv25

text = "窗外渐渐安静下来。"
reference = "mlx_indextts/webui_static/samples/voice_01.wav"

tts = IndexTTSv25("models/mlx-IndexTTS-2.5-8bit")
audio = tts.generate(text, reference, language="zh", seed=42, output_path="output-api-v25.wav")
```

```python
# 2.0
from mlx_indextts.generate_v2 import IndexTTSv2

text = "窗外渐渐安静下来。"
reference = "mlx_indextts/webui_static/samples/voice_01.wav"

tts = IndexTTSv2("models/mlx-indexTTS-2.0")
audio = tts.generate(text, reference, emotion="calm", seed=42, output_path="output-api-v20.wav")
```

```python
# 1.5
from mlx_indextts.generate import IndexTTS

text = "窗外渐渐安静下来。"
reference = "mlx_indextts/webui_static/samples/voice_01.wav"

tts = IndexTTS.load_model("models/mlx-indexTTS-1.5")
audio = tts.generate(text, ref_audio=reference, seed=42)
tts.save_audio(audio, "output-api-v15.wav")
```

2.5 的 `generate()` 返回完整波形，`stream()` 逐段返回波形。

## GPU 实测

设备是 32 GiB 统一内存的 Apple M2 Max，MLX 0.31.1。对比固定四句中文、seed 42 和 200 毫秒段间停顿，使用各版本预制音色和 8-bit GPT。RTF 为合成耗时除以生成音频时长。

| 模型 | 填充 | 加载 | 音频时长 | 合成 | RTF | MLX 活跃内存峰值 |
|---|---|---:|---:|---:|---:|---:|
| 2.5 | MLX | 1.30 秒 | 8.06 秒 | 8.10 秒 | 1.006 | 4.54 GiB |
| 2.0 | MLX | 1.59 秒 | 8.68 秒 | 9.45 秒 | 1.088 | 6.06 GiB |
| 2.0 | NumPy | 1.56 秒 | 8.68 秒 | 9.70 秒 | 1.116 | 4.40 GiB |
| 1.5 | MLX | 0.21 秒 | 9.13 秒 | 4.50 秒 | 0.492 | 4.70 GiB |

另一次 2.5 测试使用原始参考音频、seed 42，合成三段共 44.80 秒。以下峰值来自 macOS 对整个 Python 进程物理内存占用的采样。

| 缓存设置 | 加载 | 合成（含参考音频预处理） | RTF | 进程内存峰值 |
|---|---:|---:|---:|---:|
| 1 GiB | 1.35 秒 | 35.04 秒 | 0.782 | 9.09 GiB |
| 2 GiB | 1.31 秒 | 32.68 秒 | 0.730 | 10.42 GiB |
| 4 GiB | 1.28 秒 | 32.51 秒 | 0.726 | 12.33 GiB |

三次输出的 PCM 逐字节一致。耗时随文本、参考音频和系统负载而变化。

### Bench 命令

```bash
# 三版填充对照
uv run python scripts/benchmark.py --v25 --mlx-only -q 8 --padding both --language zh --seed 42 --max-text-tokens 96 --interval-silence 200 -r "mlx_indextts/webui_static/samples/温暖少女.mp3" -t "清晨下过一阵小雨。石板路还湿着。我们沿着河边慢慢往前走。远处传来几声鸟叫。" -o test_outputs/bench-padding-modes

# 单版本测试
uv run python scripts/benchmark.py --v25-only --language zh --seed 42 --max-text-tokens 96 --interval-silence 200 -r "mlx_indextts/webui_static/samples/温暖少女.mp3" -t "清晨下过一阵小雨。石板路还湿着。我们沿着河边慢慢往前走。远处传来几声鸟叫。" -o test_outputs/bench-v25
uv run python scripts/benchmark.py --v20-only --mlx-only -q 8 --seed 42 --max-text-tokens 96 --interval-silence 200 -r "mlx_indextts/webui_static/samples/温暖少女.mp3" -t "清晨下过一阵小雨。石板路还湿着。我们沿着河边慢慢往前走。远处传来几声鸟叫。" -o test_outputs/bench-v20-q8
uv run python scripts/benchmark.py --v15-only --mlx-only -q 8 --seed 42 --max-text-tokens 96 --interval-silence 200 -r "mlx_indextts/webui_static/samples/温暖少女.mp3" -t "清晨下过一阵小雨。石板路还湿着。我们沿着河边慢慢往前走。远处传来几声鸟叫。" -o test_outputs/bench-v15-q8
```

## 许可证

代码使用 [MIT 许可证](LICENSE)。2.5 官方权重遵循独立的模型使用条款，见 [官方模型卡](https://huggingface.co/IndexTeam/IndexTTS-2.5)。

## 致谢

- [IndexTTS](https://github.com/index-tts/index-tts) 提供原始 PyTorch 实现，[MLX](https://github.com/ml-explore/mlx) 提供 Apple Silicon 推理框架。
- 感谢 [Jup33Q](https://github.com/Jup33Q/mlx-indextts/commit/4f7e2fd)、[oc007us](https://github.com/oc007us/mlx-indextts/commit/0840c6a) 和 [samni728](https://github.com/samni728/mlx-indextts2.5/commit/297e303) 对离线模型加载、依赖和 CAMPPlus 加载的贡献。
- 感谢 [vanch007 和贡献者](https://github.com/vanch007/mlx-indextts2/pull/3) 对 2.5 移植、分词器、模型转换和音色缓存的贡献。2.0 采样改进也基于 [alexthecarp](https://github.com/alexthecarp/mlx-indextts/commit/c610832) 和 [zjhChester](https://github.com/zjhChester/mlx-indextts/commit/bf9c942) 的工作。
