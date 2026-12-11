# Google Colab Pro 部署 MiniMax-H3（BF16 + SeedVR2 高清视频工作流）完整指南

本文档汇总了本次在 **Google Colab Pro（A100 80GB）** 上部署 **MiniMax-H3** 音视频一体生成模型、接入 **ComfyUI** 与 **SeedVR2 7B 视频扩散超分** 的完整流程、参数配置与排错记录。下次 Colab 运行时重置后，直接按本文档顺序运行即可一键复现。

---

## 一、推荐硬件配置（Colab Pro）

| 规格项 | 推荐设置 | 说明 |
| :--- | :--- | :--- |
| **GPU** | **NVIDIA A100 80GB** | 完整支持无损剪枝 BF16 主模型 + FP16 VAE + SeedVR2 7B 超分 |
| **系统内存** | **高 RAM（High-RAM，~171 GB）** | 避免大模型切换加载时内存溢出 |
| **本地磁盘** | **≥ 200 GB**（A100 默认约 235 GB） | 全套模型约占 75–85 GB（含 SeedVR2 首次自动下载权重） |

> [!TIP]
> 在 Colab 菜单栏选择：**代码执行程序 → 更改运行时类型 → A100 GPU + 高 RAM**。用完后记得点 **断开连接并删除运行时** 以节省计算单元（Compute Units）。

---

## 二、一键部署步骤（按 Cell 顺序运行）

### Cell 1：安装 ComfyUI、高速下载器与公网隧道工具

```bash
# 1. 克隆最新版 ComfyUI 并安装依赖
!git clone https://github.com/comfyanonymous/ComfyUI.git /content/ComfyUI
%cd /content/ComfyUI
!pip install -q -r requirements.txt

# 2. 安装 aria2 和 cloudflared
!apt-get -y install -qq aria2
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared
!chmod +x /usr/local/bin/cloudflared

# 3. 安装 SeedVR2 视频扩散超分插件
!git clone https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler.git /content/ComfyUI/custom_nodes/ComfyUI-SeedVR2_VideoUpscaler
!pip install -q -r /content/ComfyUI/custom_nodes/ComfyUI-SeedVR2_VideoUpscaler/requirements.txt
```

### Cell 2：下载 MiniMax-H3 高精度全套模型

```bash
# 1. 无损剪枝 BF16 主模型（FL2VA，支持文生音视频 & 首尾帧生音视频，约 40GB）
!aria2c -x 16 -s 16 -d /content/ComfyUI/models/diffusion_models -o minimax_h3_fl2va_pruned_bf16.safetensors \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors"

# 2. 高精度 INT8 多模态文本编码器（Qwen3-VL-32B，约 32GB，比 nvfp4_awq 理解更准）
!aria2c -x 16 -s 16 -d /content/ComfyUI/models/text_encoders -o qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"

# 3. 未量化 FP16 视频 VAE（约 5.2GB，画质明显优于 INT8 版）+ 音频 VAE（605MB）
!aria2c -x 16 -s 16 -d /content/ComfyUI/models/vae -o minimax_h3_video_vae_fp16.safetensors \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors"
!aria2c -x 16 -s 16 -d /content/ComfyUI/models/vae -o minimax_h3_audio_vae_fp32.safetensors \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors"

# 4. 8 步 Turbo 加速 LoRA（约 1.96GB，ComfyUI 模板校验必需，也可用于快速抽卡测试）
!aria2c -x 16 -s 16 -d /content/ComfyUI/models/loras -o minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors" \
  || !aria2c -x 16 -s 16 -d /content/ComfyUI/models/loras -o minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors \
  "https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
```

> [!NOTE]
> SeedVR2 的 7B 超分权重（`seedvr2_ema_7b_sharp_fp16.safetensors` 和 `ema_vae_fp16.safetensors`）会在工作流首次运行时由插件自动下载，无需手动下载。

### Cell 3：启动 ComfyUI 与 Cloudflare 公网隧道（修复 Safari 断连问题）

```python
import subprocess, threading, time, re

def start_tunnel():
    # 将日志写入文件，避免 PIPE 缓冲区写满导致隧道卡死或断开
    log_file = open("/content/cloudflared.log", "w")
    subprocess.Popen(
        ["cloudflared", "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8188"],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    for _ in range(60):
        time.sleep(1)
        with open("/content/cloudflared.log", "r") as f:
            m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", f.read())
            if m:
                print("\n==========================================")
                print("🔗 隧道已就绪（请等下方出现 To see the GUI 后再点）：")
                print("👉", m.group(0))
                print("==========================================\n", flush=True)
                return
    print("❌ 未获取到链接，请运行 !cat /content/cloudflared.log 查看原因")

threading.Thread(target=start_tunnel, daemon=True).start()

!python /content/ComfyUI/main.py --listen 0.0.0.0 --port 8188 --enable-cors-header "*"
```

> [!IMPORTANT]
> 一定要等到日志末尾出现 **`To see the GUI go to: http://0.0.0.0:8188`** 之后，再点击上面的 `https://xxxx.trycloudflare.com` 链接；并且**不要停止**这个 Cell。

---

## 三、工作流架构：`MiniMax-H3-BF16-SeedVR2`

在 ComfyUI 中从模板加载 **MiniMax H3: Image to Video** 后，删除不需要的 `Load Image`（做纯文生视频时），并在输出端串联 **SeedVR2 视频扩散超分**，同时保留立体声原声与帧率。

```mermaid
flowchart LR
    RS["Resolution Selector"] -->|width / height| H3["Image to Video (MiniMax H3)"]
    H3 -->|VIDEO| GVC["Get Video Components"]
    GVC -->|images| SVR["SeedVR2 Video Upscaler"]
    DIT["SeedVR2 (Down)Load DiT Model"] -->|SEEDVR2_DIT| SVR
    VAE["SeedVR2 (Down)Load VAE Model"] -->|SEEDVR2_VAE| SVR
    SVR -->|IMAGE| CV["Create Video"]
    GVC -->|audio| CV
    GVC -->|fps| CV
    CV -->|VIDEO| SV["Save Video (mp4 / h264)"]
```

### 核心节点参数清单

| 节点名称 | 关键参数 | 推荐值 | 说明 |
| :--- | :--- | :--- | :--- |
| **Resolution Selector** | `aspect_ratio` | `16:9` / `9:16` / `1:1` | **改画幅只改这一项** |
| | `megapixels` | **`0.98`** | **必改项！** 模板默认是 `0.4`（~640×640，极糊），务必拉到 `0.98`（原生 768p `1344×736`） |
| | `multiple` | `32` | VAE 宽高对齐倍数，**绝对不要改** |
| **Image to Video (MiniMax H3)** | `unet_name` | `minimax_h3_fl2va_pruned_bf16.safetensors` | 无损剪枝 BF16 主模型 |
| | `clip_name` | `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | INT8 高精度文本编码器 |
| | `vae_name` | `minimax_h3_video_vae_fp16.safetensors` | 未量化 FP16 视频 VAE |
| | `audio_vae` | `minimax_h3_audio_vae_fp32.safetensors` | 立体声音频 VAE |
| | `duration` | `5.0` – `6.0`（长片可试 `15.0`） | 5–8 秒最稳；15 秒耗时明显变长但支持同种子对比 |
| | `turbo_mode` | `false`（正式）/ `true`（测试） | `true` 为 8 步快速抽卡；定稿务必关成 `false` |
| **SeedVR2 (Down)Load DiT Model** | `model` | `seedvr2_ema_7b_sharp_fp16.safetensors` | 7B 锐利版扩散超分，稳五官与标志 |
| **SeedVR2 (Down)Load VAE Model** | `model` | `ema_vae_fp16.safetensors` | SeedVR2 配套 FP16 VAE |
| **SeedVR2 Video Upscaler** | `resolution` | `1080` | 自动按输入画幅等比放大到 1920×1080 |
| | `temporal_overlap` | **`3`** | 减少批次衔接处的画面闪烁与五官抖动 |
| | `batch_size` | **`33`**（OOM 则退回 `17`） | 需为 $4n+1$（如 17 / 33），保证帧间一致 |
| **Save Video** | `format` / `codec` | `mp4` / `h264` | 兼容 Safari 与 Mac 本地播放器 |

---

## 四、日常使用要点

1. **写提示词**：在 `Image to Video (MiniMax H3)` 节点顶部大黑框中填写画面描述，**同时写上希望听到的环境音/对白/配乐**，模型会同步生成立体声音轨（英文提示词通常最稳）。
2. **切回图生视频（I2V）**：新增一个 `Load Image` 节点上传首帧图片，把它的 `IMAGE` 输出连到主节点左上角的 `first_frame` 即可（也可同时连 `last_frame` 做首尾帧）。
3. **成品与工作流备份**：
   - 生成视频保存在 `/content/ComfyUI/output/video/`，且 **`.mp4` 文件内嵌了完整工作流**，下次直接把视频拖进 ComfyUI 画布就能还原全部节点和参数。
   - 建议再用菜单 **Workflow → Export** 导出一份 `.json` 存到 Mac 本地，防止 Colab 运行时清空 `/content`。

---

## 五、常见问题排错速查

| 现象 / 报错 | 原因 | 解决方法 |
| :--- | :--- | :--- |
| **Safari 进不去 ComfyUI / 白屏** | Safari 阻止第三方 Cookie 拦截了 `serve_kernel_port_as_window`，或 `cloudflared` 管道阻塞 | 使用本文 Cell 3 的日志文件轮询版 `cloudflared`，并等出现 `To see the GUI` 再打开 |
| **`Prompt has no outputs`** | 画布里没有连接输出节点 | 把 `VIDEO` 输出口连到 `Save Video` 节点 |
| **`lora_name is not available`** | 即使 `turbo_mode=false`，ComfyUI 仍会校验下拉框里的 LoRA 文件 | 下载 `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` 到 `models/loras/` 后按 `R` 刷新 |
| **`Load Image` 报 missing / 红框** | 模板默认示例图不在 `input/` 目录 | 纯文生视频直接选中 `Load Image` 按 `Delete` 删除；图生视频则点击 `choose file to upload` 上传本地图片 |
| **生成完显示 `Video failed to load`** | Safari 对默认 `auto`/`webm`/`vp9` 编码兼容性差 | 将 `Save Video` 改为 `format=mp4`、`codec=h264`，或直接去 Colab 左侧 `/content/ComfyUI/output/video/` 下载本地播放 |
| **眼睛乱闪、招牌标志变乱码 / 整体发糊** | 模板默认 `megapixels=0.4`（~640×640）底子太糊 + 传统逐帧 GAN 超分（RealESRGAN）瞎脑补 + `temporal_overlap=0` | `megapixels` 务必改成 **`0.98`**；换 **BF16 主模型 + INT8 文本编码器 + FP16 VAE + SeedVR2 7B 扩散超分（`temporal_overlap=3`）**；关掉 `turbo_mode` |
| **`Unsaved Workflow` 卡在标签栏** | ComfyUI 自动新建的未保存草稿标签 | 点标签上的 `×` 并在弹窗中选择 **Don't Save / Discard**，只保留 `MiniMax-H3-BF16-SeedVR2` |
