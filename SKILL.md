---
name: minimax-h3-colab
description: >-
  Runbook for deploying and operating MiniMax-H3 (BF16 + INT8 Qwen3-VL + FP16 VAE + SeedVR2 7B video diffusion upscaler)
  in ComfyUI on Google Colab Pro (A100 80GB + High-RAM), including Cloudflare tunnel startup, exact workflow wiring,
  high-clarity parameter defaults, and Safari/ComfyUI troubleshooting. Use whenever the user starts a new Colab Pro
  runtime for MiniMax-H3 or asks to set up, tune, or debug their MiniMax-H3 ComfyUI workflow.
---

# MiniMax-H3 on Google Colab Pro (ComfyUI + SeedVR2 Runbook)

## Target Hardware
- **Google Colab Pro**: **NVIDIA A100 80GB** + **High-RAM** (~171 GB RAM, ~235 GB disk).
- Remind the user to disconnect and delete the runtime when finished to conserve Compute Units.

## Cell 1: Install ComfyUI, Tools, and SeedVR2 Plugin
```bash
!git clone https://github.com/comfyanonymous/ComfyUI.git /content/ComfyUI
%cd /content/ComfyUI
!pip install -q -r requirements.txt

!apt-get -y install -qq aria2
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared
!chmod +x /usr/local/bin/cloudflared

!git clone https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler.git /content/ComfyUI/custom_nodes/ComfyUI-SeedVR2_VideoUpscaler
!pip install -q -r /content/ComfyUI/custom_nodes/ComfyUI-SeedVR2_VideoUpscaler/requirements.txt
```

## Cell 2: Download Verified High-Precision Models
```bash
# 1. Diffusion model: pruned BF16 (~40 GB)
!aria2c -x 16 -s 16 -d /content/ComfyUI/models/diffusion_models -o minimax_h3_fl2va_pruned_bf16.safetensors \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors"

# 2. Text encoder: INT8 Qwen3-VL-32B (~32 GB, noticeably sharper prompt fidelity than nvfp4_awq)
!aria2c -x 16 -s 16 -d /content/ComfyUI/models/text_encoders -o qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"

# 3. Video VAE (unquantized FP16, ~5.2 GB) + Audio VAE (FP32, ~605 MB)
!aria2c -x 16 -s 16 -d /content/ComfyUI/models/vae -o minimax_h3_video_vae_fp16.safetensors \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors"
!aria2c -x 16 -s 16 -d /content/ComfyUI/models/vae -o minimax_h3_audio_vae_fp32.safetensors \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors"

# 4. 8-step Turbo LoRA (~1.96 GB; required by ComfyUI template validation even when turbo_mode=false)
!aria2c -x 16 -s 16 -d /content/ComfyUI/models/loras -o minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors" \
  || !aria2c -x 16 -s 16 -d /content/ComfyUI/models/loras -o minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors \
  "https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
```
- Note: SeedVR2 7B weights (`seedvr2_ema_7b_sharp_fp16.safetensors` and `ema_vae_fp16.safetensors`) auto-download on first run.
- If downloading models while ComfyUI is already running, use Colab's bottom-left **Terminal** (without `!`), then press `R` in ComfyUI to refresh node definitions.

## Cell 3: Start ComfyUI + Reliable Cloudflare Tunnel
Never use `output.serve_kernel_port_as_window(8188)` on Safari (blocked by cross-site tracking prevention), and never read `cloudflared` via `PIPE` + `break` (causes pipe hang/disconnect). Redirect tunnel logs to a file instead:
```python
import subprocess, threading, time, re

def start_tunnel():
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
Wait for `To see the GUI go to: http://0.0.0.0:8188` before opening the `trycloudflare.com` URL.

## Verified Workflow Configuration (`MiniMax-H3-BF16-SeedVR2`)
Start from the built-in template **MiniMax H3: Image to Video** (`video_minimax_h3_i2v`), remove `Load Image` (and its unused helper nodes) for pure Text-to-Video, and wire:
`Resolution Selector` → `Image to Video (MiniMax H3)` → `Get Video Components` → `SeedVR2 Video Upscaler` (with `SeedVR2 (Down)Load DiT Model` & `SeedVR2 (Down)Load VAE Model`) → `Create Video` (re-attaching `audio` and `fps` from `Get Video Components`) → `Save Video`.

### Required Parameter Defaults
- **Resolution Selector**:
  - `aspect_ratio`: `16:9` (change only this to switch between `16:9`, `9:16`, `1:1`)
  - `megapixels`: **`0.98`** (**CRITICAL**: template defaults to `0.4` / ~640×640, which causes severe blur and garbled eyes/logos!)
  - `multiple`: `32` (do not change)
- **Image to Video (MiniMax H3)**:
  - `unet_name`: `minimax_h3_fl2va_pruned_bf16.safetensors`
  - `clip_name`: `qwen3vl_32b_minimax_h3_int8_convrot.safetensors`
  - `vae_name`: `minimax_h3_video_vae_fp16.safetensors`
  - `audio_vae`: `minimax_h3_audio_vae_fp32.safetensors`
  - `turbo_mode`: `false` for final quality (`true` for fast 8-step tests)
  - `duration`: `5.0`–`6.0` for highest stability (or `15.0` when needed)
- **SeedVR2 (Down)Load DiT Model**: `seedvr2_ema_7b_sharp_fp16.safetensors`
- **SeedVR2 (Down)Load VAE Model**: `ema_vae_fp16.safetensors`
- **SeedVR2 Video Upscaler**:
  - `resolution`: `1080`
  - `temporal_overlap`: **`3`** (prevents batch-boundary flicker and eye/logo jitter)
  - `batch_size`: **`33`** (fallback to **`17`** if OOM; must satisfy `4n + 1`)
- **Save Video**:
  - `format`: `mp4`, `codec`: `h264` (fixes Safari `Video failed to load`)

## Persistence & Known Gotchas
- Export the workflow via **Workflow → Export** to local Mac JSON so it survives Colab runtime resets (generated `.mp4` files also embed the workflow).
- Outputs are saved under `/content/ComfyUI/output/video/`.
- Avoid `RealESRGAN_x2plus` on MiniMax-H3 video: per-frame GAN upscaling hallucinates/garbles distant eyes and text/logos; always prefer SeedVR2 video diffusion upscaling.
- If an `Unsaved Workflow` tab sticks in ComfyUI, click its `×` and choose **Don't Save / Discard**.
