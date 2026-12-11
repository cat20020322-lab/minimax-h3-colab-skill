# MiniMax-H3 Colab Pro + SeedVR2 Agent Skill

一套可直接装进 **Antigravity / Claude Code / Cursor / Codex** 的开源 Agent Skill（也附带完整手工复现文档），帮你在 **Google Colab Pro（NVIDIA A100 80GB + High-RAM）** 上一键部署满血高精度 **MiniMax-H3**（BF16 主模型 + INT8 Qwen3-VL + FP16 VAE）并串联 **SeedVR2 7B 视频扩散超分**，彻底解决默认模板发糊、五官乱闪、招牌乱码和 Safari 无法访问 ComfyUI 的问题。

> A ready-to-use Agent Skill & Colab Pro (A100 80GB) runbook for running high-precision **MiniMax-H3 (BF16 + INT8 Qwen3-VL + FP16 VAE)** with **SeedVR2 7B video diffusion upscaling** in ComfyUI—fixing the `0.4 MP` default-resolution trap, flickering eyes/logos, and Safari/Cloudflare tunnel issues.

---

## 效果对比（0.4MP 默认模板 vs 0.98MP + BF16/INT8 + SeedVR2 1080p）

![Before vs After Comparison](./assets/compare_04mp_vs_098mp.png)

## 完整工作流架构（保留原生立体声音轨）

![Workflow Architecture](./assets/workflow_architecture.png)

---

## 快速安装为 Agent Skill

### 方式一：Antigravity / Gemini Agent
```bash
mkdir -p ~/.gemini/config/skills/minimax-h3-colab
cp skills/minimax-h3-colab/SKILL.md ~/.gemini/config/skills/minimax-h3-colab/SKILL.md
```

### 方式二：Claude Code / Codex / 通用 Agent Skills 目录
```bash
mkdir -p ~/.claude/skills/minimax-h3-colab
cp skills/minimax-h3-colab/SKILL.md ~/.claude/skills/minimax-h3-colab/SKILL.md
```

装好后，下次你新开一个 Google Colab Pro A100 实例，直接对你的 AI Agent 说：
> **「帮我按 `minimax-h3-colab` 部署 MiniMax-H3 和 SeedVR2 1080p 工作流」**

Agent 就会自动按实测通过的 3 个 Cell、模型下载命令、Cloudflare 隧道防断连脚本、以及 `megapixels=0.98` + `temporal_overlap=3` + `mp4/h264` 黄金参数帮你一键配齐。

---

## 核心避坑速览

| 坑点 | 原因 | 本 Skill 内置解法 |
| :--- | :--- | :--- |
| **画面整体发糊、细节涂抹** | ComfyUI 模板默认 `megapixels = 0.4`（~640×640） | 强制改为 **`megapixels = 0.98`**（16:9 原生 768p `1344×736`），`multiple` 保持 `32` |
| **远景眼睛乱闪、招牌变乱码** | 传统逐帧 GAN 超分（RealESRGAN）不懂语义也不保帧间连贯 | 改用 **SeedVR2 7B Sharp** 视频扩散超分（`resolution=1080`、`temporal_overlap=3`、`batch_size=33`） |
| **Safari 进不去 ComfyUI / 502** | Safari 拦截 Colab 内置端口转发 Cookie；`cloudflared` 管道阻塞 | 日志重定向到 `/content/cloudflared.log` 轮询 + `--enable-cors-header "*"` |
| **跑完提示 `Video failed to load`** | Safari 不兼容默认 `webm/vp9` 封装 | `Save Video` 强制设为 **`format=mp4`** + **`codec=h264`** |
| **关了 Turbo 仍报错缺 LoRA** | ComfyUI 会校验下拉框里的 LoRA 文件 | 自动下载 1.96GB `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` |

---

## 文件结构

- [`SKILL.md`](./SKILL.md) / [`skills/minimax-h3-colab/SKILL.md`](./skills/minimax-h3-colab/SKILL.md) — Agent Skill 主文件（可直接导入 AI Agent）
- [`docs/colab-guide.md`](./docs/colab-guide.md) — 完整中文部署指南、一键 Colab Cell 代码与排错手册
- [`assets/`](./assets/) — 实测对比图与 ComfyUI 工作流节点架构图

---

## 硬件要求

- **Google Colab Pro**：`NVIDIA A100 80GB` + `高 RAM（High-RAM）`
- 全套高精度权重约占 **75–85 GB** 磁盘（A100 默认磁盘约 235 GB，空间充裕）

如果对你有帮助，欢迎点个 **Star ⭐**！
