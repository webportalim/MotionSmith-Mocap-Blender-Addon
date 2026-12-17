<div align="center">

# MotionSmith Mocap — Free AI Video Mocap & Live Link Add-on for Blender 5.2

![MotionSmith Mocap — Free Blender 5.2 Extension](assets/cover.webp)

**Free, open-source (`GPL-3.0-or-later`) markerless motion capture and real-time camera Live Link extension for Blender 5.2 LTS (Windows x64).**

Turn recorded videos into smooth SOMA77 character animations with **6 offline AI models** — or stream live body & finger motion directly onto your Blender rig using **PEAR Live Link** (PC Webcam, Android IP Camera, or RGB MoCap Desktop Stream). Works **100% standalone**, and integrates seamlessly with **[MotionSmith Animate](https://www.motionsmithai.com/p/motionsmith-animate.html)**.

[**Product Page**](https://www.motionsmithai.com/p/motionsmith-mocap.html) · [**Download Free (v0.0.3 ZIP)**](releases/motionsmith_mocap-0.0.3-windows_x64.zip) · [**Hugging Face Hub**](https://huggingface.co/Serqan/MotionSmith-Mocap-Blender-Addon) · [**MotionSmith Animate**](https://www.motionsmithai.com/p/motionsmith-animate.html) · [**MotionSmith Store**](https://www.motionsmithai.com/p/motionsmith-store.html)

</div>

---

## Why MotionSmith Mocap?

- **100% Free & Standalone (`GPL-3.0-or-later`):** No subscription, no cloud uploads, no tracking suit required. Runs locally on your NVIDIA CUDA GPU.
- **6 Offline Video Mocap AI Models:**
  - **GEM-X** *(Recommended Default — Direct Download, No API Key)*: Native SOMA77 world-space capture with configurable SO(3) motion smoothing (`Off / Weak / Normal / Strong`).
  - **5 Optional Models:** **FlowHMR** (camera sampling & optional HaMeR hands), **ExMR**, **GVHMR**, **PromptHMR**, and multi-camera **MAMMA** — including **Find People** multi-person selection for ExMR, FlowHMR, and GVHMR.
- **Real-Time PEAR Live Link:**
  - Stream live performance from a **PC Webcam**, **Android IP Camera** (`HTTP`/`RTSP`), or external **RGB MoCap Desktop Stream** (`127.0.0.1:49168`).
  - Includes live **Smoothing**, **Re-Level Upright**, **Track Fingers** (3-DOF anatomical palm calibration & A-pose arm swing alignment), **ARKit 52 shape keys**, and **Record Take** into native Blender 5.2 slotted Actions.
- **Built-in Cleanup & Retargeting:**
  - Automatic **pulldown duplicate-frame resampling** (SO(3) SLERP for 23.976 / 24 / 25 fps input videos to eliminate 6 Hz stutter).
  - **Motion Correction** (`Foot Lock`, `Hand Lock`, `Auto Floor`, `Weak / Normal / Strong` presets).
  - Standalone retargeting onto **Mixamo** and **Rigify** (or automatic **MotionSmith Animate** extended profile retargeting + one-click sidebar switching when Animate is installed).

---

## Download (Free — v0.0.3)

| Package | Size | License | SHA-256 |
| --- | --- | --- | --- |
| [**motionsmith_mocap-0.0.3-windows_x64.zip**](releases/motionsmith_mocap-0.0.3-windows_x64.zip) | 106 KB (22 files) | `GPL-3.0-or-later` | `c373dce29330be138e28ce7049e420a580e7acf9d2211963ae32f241df5e2a60` |

Also mirrored on Hugging Face:
- [Serqan/MotionSmith-Mocap-Blender-Addon](https://huggingface.co/Serqan/MotionSmith-Mocap-Blender-Addon)
- [Serqan/MotionSmith-Mocap-Runtime](https://huggingface.co/Serqan/MotionSmith-Mocap-Runtime)

---

## Requirements

- **Blender:** 5.2 LTS (Windows x64)
- **GPU:** NVIDIA CUDA GPU (required for offline AI video mocap and PEAR Live Link inference)
- **External Runtime:** Shared with [MotionSmith Pro V2](https://www.motionsmithai.com/p/motionsmith-pro-v2.html) — no Python packages or heavy AI models are ever installed inside Blender.

---

## Installation (3 Steps)

1. **Install the Blender Extension:**
   Download `motionsmith_mocap-0.0.3-windows_x64.zip`, open Blender 5.2 LTS, and go to **Edit → Preferences → Get Extensions → ▾ → Install from Disk…**.
2. **Place the External Mocap Runtime:**
   Download the runtime via our official guide ([Download Mocap Runtime ↗](https://www.motionsmithai.com/p/motionsmith-docs-v2.html#mocap)) into the default root folder (or pick any custom folder in **Preferences → Mocap Models → Mocap Root Directory**):
   ```text
   %LOCALAPPDATA%\MotionSmith\Mocap\
     ├── Video\   (GEM-X direct download + optional FlowHMR / ExMR / GVHMR / PromptHMR / MAMMA)
     └── Live\    (PEAR Live Link runtime & models)
   ```
3. **Prepare Models:**
   - **Video Mocap:** Click **Download** next to **GEM-X** in Preferences (no account or key required). For the 5 optional models, follow the [Optional Models Guide ↗](https://www.motionsmithai.com/p/motionsmith-v2-mocap-models-runtime.html#pipelines).
   - **Live Link:** Follow the [Live Link Setup Guide ↗](https://www.motionsmithai.com/p/motionsmith-v2-mocap-models-runtime.html#live-link) for PEAR assets and camera configuration.

---

## Explore the MotionSmith Ecosystem

Looking to go beyond motion capture with local text-to-motion, auto-rigging, or Unreal Engine Sequencer tools?

| Product | Platform | Description | Link |
| --- | --- | --- | --- |
| **MotionSmith Mocap** *(Free)* | Blender 5.2 | Offline 6-model Video Mocap + PEAR Live Link | [Product Page ↗](https://www.motionsmithai.com/p/motionsmith-mocap.html) |
| **MotionSmith Animate** | Blender 5.2 | Local text-to-motion (NVIDIA Kimodo), Quick Rig, retargeting, Motion Library & Non-Humanoid support | [Product Page ↗](https://www.motionsmithai.com/p/motionsmith-animate.html) · [Docs ↗](https://www.motionsmithai.com/p/motionsmith-animate-docs.html) · [Install ↗](https://www.motionsmithai.com/p/motionsmith-animate-install.html) |
| **MotionSmith Pro V2** | Unreal Engine 5.8 | Sequencer-native AI animation, Gameplay Motion & Control Rig | [Product Page ↗](https://www.motionsmithai.com/p/motionsmith-pro-v2.html) · [V2 Docs ↗](https://www.motionsmithai.com/p/motionsmith-docs-v2.html) |
| **MotionSmith Store** | Blender · Unreal · Desktop | Full MotionSmith AI tool catalog | [Visit Store ↗](https://www.motionsmithai.com/p/motionsmith-store.html) |
| **Support & Docs** | All Products | Setup help, troubleshooting & contact | [Support ↗](https://www.motionsmithai.com/p/support.html) |

---

## License

- The Blender extension source in `addon/motionsmith_mocap/` and `releases/motionsmith_mocap-0.0.3-windows_x64.zip` is licensed under **GPL-3.0-or-later** (see [LICENSE](LICENSE)).
- External runtimes and third-party AI model weights are not bundled in this repository and remain subject to their respective upstream licenses.
