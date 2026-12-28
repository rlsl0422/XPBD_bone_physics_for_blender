**English** | [한국어](README_KO.md)

# XPBD Bone Physics & MMD Tools Lite (Beta)

[![Blender](https://img.shields.io/badge/Blender-4.2%2B%20%7C%205.3-orange?logo=blender&logoColor=white)](https://www.blender.org/)
[![License](https://img.shields.io/badge/License-GPL--3.0--or--later-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Release-v1.4.0--beta.5-green.svg)](https://github.com/rlsl0422/XPBD_bone_physics_for_blender/releases)

> [!NOTE]
> This is an early **Beta** release (`xpbd_bone_physics v1.4.0-beta.3` / `mmd_tools_lite v0.1.0-beta.4`). Bug reports and feedback are welcome on **[Issues](https://github.com/rlsl0422/XPBD_bone_physics_for_blender/issues)**!

Two companion Blender extensions designed to work seamlessly together:

- **`XPBD Bone Physics`** (`v1.4.0-beta.3`) — High-performance C++17 SIMD (`AVX-512` / `AVX2` / `SSE4.2` / `Scalar`) XPBD bone physics & collision solver for hair, skirts, ribbons, ties, and accessories, with 3D gizmos, interactive soft grab, and keyframe baking. **Prebuilt Windows x64 DLL included.**
- **`MMD Tools Lite`** (`v0.1.0-beta.4`) — Fast PMX/PMD importer with offline JP→EN translation, material merge/atlas optimization, Blender 5.3 Anime Lighting NPR shader (with EEVEE Toon fallback on 4.2–5.2), automated Rigify + Face Control Rig, and one-click XPBD Bone Physics setup & optimizer.

---

## What's New in Beta 5

- **MMD Tools Lite `v0.1.0-beta.4`**
  - Fixed PMX/PMD import bug where valid deforming bones lacking an explicit `displayConnection` (`-1` or `(0, 0, 0)`) — such as wrists, distal fingertips, terminal skirt bones, toes, and twist bones — kept a fake sky-pointing `+Z` tail. Added topological parent-before-child tail inference using fixed rotation axes (`mb.axis`), valid non-IK/finger-root children, parent-segment continuation (with floor flattening for toes), and weighted mesh 95th-percentile extent projection.
  - Guarded PMX `localCoordinate` roll alignment against collinear axes (`|dot| >= 0.95`), added `mmd_has_explicit_tail`, and tightened `mmd_is_tip` so weighted terminal bones are never misclassified as dummy tip markers.
  - Added defensive Rigify hand and distal fingertip tail direction guards so fingertips bend smoothly without sky-pointing kinks.

---

## What's New in Beta 4

- **MMD Tools Lite `v0.1.0-beta.3`**
  - Fixed Rigify rest-pose cross-eye/walleye deviation (`0.000°` error between Edit Mode and Pose Mode) by aligning `CTRL_Eye.L/R` along each eye bone's exact rest ray and decoupling `CTRL_Eye.L/R` from `CTRL_Eyes` pupil scaling (`COPY_LOCATION` under `MCH-Eyes_Parent`).
  - Fixed inverted 180° Rigify finger bend/curl roll using geometric palm-inward normals (including natural thumb curl across the palm) and added automatic classification for 0-indexed, 1-indexed, and 4-bone metacarpal finger chains (`DEF-palm.01..04`).
  - Added **`Finger Quick-Fix`** tools in the `MMD Lite` N-panel: live `Test Curl` / `Reset`, 1-click curl roll adjustments (`Flip 180°`, `Auto Palm`, `±90°`, `±15°`), `Inward / Outward` phalanx shift with lossless PMX chain weight restoration (plus geometric fallback), and `Edit Joints` → `Sync Joints` with `Mirror L↔R` and optional mesh re-weighting.

---

## What's New in Beta 3

- **XPBD Bone Physics `v1.4.0-beta.3`**
  - Extended `Pose Stiffness` range to `[0.0, 10.0]` while preserving the exact Beta 2 linearized `[0.0, 1.0]` baseline.
  - Added smooth **Root-Anchor Overdrive** (`(root_kin, body)` global PoseDrive for effective stiffness `> 1.0`) and removed the `1.0` curve-product clamp so long chains, heavy accessories, and curved skirt/hair setups can achieve firm pose retention without breaking collisions or animations.

---

## What's New in Beta 2

- **XPBD Bone Physics `v1.4.0-beta.2`**
  - Perceptually linearized `Pose Stiffness` (`0..1`) mapping eliminating the `0.0–0.1` jump while preserving preset behavior.
  - Curve Editor (`Size`, `Mass`, `Stiffness` profiles) clamped strictly to `[0.0, 1.0]` with `AUTO_CLAMPED` handles so curves never escape the curve window.
  - Theme-harmonious color accents, headers, and nested sub-menu card separation between `Chain Groups & Shapes`, `Body & Scene Colliders`, `Solver`, and `Bake`.
- **MMD Tools Lite `v0.1.0-beta.2`**
  - Fixed Rigify `root` double-rotation/translation on `CTRL_Eyes` and `CTRL_FaceBoard_Root` via unparented `MCH` parent-switch bones (`ARMATURE` constraint) with clean `follow_head` blending.
  - Added automatic runtime compatibility for `XPBD Bone Physics v1.4.0-beta.2`'s linearized `pose_stiffness` scale.

---

## Requirements

- **Blender 4.2+** (**Blender 5.3+** recommended for the Anime Lighting NPR shader; Blender 4.2–5.2 automatically falls back to EEVEE Toon).
- **Windows 10/11 (x64)**: Works out of the box using the bundled `xpbd_bone_capi.dll`.  
  *(Requires the standard Microsoft Visual C++ 2015–2022 x64 Redistributable if not already installed.)*
- **Linux / macOS**: Build the native library from `native/xpbd_core/` (see below).

---

## Repository Structure

```text
├── releases/                 # Ready-to-install Blender extension ZIP packages
│   ├── xpbd_bone_physics-1.4.0-beta.3-windows_x64.zip
│   └── mmd_tools_lite-0.1.0-beta.4.zip
├── addons/                   # Unpacked add-on sources (Windows x64 DLL included)
│   ├── xpbd_bone_physics/
│   └── mmd_tools_lite/
├── native/
│   └── xpbd_core/            # C++17 SIMD solver source & CMakeLists.txt
├── LICENSE                   # GNU GPL v3.0
└── NOTICE.md                 # Third-party attribution & credits
```

---

## Installation (Blender 4.2+ / 5.x)

1. Download both ZIP files from **[GitHub Releases](https://github.com/rlsl0422/XPBD_bone_physics_for_blender/releases)** (or [`releases/`](releases/) in this repo):
   - `xpbd_bone_physics-1.4.0-beta.3-windows_x64.zip`
   - `mmd_tools_lite-0.1.0-beta.4.zip`
2. In Blender, go to **`Edit > Preferences > Get Extensions`**.
3. Click the **`⌄`** dropdown menu in the top-right corner and choose **`Install from Disk...`** (or simply drag and drop each `.zip` file into the Blender window).
4. Install **`XPBD Bone Physics` first**, then **`MMD Tools Lite`**, so the XPBD bridge activates immediately.
5. Make sure both extensions are enabled. *(Rigify is automatically enabled when converting MMD models.)*

---

## Quick Usage

### 1. MMD Model Workflow (`MMD Lite` N-Panel tab)

1. Press **`N`** in the 3D Viewport and open the **`MMD Lite`** tab *(or use `File > Import > MMD Model Lite (.pmx/.pmd)`)*.
2. Keep the default pipeline toggles checked:
   - `Translate JP → EN`
   - `Convert to Rigify`
   - `Build Face Control Rig`
   - `Setup XPBD Bone Physics`
3. Click **`Import MMD Model Lite`** and select a `.pmx` or `.pmd` file.
4. *(Optional)* In **Materials & Shaders**, adjust `Material Merge` (`By Texture` / `Texture Atlas`) or `Shader Preset` (`Anime Lighting 5.3` / `EEVEE Toon` / `Principled`), then click **`Optimize Mats`** or **`Convert / Apply`**.
5. *(Optional)* Under **XPBD Bone Physics Bridge**, click **`Optimize Physics & Colliders`** to automatically refine collider clearance and joint limits.

### 2. XPBD Bone Physics Workflow (`XPBD Physics` N-Panel tab)

1. Select your Armature in the 3D Viewport and open the **`XPBD Physics`** tab.
2. For non-MMD armatures, click **`1-Click Auto Setup`** *(or **`Manual Init`** to assign chains manually)*.
3. Toggle **`Sim: ON`** (in the panel or the 3D Viewport header quick controls) and press **`Space`** to play or move/pose bones in Pose Mode.
4. Useful tools:
   - **`Grab 3D`**: Interactively pull hair/skirts/ties directly in the viewport.
   - **`Chain Groups & Shapes`** / **`Body & Scene Colliders`**: Tune collision shapes, layers, and parameters with 3D gizmos.
   - **`Keyframe Bake → Bake Keyframes`**: Bake the simulation to Layered Actions / keyframes.
   - **Experimental Cloth Mesh Solver**: Toggle in `Edit > Preferences > Add-ons > XPBD Bone Physics > Cloth Mesh Solver (Experimental)`.

---

## Building Native C++ Library from Source (Optional)

Windows users do **not** need to build anything—the prebuilt `xpbd_bone_capi.dll` is already included.  
For **Linux / macOS** or developers modifying the C++ solver:

```bash
cmake -S native/xpbd_core -B build_xpbd -DCMAKE_BUILD_TYPE=Release
cmake --build build_xpbd --config Release
```

Run the standalone C++ test suite & SIMD benchmark:

```bash
./build_xpbd/xpbd_tests   # Linux / macOS
# build_xpbd\xpbd_tests.exe  (Windows)
```

Place the built library (`libxpbd_bone_capi.so`, `libxpbd_bone_capi.dylib`, or `xpbd_bone_capi.dll`) inside `addons/xpbd_bone_physics/lib/<platform>/` (`linux_x64`, `macos_arm64`, `macos_x64`, or `windows_x64`), or point to it via **`Custom xpbd_bone_capi Path`** in the add-on Preferences.

---

## Known Beta Limitations

- Prebuilt binary is currently provided for **Windows x64** only (Linux/macOS require a local CMake build).
- The **Anime Lighting 5.3** NPR shader requires Blender 5.3+ Material Lighting nodes; older versions (4.2–5.2) automatically fall back to **EEVEE Toon**.
- The **Cloth Mesh Solver** is still experimental and disabled by default in Preferences.

---

## Credits, Attribution & License

Both add-ons and the native C++17 core are licensed under the **GNU General Public License v3.0 or later (GPL-3.0-or-later)**. See [`LICENSE`](LICENSE).

**MMD Tools Lite** is an independent project inspired by and referencing **[MMD Tools (`blender_mmd_tools`)](https://github.com/MMD-Blender/blender_mmd_tools)** (GPL-3.0-or-later) for PMX/PMD format conventions, JP→EN naming conventions, rigid-body/joint coordinate conversion, and legacy shader node detection.

Full upstream copyright and contributor credits (sugiany, powroupi, UuuNyaa, rintrint, and the MMD & Blender Team) are listed in [`NOTICE.md`](NOTICE.md).
