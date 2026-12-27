# Third-Party Notices & Attribution

This repository contains two independent Blender extensions licensed under the **GNU General Public License v3.0 or later (GPL-3.0-or-later)**. See [`LICENSE`](LICENSE) for the full license text.

---

## 1. MMD Tools Lite (`addons/mmd_tools_lite`)

**MMD Tools Lite** is licensed under **GPL-3.0-or-later**.

It is an independent lightweight Blender add-on that was inspired by and references **[MMD Tools (`blender_mmd_tools`)](https://github.com/MMD-Blender/blender_mmd_tools)** (also licensed under GPL-3.0-or-later) for:

- PMX / PMD binary format conventions and data structures
- Japanese-to-English MMD bone and morph naming conventions
- MMD rigid-body and joint coordinate / rotation conversion formulas (matching Blender YXZ / XZY conventions)
- Compatibility detection for legacy `mmd_tools` shader nodes

### Upstream Copyright & Credits (`blender_mmd_tools`)

- Copyright (C) 2012–2015 **sugiany** (Original author)
- Copyright (C) 2014–2022 **powroupi** (Former maintainer)
- Copyright (C) 2021–2024 **UuuNyaa** (Former maintainer)
- Copyright (C) 2025 **MMD & Blender Team** / **rintrint** & Contributors  
  See <https://github.com/MMD-Blender/blender_mmd_tools/graphs/contributors>

### Disclaimer

MMD Tools Lite is an **independent project** and is **not** an official release of, endorsed by, or affiliated with `MMD-Blender/blender_mmd_tools`.

---

## 2. XPBD Bone Physics (`addons/xpbd_bone_physics` & `native/xpbd_core`)

**XPBD Bone Physics** (both the Blender Python extension and the native C++17 SIMD XPBD solver in `native/xpbd_core/`) is licensed under **GPL-3.0-or-later**.

### Prebuilt Binary Notice

For convenience on Windows x64, a prebuilt shared library (`xpbd_bone_capi.dll`) is bundled in:

- `addons/xpbd_bone_physics/lib/windows_x64/xpbd_bone_capi.dll`
- `releases/xpbd_bone_physics-1.4.0-beta.1-windows_x64.zip`

The complete corresponding C++17 source code and `CMakeLists.txt` build configuration are provided in `native/xpbd_core/`.
