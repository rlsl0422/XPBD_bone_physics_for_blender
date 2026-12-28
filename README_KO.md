[English](README.md) | **한국어**

# XPBD Bone Physics & MMD Tools Lite (Beta)

[![Blender](https://img.shields.io/badge/Blender-4.2%2B%20%7C%205.3-orange?logo=blender&logoColor=white)](https://www.blender.org/)
[![License](https://img.shields.io/badge/License-GPL--3.0--or--later-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Release-v1.4.0--beta.5-green.svg)](https://github.com/rlsl0422/XPBD_bone_physics_for_blender/releases)

> [!NOTE]
> 본 배포본은 초기 **베타(Beta)** 버전입니다 (`xpbd_bone_physics v1.4.0-beta.3` / `mmd_tools_lite v0.1.0-beta.4`). 버그 제보 및 피드백은 **[Issues](https://github.com/rlsl0422/XPBD_bone_physics_for_blender/issues)** 에 남겨주세요!

함께 연동되도록 설계된 두 개의 Blender 익스텐션입니다:

- **`XPBD Bone Physics`** (`v1.4.0-beta.3`) — 머리카락, 치마, 리본, 넥타이, 액세서리 등을 위한 고성능 C++17 SIMD (`AVX-512` / `AVX2` / `SSE4.2` / `Scalar`) XPBD 본 물리 및 충돌 솔버입니다. 3D 기즈모, 인터랙티브 그랩, 키프레임 베이크를 지원합니다. **Windows x64 사전 빌드 DLL 포함.**
- **`MMD Tools Lite`** (`v0.1.0-beta.4`) — 오프라인 일본어→영어 번역, 머티리얼 병합/아틀라스 최적화, Blender 5.3 Anime Lighting NPR 셰이더(4.2–5.2에서는 EEVEE Toon 자동 폴백), 자동 Rigify 및 페이스 컨트롤 리그 생성, 원클릭 XPBD 물리 셋업·최적화를 지원하는 경량 PMX/PMD 임포터입니다.

---

## Beta 5 주요 변경 사항

- **MMD Tools Lite `v0.1.0-beta.4`**
  - 명시적 `displayConnection`이 없는(`-1` 또는 `(0, 0, 0)`) 유효 본(손목, 말단 손가락/엄지, 치마 끝, 발가락, 트위스트 본 등)의 tail이 하늘(`+Z`)을 향한 채 임포트되던 버그를 수정했습니다. 부모→자식 위상 순서로 고정 회전축(`mb.axis`), 유효 자식 본(손가락 루트/체인), 부모 세그먼트 연장(발가락 수평 투영) 및 가중치 정점 95퍼센타일 투영 길이를 사용해 정확한 tail을 추론합니다.
  - PMX `localCoordinate` 롤 정렬 시 본 축과 평행한 축(`|dot| >= 0.95`)을 건너뛰도록 가드를 추가하고, `mmd_has_explicit_tail` 속성 추가 및 `mmd_is_tip` 판별을 무가중치/팁 마커 본으로 정확히 제한했습니다.
  - Rigify 변환 시 손목 및 말단 손가락 tail이 위로 꺾이지 않도록 방향 검증·메쉬 투영 방어 가드를 추가했습니다.

---

## Beta 4 주요 변경 사항

- **MMD Tools Lite `v0.1.0-beta.3`**
  - `CTRL_Eye.L/R`을 각 눈 본의 정확한 휴식 시선 레이에 정렬하고 `MCH-Eyes_Parent` 하위 `COPY_LOCATION`으로 `CTRL_Eyes` 동공 스케일링과 분리하여, Rigify 적용 시 Rest/Pose 모드 간 눈 사시(사팔뜨기) 오차를 `0.000°`로 수정했습니다.
  - 기하학적 손바닥 안쪽 법선을 적용해 180° 반전되던 Rigify 손가락 굽힘 방향(엄지 손바닥 안쪽 굽힘 포함)을 수정하고, 0-인덱스·1-인덱스·중수골 포함 4본 손가락 체인(`DEF-palm.01..04`) 자동 분류를 추가했습니다.
  - `MMD Lite` N-패널에 **`Finger Quick-Fix`** 도구를 추가했습니다: 실시간 `Test Curl` / `Reset`, 1클릭 굽힘 방향 롤 조정(`Flip 180°`, `Auto Palm`, `±90°`, `±15°`), 무손실 PMX 체인 웨이트 복원(및 기하학적 폴백)을 지원하는 `Inward / Outward` 마디 시프트, `Mirror L↔R` 및 리웨이트를 지원하는 `Edit Joints` → `Sync Joints`.

---

## Beta 3 주요 변경 사항

- **XPBD Bone Physics `v1.4.0-beta.3`**
  - Beta 2의 선형화된 `[0.0, 1.0]` 기준 동작을 그대로 유지하면서 `Pose Stiffness` 슬라이더 범위를 `[0.0, 10.0]`으로 확장했습니다.
  - 유효 강성이 `1.0`을 초과할 때 동작하는 부드러운 **루트 앵커 오버드라이브**(`(root_kin, body)` 글로벌 PoseDrive)를 추가하고 커브 곱의 `1.0` 상한 클램프를 해제하여, 긴 체인·무거운 액세서리·커브가 적용된 치마/머리카락에서도 충돌이나 애니메이션을 깨뜨리지 않고 단단한 강성을 표현할 수 있습니다.

---

## Beta 2 주요 변경 사항

- **XPBD Bone Physics `v1.4.0-beta.2`**
  - `Pose Stiffness` (`0..1`) 매핑을 체감 선형화하여 `0.0–0.1` 구간의 급격한 변화를 제거하고 기존 프리셋 물리 거동을 보존했습니다.
  - 커브 에디터(`Size`, `Mass`, `Stiffness` 프로파일)를 `[0.0, 1.0]` 범위로 고정하고 `AUTO_CLAMPED` 핸들을 적용해 커브가 창 밖으로 벗어나지 않도록 수정했습니다.
  - Blender 테마에 자연스럽게 어우러지는 컬러 액센트와 카드·헤어라인 구분을 도입해 `Chain Groups & Shapes`, `Body & Scene Colliders`, `Solver`, `Bake` 및 내부 하위 메뉴를 명확히 구분했습니다.
- **MMD Tools Lite `v0.1.0-beta.2`**
  - Rigify `root` 본 회전·이동 시 `CTRL_Eyes` 및 `CTRL_FaceBoard_Root`가 이중 변환되던 문제를 무부모 `MCH` 본 + `ARMATURE` 컨스트레인트(`follow_head` 블렌딩)로 수정했습니다.
  - `XPBD Bone Physics v1.4.0-beta.2`의 선형화된 `pose_stiffness` 스케일을 런타임에 자동 호환 변환하도록 지원했습니다.

---

## 요구 사항

- **Blender 4.2+** (**Blender 5.3+** 권장: Anime Lighting NPR 셰이더 사용. Blender 4.2–5.2에서는 EEVEE Toon으로 자동 폴백됩니다.)
- **Windows 10/11 (x64)**: 동봉된 `xpbd_bone_capi.dll` 덕분에 별도 빌드 없이 바로 사용할 수 있습니다.  
  *(표준 Microsoft Visual C++ 2015–2022 x64 재배포 가능 패키지가 필요합니다.)*
- **Linux / macOS**: `native/xpbd_core/` 소스를 CMake로 빌드하여 사용할 수 있습니다.

---

## 폴더 구조

```text
├── releases/                 # Blender에 바로 설치 가능한 ZIP 패키지
│   ├── xpbd_bone_physics-1.4.0-beta.3-windows_x64.zip
│   └── mmd_tools_lite-0.1.0-beta.4.zip
├── addons/                   # 애드온 원본 폴더 (Windows x64 DLL 포함)
│   ├── xpbd_bone_physics/
│   └── mmd_tools_lite/
├── native/
│   └── xpbd_core/            # C++17 SIMD 솔버 소스 코드 및 CMakeLists.txt
├── LICENSE                   # GNU GPL v3.0
└── NOTICE.md                 # 서드파티 저작권 및 출처 표기
```

---

## 설치 방법 (Blender 4.2+ / 5.x)

1. **[GitHub Releases](https://github.com/rlsl0422/XPBD_bone_physics_for_blender/releases)** 페이지(또는 저장소의 [`releases/`](releases/) 폴더)에서 아래 두 ZIP 파일을 다운로드합니다:
   - `xpbd_bone_physics-1.4.0-beta.3-windows_x64.zip`
   - `mmd_tools_lite-0.1.0-beta.4.zip`
2. Blender에서 **`Edit > Preferences > Get Extensions`** 로 이동합니다.
3. 우측 상단 **`⌄`** 메뉴에서 **`Install from Disk...`** 를 선택하거나, 각 `.zip` 파일을 Blender 창으로 드래그 앤 드롭합니다.
4. XPBD 연동이 즉시 활성화되도록 **`XPBD Bone Physics`를 먼저 설치**한 뒤 **`MMD Tools Lite`** 를 설치하세요.
5. 두 익스텐션 모두 활성화되어 있는지 확인합니다. *(MMD 모델 변환 시 Rigify는 자동으로 활성화됩니다.)*

---

## 간단한 사용법

### 1. MMD 모델 워크플로우 (3D 뷰포트 `N` 패널 → `MMD Lite` 탭)

1. 3D 뷰포트에서 **`N`** 키를 눌러 **`MMD Lite`** 탭을 엽니다 *(또는 `File > Import > MMD Model Lite (.pmx/.pmd)`)*.
2. 기본 파이프라인 옵션을 유지합니다:
   - `Translate JP → EN`
   - `Convert to Rigify`
   - `Build Face Control Rig`
   - `Setup XPBD Bone Physics`
3. **`Import MMD Model Lite`** 를 클릭하고 `.pmx` 또는 `.pmd` 파일을 선택합니다.
4. *(선택)* **Materials & Shaders**에서 `Material Merge`(`By Texture` / `Texture Atlas`) 또는 `Shader Preset`(`Anime Lighting 5.3` / `EEVEE Toon` / `Principled`)을 조정한 뒤 **`Optimize Mats`** / **`Convert / Apply`** 를 실행합니다.
5. *(선택)* **XPBD Bone Physics Bridge**의 **`Optimize Physics & Colliders`** 를 눌러 콜라이더 간격과 조인트 각도 제한을 자동 최적화할 수 있습니다.

### 2. XPBD Bone Physics 워크플로우 (3D 뷰포트 `N` 패널 → `XPBD Physics` 탭)

1. Armature를 선택하고 **`XPBD Physics`** 탭을 엽니다.
2. 일반(비-MMD) Armature는 **`1-Click Auto Setup`** *(또는 수동 설정 시 **`Manual Init`**)* 을 클릭합니다.
3. **`Sim: ON`** (패널 또는 3D 뷰포트 상단 헤더 퀵 컨트롤)을 켜고 **`Space`** 로 재생하거나 Pose Mode에서 본을 움직여 보세요.
4. 주요 기능:
   - **`Grab 3D`**: 뷰포트에서 머리카락/치마/넥타이를 마우스로 직접 당겨 테스트.
   - **`Chain Groups & Shapes`** / **`Body & Scene Colliders`**: 3D 기즈모로 충돌체 크기·레이어·파라미터 조정.
   - **`Keyframe Bake → Bake Keyframes`**: 시뮬레이션 결과를 키프레임(Layered Action)으로 베이크.
   - **실험적 Cloth Mesh 솔버**: `Edit > Preferences > Add-ons > XPBD Bone Physics > Cloth Mesh Solver (Experimental)`에서 활성화할 수 있습니다.

---

## C++ 네이티브 라이브러리 직접 빌드 (선택 사항)

Windows 사용자는 사전 빌드된 `xpbd_bone_capi.dll`이 포함되어 있어 **빌드할 필요가 없습니다.**  
**Linux / macOS** 사용자 또는 C++ 코어를 직접 수정·빌드하려는 경우:

```bash
cmake -S native/xpbd_core -B build_xpbd -DCMAKE_BUILD_TYPE=Release
cmake --build build_xpbd --config Release
```

C++ 단위 테스트 및 SIMD 벤치마크 실행:

```bash
./build_xpbd/xpbd_tests   # Linux / macOS
# build_xpbd\xpbd_tests.exe  (Windows)
```

빌드된 라이브러리(`libxpbd_bone_capi.so`, `libxpbd_bone_capi.dylib`, `xpbd_bone_capi.dll`)를 `addons/xpbd_bone_physics/lib/<platform>/` (`linux_x64`, `macos_arm64`, `macos_x64`, `windows_x64`)에 넣거나, 애드온 환경설정의 **`Custom xpbd_bone_capi Path`** 에서 경로를 지정하세요.

---

## 알려진 베타 제한 사항

- 사전 빌드 바이너리는 현재 **Windows x64**만 제공됩니다 (Linux/macOS는 로컬 CMake 빌드 필요).
- **Anime Lighting 5.3** NPR 셰이더는 Blender 5.3+ Material Lighting 노드가 필요하며, 이전 버전(4.2–5.2)에서는 **EEVEE Toon**으로 자동 폴백됩니다.
- **Cloth Mesh 솔버**는 실험적 기능으로 환경설정에서 기본 비활성화되어 있습니다.

---

## 크레딧, 출처 표기 및 라이선스

두 애드온과 C++17 네이티브 코어는 **GNU General Public License v3.0 이상 (GPL-3.0-or-later)** 으로 배포됩니다. 전문은 [`LICENSE`](LICENSE)를 참고하세요.

**MMD Tools Lite**는 PMX/PMD 포맷 규칙, 일본어→영어 네이밍 관례, 리지드바디/조인트 좌표 변환식 및 레거시 셰이더 노드 감지를 위해 **[MMD Tools (`blender_mmd_tools`)](https://github.com/MMD-Blender/blender_mmd_tools)** (GPL-3.0-or-later)를 참고하여 독립적으로 개발된 프로젝트입니다.

원본 프로젝트의 저작권 및 기여자(sugiany, powroupi, UuuNyaa, rintrint, MMD & Blender Team) 상세 표기는 [`NOTICE.md`](NOTICE.md)에서 확인할 수 있습니다.
