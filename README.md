# Styx Upscaler – FSR 4 / DLSS / XeSS for Styx: Master of Shadows

Real temporal upscaling and anti-aliasing for *Styx: Master of Shadows* (2014, Unreal Engine 3, 64-bit)
in its DirectX 11 mode: **FSR 4** (RX 9000), **FSR 3.1**, **XeSS** or **DLSS** through
[OptiScaler](https://github.com/optiscaler/OptiScaler).

The game has no motion vectors and no jitter, so this ReShade add-on builds them:

- Halton(2,3) sub-pixel jitter injected into the main-view `ViewProjectionMatrix`
- Per-pixel motion vectors for the camera, GPU-skinned characters and moving rigid meshes
- Upscaler call through the NVIDIA NGX API, which OptiScaler maps to FSR / XeSS / DLSS
- The upscaled image is fed through an equivalent of the game's gamma pass, HUD stays native
- Fix for the invisible menus of the DX11 mode (Scaleform binds RTV/DSV pairs of different size)
- Fix for the black cutscenes of the DX11 mode: the game draws its Bink movies without an input layout, which
  D3D11 drops; the add-on draws the decoded Y / Cr / Cb planes itself with the game's conversion constants
- Input-layout cache against camera-turn stutter
- Low CPU overhead on the game's single rendering thread (no locks or lookups on ordinary draw calls)
- AMD Anti-Lag 2 (DX11 SDK) with a `SetMaximumFrameLatency` fallback on other GPUs
- RCAS sharpening (AMD FidelityFX FSR 1 math) in the final pass on the gamma-corrected image, live on/off and
  strength 0..2 in the menu (1 = full RCAS, above that extra sharpening with a contrast-limited overshoot)
- Live quality presets (writes the engine's `GSystemSettings.ScreenPercentage`) and a settings menu in the
  ReShade overlay (Dear ImGui)

Player downloads (bundled with ReShade and OptiScaler) are under
[Releases](https://github.com/MasterBerkay/styx-upscaler/releases) and on [Nexus Mods](https://www.nexusmods.com/styxmasterofshadows/mods/9). Companion mod:
[Styx Engine Fix](https://www.nexusmods.com/styxmasterofshadows/mods/10) ([source](https://github.com/MasterBerkay/styx-engine-fix)) – high FPS without flying ragdolls.
Sister project for *Styx: Shards of Darkness*: [Styx 2 Upscaler](https://www.nexusmods.com/styxshardsofdarkness/mods/31) ([source](https://github.com/MasterBerkay/styx2-upscaler)).

## How it works

The add-on uses ReShade 6.x API events on the immediate context:

1. **Constant-buffer shadowing** – UE3 fills its constant buffers with `UpdateSubresource`. The add-on keeps
   a copy of the bytes it needs: `VSOffsetConstants` (`ViewProjectionMatrix`, `PreViewTranslation`),
   `$Globals` (`LocalToWorld`, `MeshOrigin`, `MeshExtension`) and `VSBoneConstants` (75 bones × 3 rows).
   Offsets come from reflecting every vertex shader once (cached by the DXBC checksum).
2. **Jitter** – before main-view base-pass draws, `VSOffsetConstants` is re-uploaded with the jittered
   matrix (row-vector convention: `clip.xy += jitter * clip.w`).
3. **Object velocity** – before each skinned or moved rigid draw of the main view the mesh is drawn again
   with the game's input layout into an RGBA32F target (own D32 depth), using the previous frame's bones /
   transform. The vertex shader must declare `POSITION, TANGENT, NORMAL, BLENDINDICES, BLENDWEIGHT` in that
   order, because the layout is matched by register. Rigid meshes are matched to the nearest instance of
   the same geometry in the previous frame.
4. **Depth** – UE3 clears the scene depth mid-frame (before the foreground pass), so it is copied right
   before that clear. MSAA must be off.
5. **Motion vectors** – a compute shader reprojects depth with the current / previous unjittered matrices
   (near plane 10, infinite far) and takes the object velocity where its depth matches the scene.
6. **Latency** – AMD Anti-Lag 2 `Update()` at every present of the swapchain device (helper devices
   created by the game / OptiScaler are ignored); without it, `IDXGIDevice1::SetMaximumFrameLatency`.
7. **Quality presets** – `ScreenPercentage` sits at a fixed `.data` address of the Steam build (sanity-checked);
   the engine reads it every frame, so writing it changes the render resolution live.
8. **Upscale** – right before the final `SceneColorTexture` → back buffer pass: NGX evaluate (OptiScaler),
   then a replacement pass `pow(saturate(lerp(scene * ColorScale, Overlay.rgb, Overlay.a)), InverseGamma)`.

## Building

Visual Studio 2022 or later with the C++ tools (x64), then `build.bat` → `bin\StyxUpscaler.addon64`.

Put the dependencies in `third_party\` (not part of this repository):

| Path | From |
|---|---|
| `third_party\reshade\include` | `include` folder of [ReShade 6.8.0](https://github.com/crosire/reshade) (BSD-3) |
| `third_party\ngx\include` | `include` folder of the [NVIDIA DLSS SDK](https://github.com/NVIDIA/DLSS) |

Only the NGX headers are needed: `src/ngx_direct.inl` calls the NGX functions that OptiScaler exports, so NVIDIA's static
loader (`nvsdk_ngx_s.lib`) is not linked.

The NGX SDK is licensed by NVIDIA under the NVIDIA RTX SDKs License, which you accept by downloading it.

## Installing a build

Next to `Binaries\Win64\StyxGame.exe`: ReShade 6.x **with add-on support** as `dxgi.dll`, OptiScaler as
**`nvngx.dll`** with `Dx11Upscaler=fsr31_12` (or `xess_12` / `dlss`), `Dxgi=false` and `OverrideNvapiDll=false` in
`OptiScaler.ini`, the FidelityFX / XeSS DLLs and `D3D12_Optiscaler\` from the OptiScaler release, `StyxUpscaler.addon64`
and `dist\StyxUpscaler.ini`. Set `MaxMultiSamples=1` in `StyxSystemSettings.ini`.
Turn off Motion Blur, Depth of Field and Distortion in the game's options: with the default settings the final pass is
not recognised and the upscaler does not start.

The add-on loads `nvngx.dll` itself when the swapchain exists. As a proxy DLL (`winmm.dll`, up to v1.4.0) OptiScaler raises
the requested feature level from 11_0 to 11_1; under Proton the game's DX11 check then fails and it starts in DX9. Delete
an old `winmm.dll` when updating.

## Steam launch options

Library → right-click the game → Properties → General → Launch Options.

| System | Launch options |
|---|---|
| Windows | `-dx11` |
| Linux (Proton), with or without Styx Engine Fix | `PROTON_FSR4_UPGRADE=1 WINEDLLOVERRIDES="dxgi,nvngx,dinput8=n,b" %command% -dx11` |

- `WINEDLLOVERRIDES` lets Proton load the mod's DLLs from the game folder.
- `PROTON_FSR4_UPGRADE=1` is for FSR 4 on Radeon RX 9000 and needs a Proton build that supports it (proton-cachyos,
  GE-Proton). Leave it out on other GPUs.
- `PROTON_ENABLE_WAYLAND=1` in front is optional: a native Wayland window.

Tested with proton-cachyos 11.0 on an RX 9070 XT. AMD Anti-Lag 2 is not available under Proton; the frame queue limit is
used instead.

## Settings

Settings (`StyxUpscaler.ini`): `[Upscaler] Enabled`, `ToggleKey` (with Ctrl+Shift, default Home), `QualityKey` (default PageUp),
`[Latency] AntiLag2`, `MaxFrameLatency`, `[Debug] DeveloperMode` (debug views, bypass, benchmark, statistics).

## License

MIT (see `LICENSE`) for the code in this repository. `src/ffx_antilag2_dx11.h` is the AMD Anti-Lag 2 SDK
(MIT, © Advanced Micro Devices, see `src/ffx_antilag2_LICENSE.txt`); `src/imgui/` holds the Dear ImGui 1.92.5
(docking) headers (MIT, © Omar Cornut, see `src/imgui/LICENSE.txt`). Builds use the headers of the NVIDIA NGX SDK,
which stay under NVIDIA's license. Styx: Master of Shadows is © Cyanide / Focus Entertainment; no game
files are included. Not affiliated with Cyanide, Focus Entertainment, AMD, NVIDIA or Intel.
