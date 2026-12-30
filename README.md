# dotrs-gpu (v1.0.0)

`dotrs` を基盤とする、外部 `crates.io` 依存ゼロ・`#![no_std] + alloc`・Vulkan 1.3 動的ロード隔離型の汎用 GPGPU ＆ 2D/3D 描画基盤ライブラリです。

## 主な特徴

- **外部クレート依存ゼロ・`#![no_std] + alloc`**：`edition = "2024"`・`panic = "abort"`・`proc-macro` 完全禁止。
- **`unsafe` と OS 依存の 1 クレート完全隔離**：動的ロード・Vulkan 1.3 C ABI 関数テーブル・境界検査付きマップメモリ転送・`BareMetalGpuDriver` VTable は `crates/dotrs-gpu-pal` のみに閉じ込め、その他全クレート（テスト・ランナー含む）は `#![forbid(unsafe_code)]` かつ OS `#[cfg]` ゼロです。
- **Vulkan 1.3 静的リンク完全排除**：Windows は `KERNEL32.dll` の `LoadLibraryExW`（既定 `LOAD_LIBRARY_SEARCH_SYSTEM32`）、Linux（glibc / musl）は `libc` の `dlopen` / `dlsym` のみを使用し、`vulkan-1.lib` / `-lvulkan` / `user32` / `gdi32` / `libX11` / `libxcb` / `libwayland` への静的リンクをゼロに保ちます。
- **世代付きハンドル＋Timeline Semaphore 連動遅延破棄**：Use-After-Free・二重解放を `GpuErrorKind::StaleHandle` で構造的に遮断し、GPU 完了確認後に VRAM とサブアロケータ領域を回収します。
- **GPGPU 4 布石＋ゲームエンジン / GUI 4 布石**：
  - `DeviceCapabilities`（int64/int16、8/16-bit Storage、Subgroup、BDA、Descriptor Indexing、Timestamp 等 21 項目）
  - `QueueRole`（`Unified` / `AsyncCompute` / `DedicatedTransfer`）マルチキュー＆単一キュー自動縮退
  - 2 経路サブアロケータ（16 MiB チャンクフリーリスト＋隣接結合 coalescing ／ 4 MiB 超大口専用確保）＋ `GpuAddress(u64)`
  - GPU タイムスタンプ計測 `QueryPool`（ナノ秒変換・`timestamp_valid_bits` 折り返し対応）
  - `dispatch_indirect` / `draw_indirect` / `draw_indexed_indirect_count`、Bindless `BindingFlags`、HDR / Reverse-Z / Dual-Source Blending / MRT 記述子型、`SurfaceHandle` 整数記述子
- **v0.2.0 Offscreen Graphics ＆ Texture / CV 連携基盤（ウィンドウ非依存・ヘッドレス完結）**：
  - `TextureDimension`（`D2` / `D2Array` / `Cube` / `D3`）・`Sampler`・LDR/sRGB/CV/HDR/Depth-Stencil/BC1〜BC7 フォーマット体系
  - `(memory_type_index, AllocationDomain)` 2 ドメイン分離サブアロケータ（`Linear` Buffer / `Optimal` Image の分離・BDA 誤付与遮断）と親子参照カウント連動遅延破棄
  - Vulkan 1.3 Dynamic Rendering（MRT 最大 8 枚・Early-Z 2 パス・Dual-Source Blending・Reverse-Z）と行ストライド付き部分矩形転送・明示 `TextureLayout` バリア
- **v0.3.0 OS Surface ＆ Swapchain（動的ロード WSI 連携・ウィンドウ系静的リンク 0 件維持）**：
  - `InstanceWsiFns` / `DeviceSwapchainFns` 条件付き動的解決（Win32 / Linux XCB・Wayland / `VK_EXT_headless_surface` / BareMetal）と純ヘッドレス計算環境後方互換
  - 整数ベース `SurfaceHandle`（ゼロ値ハンドル事前遮断・親子破棄順序保護）・`SwapchainOwned` 世代付き `TextureId` / `TextureViewId` 統合
  - 2 階層 Binary＋Timeline セマフォ同期と一体型 `try_submit_and_present`（`PresentSrc` 未遷移の提出前遮断・中断フレーム安全消費）
  - `vkDeviceWaitIdle` 不要の無停止 `oldSwapchain` リサイズ・旧 View 即 `StaleHandle` 化・`0×0` 最小化（`Minimized`）耐性と復帰
- **v1.0.0 Bindless / PipelineCache / Async Transfer＆マルチキュー / ExternalMemory / 観測統計**：
  - `BindlessTable`：Descriptor Indexing 細粒度能力ネゴシエーション、増分スロット確保・部分更新・解放、`UPDATE_AFTER_BIND` 遅延 GC 保護、`SpirvBuilder` 配列＆`NonUniform` 装飾（`sample_bindless_texture_lod`）
  - 48 バイト自己検証封筒 `PipelineCache`：`dotrs::System::IO::Hashing::XxHash64` によるヘッダ整合検証・アダプタ/UUID/ポインタ幅照合、既定の安全コールドフォールバックと厳格 `InvalidPipelineCache` モード
  - 非同期 `TransferBatch` ＆マルチキュー：`StagingPool`（アラインメント＆チケット連動再利用）、グラフ/コンピュート遷移時の `DedicatedTransfer` → `Unified` 自動ルーティング、`try_submit_on_queue`（`wait_tickets`・`concurrent_queue_sharing`）
  - `ExternalMemory` 実動 Export/Import：`VK_KHR_external_memory_win32` / `VK_KHR_external_memory_fd` / `VK_EXT_external_memory_dma_buf` 動的解決、整数ベース `ExternalMemoryHandle`、専用メモリ確保・OS ハンドル所有権追跡による二重 close 防止
  - `DeviceResourceStats`（`device.try_resource_stats()`）による生存リソース数・専用/サブアロケート bytes 観測テレメトリ
- **Pure Safe Rust 製 SPIR-V 検証ローダ＆型付き最小 `SpirvBuilder`（5 モジュール分割）**：外部コンパイラ不要で Vulkan 1.3 / Mesa NIR 厳格準拠の Compute / Vertex / Fragment / Image シェーダ（Section 2.4 順序・`OpEntryPoint` インターフェース列挙・Fragment `OriginUpperLeft` ＆ 整数入力 `Flat` 自動装飾・ローカル変数先頭集約）を生成し、構造検証（`verify_words`）を通過させてから投入します。
- **`MockBackend` ＆ `BareMetalGpuDriver` VTable**：GPU 非搭載環境・UEFI・ベアメタルでも全 API の検証および独自ドライバ差し込みが可能です。

## ワークスペース構成と全 5 ターゲット対応

| パス | `unsafe` / OS 分岐 | 役割 |
| :--- | :--- | :--- |
| `crates/dotrs-gpu-pal` | 唯一許容 | Vulkan 1.3 動的ロード、3 段階＋Optional WSI/Swapchain 関数テーブル、テスト専用非表示 Win32 プローブ、境界検査付きマップメモリ、`BareMetalGpuDriver` VTable |
| `crates/dotrs-gpu` | `#![forbid(unsafe_code)]` | 世代付きハンドル、親子遅延破棄、2 経路 2 ドメイン分離サブアロケータ、SPIR-V 検証ローダ＆ビルダ、Safe Compute / Offscreen Graphics / Surface & Swapchain / Bindless / PipelineCache / TransferBatch / ExternalMemory API、`MockBackend` |
| `tests/link-probe` | `#![forbid(unsafe_code)]` | Windows PE / Linux ELF 非リンク監査用 `cdylib` プローブ |
| `tests/none-link` | `#![forbid(unsafe_code)]` | `x86_64-unknown-uefi` / `x86_64-unknown-none` 静的リンク・`+soft-float` 監査バイナリ（Compute + Graphics + Surface/Swapchain + v1.0 全機能網羅） |
| `tests/suite` | `#![forbid(unsafe_code)]` | 256 並列 GPU SHA-256、Indirect 引数生成＋1,024 頂点変換、Early-Z/Glyph Atlas/Dual-Source、MRT/Reverse-Z/IndirectCount、D2Array/Mip/Storage CV、実 WSI Swapchain 複数フレーム＆無停止リサイズ＆最小化復帰、v1.0 Bindless / 48B PipelineCache / TransferBatch＆マルチキュー / ExternalMemory Export・Import 往復検証、安全性・親子遅延回収・縮退・異常系・Mock 検証 |
| `tests/runner` | `#![forbid(unsafe_code)]` | `setup-gpu` 冪等セットアップ ＆ 全 5 フェーズ検証・静的機械品質監査ランナー |

| ターゲット | バックエンド | 検証内容 |
| :--- | :--- | :--- |
| `x86_64-pc-windows-msvc` | `vulkan-1.dll` 動的ロード / `Mock` | ビルド ≤5.0s・実機 GPU 全テスト（非表示 `HWND` 実 Swapchain 含む）・PE 非リンク監査（`KERNEL32.dll` のみ） |
| `x86_64-unknown-linux-gnu` | `libvulkan.so.1` 動的ロード / `Mock` | ビルド ≤10.0s・WSL Debian Lavapipe 全テスト（`VK_EXT_headless_surface` 実 Swapchain 含む）・ELF 非リンク監査 |
| `x86_64-unknown-linux-musl` | `libvulkan.so.1` 動的ロード / `Mock` | ビルド ≤10.0s・WSL Alpine Lavapipe 全テスト（`VK_EXT_headless_surface` 実 Swapchain 含む）・ELF 非リンク監査 |
| `x86_64-unknown-uefi` | `BareMetalGpuDriver` / `Mock` | ビルド ≤5.0s・`.efi` 外部 DLL import 0 件 |
| `x86_64-unknown-none` | `BareMetalGpuDriver` / `Mock` | ビルド ≤5.0s・ELF `NEEDED` 0 件・`PT_DYNAMIC` 不在・`xmm`/`ymm`/`zmm` 0 件 |

## 検証・セットアップコマンド

```sh
cargo setup-gpu   # 3 環境（Windows / WSL Debian / WSL Alpine）＋クロスターゲット冪等診断・導入
cargo test-all    # 静的品質監査 ＋ Phase A〜E 全 5 フェーズ自動検証
cargo test-uefi   # Phase D（UEFI）単体実行
cargo test-none   # Phase E（Bare-Metal）単体実行
```

## 最小使用例

```rust
use dotrs_gpu::{
    BackendPreference, BufferDescriptor, BufferUsage, DeviceDescriptor, Instance,
    InstanceDescriptor, MemoryLocation,
};

pub fn create_mock_buffer() -> dotrs_gpu::GpuResult<()> {
    let inst = Instance::try_create(
        &InstanceDescriptor::new("example").with_backend(BackendPreference::Mock),
    )?;
    let dev = inst.try_create_device(&DeviceDescriptor::new())?;
    let buf = dev.try_create_buffer(&BufferDescriptor::new(
        256,
        BufferUsage::STORAGE,
        MemoryLocation::CpuToGpu,
    ))?;
    dev.try_write_buffer(buf, 0, &[1, 2, 3, 4])?;
    dev.try_destroy_buffer(buf)?;
    let _ = dev.try_collect_garbage()?;
    Ok(())
}
```

## デュアルライセンス（`MITNC-1.0 OR Commercial`）

本ソフトウェアは **MIT + NO CLAUDE License (MITNC-1.0)**（`LICENSE-MITNC`）と **個別商用ライセンス**（`LICENSE-COMMERCIAL`）の選択制デュアルライセンスで提供されます（標準 MIT ライセンスではありません）。詳細は `LICENSE`・`LICENSE-MITNC`・`LICENSE-COMMERCIAL` を参照してください。

- リポジトリ: https://github.com/fsharper187/dotrs-gpu
- オーナーアカウント: https://github.com/fsharper187

## 外部 Pull Request 非受付方針

単独著作権保持およびサプライチェーン安全性維持のため、本リポジトリでは **外部からの Pull Request（コードおよび文書の提出）を一切受け付けておりません**。

## 商標免責

本プロジェクトは独立した個人の研究開発プロジェクトであり、以下の各社・団体および製品とは一切関係ありません。

- Microsoft Corporation（`.NET`, `C#`, `Windows` 等の名称は各社の商標または登録商標です）
- Google LLC（`Gemini` 等の名称は同社の商標または登録商標です）
- The Khronos Group Inc.（`Vulkan`, `SPIR-V` 等の名称は同団体の商標または登録商標です）
- Anthropic, PBC（`Claude` 等の名称は同社の商標または登録商標です）
