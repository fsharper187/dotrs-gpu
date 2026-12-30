use crate::error::PalResult;
#[cfg(not(any(target_os = "windows", target_os = "linux")))]
use crate::error::{PalError, PalErrorKind};
use crate::session::PalDevice;
use crate::types_gfx::{
    PalFormat, PalFormatFeatures, PalGraphicsPipelineDesc, PalImageDesc, PalImageViewDesc,
    PalSamplerDesc,
};

impl PalDevice {
    /// 指定フォーマットの Optimal Tiling 対応機能を取得します。
    pub fn format_features(&self, fmt: PalFormat) -> PalFormatFeatures {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.format_features(fmt)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = fmt;
            PalFormatFeatures::default()
        }
    }

    /// 画像リソースを作成し `(image, req_size, req_alignment, memory_type_bits)` を返します。
    pub fn create_image(&self, desc: &PalImageDesc) -> PalResult<(u64, u64, u64, u32)> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.create_image(desc)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = desc;
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// 画像へメモリ領域をバインドします。
    pub fn bind_image_memory(&self, image: u64, memory: u64, offset: u64) -> PalResult<()> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.bind_image_memory(image, memory, offset)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (image, memory, offset);
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// 画像リソースを破棄します。
    pub fn destroy_image(&self, image: u64) {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        self.inner.destroy_image(image);
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        let _ = image;
    }

    /// 画像ビューを作成します。
    pub fn create_image_view(&self, desc: &PalImageViewDesc) -> PalResult<u64> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.create_image_view(desc)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = desc;
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// 画像ビューを破棄します。
    pub fn destroy_image_view(&self, view: u64) {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        self.inner.destroy_image_view(view);
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        let _ = view;
    }

    /// サンプラーを作成します。
    pub fn create_sampler(&self, desc: &PalSamplerDesc) -> PalResult<u64> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.create_sampler(desc)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = desc;
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// サンプラーを破棄します。
    pub fn destroy_sampler(&self, sampler: u64) {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        self.inner.destroy_sampler(sampler);
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        let _ = sampler;
    }

    /// Graphics パイプラインを作成し `(layout, pipeline)` を返します。
    pub fn create_graphics_pipeline(
        &self,
        desc: &PalGraphicsPipelineDesc,
    ) -> PalResult<(u64, u64)> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.create_graphics_pipeline(desc)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = desc;
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// Graphics パイプラインとレイアウトを破棄します。
    pub fn destroy_graphics_pipeline(&self, layout: u64, pipeline: u64) {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        self.inner.destroy_compute_pipeline(layout, pipeline);
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        let _ = (layout, pipeline);
    }
}
