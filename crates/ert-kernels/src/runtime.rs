//! CubeCL GPU runtime wrapper (reusable across hot-loop launches without re-init).
use cubecl::prelude::*;
use cubecl::server::Handle;

/// Reusable CubeCL client handle for pre-allocated device execution.
pub struct CubeClRuntime {
    client: Client,
}

impl CubeClRuntime {
    /// Initializes the default CubeCL device (`wgpu` -> Metal on macOS, `cuda` on NVIDIA).
    pub fn default_device() -> Self {
        Self { client: cubecl::Device::default().client() }
    }

    pub fn client(&self) -> &Client {
        &self.client
    }

    pub fn alloc_f32(&self, num_elems: usize) -> Handle {
        self.client.empty(num_elems * std::mem::size_of::<f32>())
    }

    pub fn upload_f32(&self, xs: &[f32]) -> Handle {
        self.client.create_from_slice(f32::as_bytes(xs))
    }

    pub fn upload_u32(&self, xs: &[u32]) -> Handle {
        self.client.create_from_slice(u32::as_bytes(xs))
    }

    pub fn download_f32(&self, handle: Handle) -> Vec<f32> {
        let bytes = self.client.read_one(handle).expect("CubeCL read_one failed");
        f32::from_bytes(&bytes).to_vec()
    }
}
