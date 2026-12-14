use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use windows::core::*;
use windows::Win32::Foundation::*;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::Media::*;
use windows::Win32::System::Threading::{GetCurrentThread, SetThreadAffinityMask};

const NUM_SLOTS: usize = 3;
const CROP_W: u32 = 640;
const CROP_H: u32 = 640;
const FRAME_BYTES: usize = (CROP_W * CROP_H * 4) as usize;

struct RingSlot {
    buffer: Vec<u8>,
}

struct SharedState {
    slots: Vec<parking_lot::Mutex<RingSlot>>,
    write_seq: AtomicU64,
    stop_signal: AtomicBool,
    paused: AtomicBool,
    is_running: AtomicBool,
    applied_affinity: AtomicU64,
}

#[pyclass]
pub struct FastCaptureEngine {
    shared: Arc<SharedState>,
    worker_handle: Option<thread::JoinHandle<()>>,
}

#[pymethods]
impl FastCaptureEngine {
    #[new]
    #[pyo3(signature = (monitor_idx = 0, affinity_mask = 0x0F00))]
    pub fn new(monitor_idx: u32, affinity_mask: usize) -> PyResult<Self> {
        let mut slots = Vec::with_capacity(NUM_SLOTS);
        for _ in 0..NUM_SLOTS {
            slots.push(parking_lot::Mutex::new(RingSlot {
                buffer: vec![0u8; FRAME_BYTES],
            }));
        }

        let shared = Arc::new(SharedState {
            slots,
            write_seq: AtomicU64::new(0),
            stop_signal: AtomicBool::new(false),
            paused: AtomicBool::new(false),
            is_running: AtomicBool::new(false),
            applied_affinity: AtomicU64::new(0),
        });

        let shared_clone = Arc::clone(&shared);
        let handle = thread::spawn(move || {
            if affinity_mask != 0 {
                unsafe {
                    let prev = SetThreadAffinityMask(GetCurrentThread(), affinity_mask);
                    if prev != 0 {
                        shared_clone.applied_affinity.store(affinity_mask as u64, Ordering::Release);
                    }
                }
            }
            unsafe { timeBeginPeriod(1); }
            capture_worker_loop(shared_clone, monitor_idx);
            unsafe { timeEndPeriod(1); }
        });

        Ok(FastCaptureEngine {
            shared,
            worker_handle: Some(handle),
        })
    }

    pub fn set_paused(&self, paused: bool) {
        self.shared.paused.store(paused, Ordering::Release);
    }

    pub fn get_applied_affinity(&self) -> u64 {
        self.shared.applied_affinity.load(Ordering::Acquire)
    }

    pub fn grab_latest<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyBytes>>> {
        let seq = self.shared.write_seq.load(Ordering::Acquire);
        if seq == 0 {
            return Ok(None);
        }
        let slot_idx = (seq as usize) % NUM_SLOTS;
        let slot = self.shared.slots[slot_idx].lock();

        let py_bytes = PyBytes::new(py, &slot.buffer);
        Ok(Some(py_bytes))
    }

    pub fn stop(&mut self) {
        self.shared.stop_signal.store(true, Ordering::Release);
        if let Some(h) = self.worker_handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for FastCaptureEngine {
    fn drop(&mut self) {
        self.stop();
    }
}

fn capture_worker_loop(shared: Arc<SharedState>, monitor_idx: u32) {
    shared.is_running.store(true, Ordering::Release);
    unsafe {
        let mut device: Option<ID3D11Device> = None;
        let mut context: Option<ID3D11DeviceContext> = None;
        let feature_levels = [D3D_FEATURE_LEVEL_11_0];
        let mut feature_level = D3D_FEATURE_LEVEL_11_0;

        let hr = D3D11CreateDevice(
            None,
            D3D_DRIVER_TYPE_HARDWARE,
            HMODULE::default(),
            D3D11_CREATE_DEVICE_FLAG(0),
            Some(&feature_levels),
            D3D11_SDK_VERSION,
            Some(&mut device),
            Some(&mut feature_level),
            Some(&mut context),
        );

        if hr.is_err() || device.is_none() || context.is_none() {
            eprintln!("[RustWorker] D3D11CreateDevice failed: {:?}", hr);
            shared.is_running.store(false, Ordering::Release);
            return;
        }

        let device = device.unwrap();
        let context = context.unwrap();

        let dxgi_device: IDXGIDevice = match device.cast() {
            Ok(d) => d,
            Err(_) => {
                shared.is_running.store(false, Ordering::Release);
                return;
            }
        };
        let adapter: IDXGIAdapter = match dxgi_device.GetAdapter() {
            Ok(a) => a,
            Err(_) => {
                shared.is_running.store(false, Ordering::Release);
                return;
            }
        };
        let mut output_opt: Option<IDXGIOutput> = None;
        let mut idx = 0u32;
        while let Ok(o) = adapter.EnumOutputs(idx) {
            if idx == monitor_idx {
                output_opt = Some(o);
                break;
            }
            idx += 1;
        }
        if output_opt.is_none() {
            eprintln!("[RustWorker] EnumOutputs failed to find monitor_idx {}", monitor_idx);
            shared.is_running.store(false, Ordering::Release);
            return;
        }
        let output = output_opt.unwrap();
        let output1: IDXGIOutput1 = match output.cast() {
            Ok(o) => o,
            Err(_) => {
                shared.is_running.store(false, Ordering::Release);
                return;
            }
        };

        let mut dup: Option<IDXGIOutputDuplication> = None;
        if let Ok(d) = output1.DuplicateOutput(&device) {
            dup = Some(d);
        }

        if dup.is_none() {
            eprintln!("[RustWorker] DuplicateOutput failed");
            shared.is_running.store(false, Ordering::Release);
            return;
        }
        let mut dup = dup.unwrap();

        let dupl_desc = dup.GetDesc();
        let screen_w = dupl_desc.ModeDesc.Width;
        let screen_h = dupl_desc.ModeDesc.Height;

        let left = screen_w.saturating_sub(CROP_W) / 2;
        let top = screen_h.saturating_sub(CROP_H) / 2;
        let right = left + CROP_W;
        let bottom = top + CROP_H;

        let crop_box = D3D11_BOX {
            left,
            top,
            front: 0,
            right,
            bottom,
            back: 1,
        };

        let staging_desc = D3D11_TEXTURE2D_DESC {
            Width: CROP_W,
            Height: CROP_H,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
        };

        let mut staging_textures = Vec::with_capacity(NUM_SLOTS);
        for _ in 0..NUM_SLOTS {
            let mut tex: Option<ID3D11Texture2D> = None;
            let _ = device.CreateTexture2D(&staging_desc, None, Some(&mut tex));
            if let Some(t) = tex {
                staging_textures.push(t);
            }
        }

        if staging_textures.len() < NUM_SLOTS {
            shared.is_running.store(false, Ordering::Release);
            return;
        }

        let mut write_idx = 0usize;
        let mut frames_pushed = 0u64;

        while !shared.stop_signal.load(Ordering::Relaxed) {
            if shared.paused.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(10));
                continue;
            }

            let mut frame_info = DXGI_OUTDUPL_FRAME_INFO::default();
            let mut desktop_res: Option<IDXGIResource> = None;

            match dup.AcquireNextFrame(8, &mut frame_info, &mut desktop_res) {
                Ok(_) => {
                    if let Some(res) = desktop_res {
                        if let Ok(tex) = res.cast::<ID3D11Texture2D>() {
                            let cur_staging = &staging_textures[write_idx];
                            context.CopySubresourceRegion(
                                cur_staging,
                                0,
                                0,
                                0,
                                0,
                                &tex,
                                0,
                                Some(&crop_box),
                            );
                            let _ = dup.ReleaseFrame();

                            frames_pushed += 1;
                            write_idx = (write_idx + 1) % NUM_SLOTS;

                            if frames_pushed >= 2 {
                                let read_idx = (write_idx + 1) % NUM_SLOTS;
                                let read_tex = &staging_textures[read_idx];

                                let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                                let hr = context.Map(
                                    read_tex,
                                    0,
                                    D3D11_MAP_READ,
                                    0,
                                    Some(&mut mapped),
                                );

                                if hr.is_ok() {
                                    let slot_idx = (frames_pushed as usize) % NUM_SLOTS;
                                    {
                                        let mut slot = shared.slots[slot_idx].lock();
                                        let row_pitch = mapped.RowPitch as usize;
                                        let row_bytes = (CROP_W * 4) as usize;
                                        let src_ptr = mapped.pData as *const u8;
                                        let dst_ptr = slot.buffer.as_mut_ptr();

                                        for r in 0..CROP_H as usize {
                                            std::ptr::copy_nonoverlapping(
                                                src_ptr.add(r * row_pitch),
                                                dst_ptr.add(r * row_bytes),
                                                row_bytes,
                                            );
                                        }
                                    }
                                    context.Unmap(read_tex, 0);
                                    shared.write_seq.store(frames_pushed, Ordering::Release);
                                }
                            }
                        } else {
                            let _ = dup.ReleaseFrame();
                        }
                    } else {
                        let _ = dup.ReleaseFrame();
                    }
                }
                Err(e) => {
                    if e.code() == DXGI_ERROR_WAIT_TIMEOUT {
                        // timeout ok
                    } else if e.code() == DXGI_ERROR_ACCESS_LOST {
                        thread::sleep(Duration::from_millis(100));
                        if let Ok(d) = output1.DuplicateOutput(&device) {
                            dup = d;
                        }
                    } else {
                        thread::sleep(Duration::from_millis(1));
                    }
                }
            }
        }
    }
    shared.is_running.store(false, Ordering::Release);
}

#[pymodule]
fn rust_fast_capture(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FastCaptureEngine>()?;
    Ok(())
}
