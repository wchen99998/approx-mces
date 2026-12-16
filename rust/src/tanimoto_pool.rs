//! Lightweight zero-dependency persistent thread pool for sub-10us parallel dispatch.
//!
//! Uses atomic epoch handoff with brief spin-waiting before `Condvar` parking:
//! - Back-to-back calls wake workers in ~1-3 microseconds (vs ~1500 us for OS `pthread_create`).
//! - Idle workers park on `Condvar` after ~200 us, consuming 0% CPU when idle.
//! - Panic-safe lifetime guard ensures all workers finish before any borrowed stack data drops.
//! - Concurrent callers fall back cleanly to `std::thread::scope` via `try_lock`.

use std::hint;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;

type TrampolineFn = unsafe fn(*const (), usize, usize);

unsafe fn trampoline<F: Fn(usize, usize) + Sync>(data: *const (), tid: usize, n_threads: usize) {
    let f = &*(data as *const F);
    f(tid, n_threads);
}

struct PoolShared {
    epoch: AtomicUsize,
    active_threads: AtomicUsize,
    done_workers: AtomicUsize,
    parked_count: AtomicUsize,
    job_data: AtomicPtr<()>,
    job_fn: AtomicPtr<()>,
    park_mu: Mutex<usize>,
    park_cv: Condvar,
}

struct ThreadPool {
    max_threads: usize,
    run_lock: Mutex<()>,
    shared: Arc<PoolShared>,
}

static GLOBAL_POOL: OnceLock<ThreadPool> = OnceLock::new();

impl ThreadPool {
    fn init() -> Self {
        let max_threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1);
        let shared = Arc::new(PoolShared {
            epoch: AtomicUsize::new(0),
            active_threads: AtomicUsize::new(1),
            done_workers: AtomicUsize::new(0),
            parked_count: AtomicUsize::new(0),
            job_data: AtomicPtr::new(ptr::null_mut()),
            job_fn: AtomicPtr::new(ptr::null_mut()),
            park_mu: Mutex::new(0),
            park_cv: Condvar::new(),
        });

        let mut spawned = 0usize;
        for _ in 1..max_threads {
            let tid = spawned + 1;
            let sh = Arc::clone(&shared);
            if thread::Builder::new()
                .name(format!("tanimoto-w{tid}"))
                .spawn(move || worker_loop(tid, sh))
                .is_ok()
            {
                spawned += 1;
            }
        }

        ThreadPool {
            max_threads: spawned + 1,
            run_lock: Mutex::new(()),
            shared,
        }
    }
}

fn worker_loop(tid: usize, shared: Arc<PoolShared>) {
    let mut seen_epoch = 0usize;
    loop {
        // Brief spin for ultra-low latency on back-to-back queries (~150-250 us), then park cleanly.
        let mut cur = shared.epoch.load(Ordering::Acquire);
        if cur == seen_epoch {
            for _ in 0..4000 {
                hint::spin_loop();
                cur = shared.epoch.load(Ordering::Acquire);
                if cur != seen_epoch {
                    break;
                }
            }
        }
        if cur == seen_epoch {
            shared.parked_count.fetch_add(1, Ordering::SeqCst);
            let mut guard = shared.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                cur = shared.epoch.load(Ordering::SeqCst);
                if cur != seen_epoch {
                    break;
                }
                guard = shared.park_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            drop(guard);
            shared.parked_count.fetch_sub(1, Ordering::SeqCst);
        }

        seen_epoch = cur;
        let eff = shared.active_threads.load(Ordering::Relaxed);
        if tid < eff {
            let data = shared.job_data.load(Ordering::Relaxed) as *const ();
            let fn_ptr = shared.job_fn.load(Ordering::Relaxed);
            if !fn_ptr.is_null() {
                let func: TrampolineFn = unsafe { std::mem::transmute(fn_ptr) };
                let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
                    func(data, tid, eff);
                }));
            }
        }
        shared.done_workers.fetch_add(1, Ordering::Release);
    }
}

struct WaitGuard<'a> {
    shared: &'a PoolShared,
    expected_workers: usize,
}

impl Drop for WaitGuard<'_> {
    fn drop(&mut self) {
        let mut spins = 0u32;
        while self.shared.done_workers.load(Ordering::Acquire) < self.expected_workers {
            if spins < 1024 {
                hint::spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
            }
        }
        self.shared.job_data.store(ptr::null_mut(), Ordering::Relaxed);
        self.shared.job_fn.store(ptr::null_mut(), Ordering::Relaxed);
    }
}

/// Wrapper to pass a mutable buffer base pointer into `parallel_run` when each thread
/// writes strictly disjoint index ranges.
#[derive(Clone, Copy)]
pub struct SyncMutPtr<T>(pub *mut T);

unsafe impl<T: Send> Send for SyncMutPtr<T> {}
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}

impl<T> SyncMutPtr<T> {
    /// SAFETY: Caller must guarantee `[start .. start + len)` is within the original allocation
    /// and strictly disjoint from every other thread's slice.
    #[inline(always)]
    pub unsafe fn slice_mut<'a>(self, start: usize, len: usize) -> &'a mut [T] {
        if len == 0 {
            &mut []
        } else {
            std::slice::from_raw_parts_mut(self.0.add(start), len)
        }
    }
}

/// Return the effective thread count `min(n_threads, pool.max_threads)` that `parallel_run` will use.
#[inline]
pub fn effective_threads(n_threads: usize) -> usize {
    if n_threads <= 1 {
        return 1;
    }
    let pool = GLOBAL_POOL.get_or_init(ThreadPool::init);
    n_threads.min(pool.max_threads).max(1)
}

/// Execute `f(tid, eff_threads)` across `eff_threads = min(n_threads, available_parallelism)`
/// threads (with caller as `tid = 0`).
#[inline]
pub fn parallel_run<F: Fn(usize, usize) + Sync>(n_threads: usize, f: F) {
    if n_threads <= 1 {
        f(0, 1);
        return;
    }
    let pool = GLOBAL_POOL.get_or_init(ThreadPool::init);
    let eff = n_threads.min(pool.max_threads);
    if eff <= 1 {
        f(0, 1);
        return;
    }

    if let Ok(_run_guard) = pool.run_lock.try_lock() {
        let sh = &pool.shared;
        let expected_workers = pool.max_threads - 1;
        let fn_ptr: TrampolineFn = trampoline::<F>;

        sh.job_data
            .store((&f as *const F) as *mut (), Ordering::Relaxed);
        sh.job_fn.store(fn_ptr as *mut (), Ordering::Relaxed);
        sh.active_threads.store(eff, Ordering::Relaxed);
        sh.done_workers.store(0, Ordering::Relaxed);

        let next_epoch = sh.epoch.load(Ordering::Relaxed).wrapping_add(1);
        sh.epoch.store(next_epoch, Ordering::SeqCst);

        // Wake parked workers only if any are actually parked (0 lock overhead while warm!).
        // `SeqCst` on both `epoch.store` and `parked_count.load` prevents Dekker lost wakeups.
        if sh.parked_count.load(Ordering::SeqCst) > 0 {
            let mut g = sh.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            *g = next_epoch;
            sh.park_cv.notify_all();
        }

        // Guard guarantees all worker threads finish BEFORE `f` drops, even if `f(0, eff)` panics!
        let _wait = WaitGuard {
            shared: sh,
            expected_workers,
        };
        f(0, eff);
        drop(_wait);
    } else {
        // Concurrent caller fallback:
        let f_ref = &f;
        thread::scope(|s| {
            for tid in 1..eff {
                s.spawn(move || f_ref(tid, eff));
            }
            f_ref(0, eff);
        });
    }
}
