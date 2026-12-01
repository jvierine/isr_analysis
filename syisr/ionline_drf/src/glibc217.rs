//! glibc 2.17 compatibility for the Sanya cluster nodes.
//!
//! Recent Rust std imports the weak, versioned `__cxa_thread_atexit_impl@GLIBC_2.18`
//! for thread-local destructors; the glibc 2.17 loader rejects the binary for
//! that version requirement alone. Defining the symbol in the executable resolves
//! the reference at static link time. Destructors run at thread exit through a
//! pthread key, as in glibc's own fallback; main-thread destructors at process
//! exit are not run (std makes no guarantee for them either).
#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod shim {
    use std::sync::Once;
    type Dtor = unsafe extern "C" fn(*mut u8);
    static INIT: Once = Once::new();
    static mut KEY: libc::pthread_key_t = 0;

    unsafe extern "C" fn run(list: *mut libc::c_void) {
        // Destructors may register more; pthread repeats while the value is set.
        let list = Box::from_raw(list as *mut Vec<(Dtor, *mut u8)>);
        for (d, obj) in list.into_iter().rev() {
            d(obj);
        }
    }

    #[no_mangle]
    pub unsafe extern "C" fn __cxa_thread_atexit_impl(
        dtor: Dtor,
        obj: *mut u8,
        _dso: *mut u8,
    ) -> libc::c_int {
        INIT.call_once(|| {
            libc::pthread_key_create(std::ptr::addr_of_mut!(KEY), Some(run));
        });
        let key = KEY;
        let mut list = libc::pthread_getspecific(key) as *mut Vec<(Dtor, *mut u8)>;
        if list.is_null() {
            list = Box::into_raw(Box::new(Vec::new()));
            libc::pthread_setspecific(key, list as *const libc::c_void);
        }
        (*list).push((dtor, obj));
        0
    }
}
