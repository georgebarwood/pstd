use pstd::{
    alloc::{AllocError, Allocator, Global},
    collections::btree_map::{BTreeMapA, CustomTuning},
};
use std::{alloc::Layout, cell::Cell, ptr::NonNull};

#[derive(Default)]
struct CountingAlloc {
    live_bytes: Cell<usize>,
}

// SAFETY: Global handles every allocation and deallocation with the original layout.
unsafe impl Allocator for CountingAlloc {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let block = Global.allocate(layout)?;
        self.live_bytes.set(self.live_bytes.get() + layout.size());
        Ok(block)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        // SAFETY: The caller provides the live block and layout allocated through Global.
        unsafe { Global.deallocate(ptr, layout) };
        self.live_bytes.set(self.live_bytes.get() - layout.size());
    }
}

const N: u32 = 512;

fn check_drain(drain: impl FnOnce(&mut BTreeMapA<u32, u32, CustomTuning<&CountingAlloc>>)) {
    let alloc = CountingAlloc::default();
    // Small nodes and two insertion passes produce a multi-level tree with spare capacity.
    let mut map = BTreeMapA::with_tuning(CustomTuning::new_in(6, 4, &alloc));
    for k in (0..N).step_by(2).chain((1..N).step_by(2)) {
        map.insert(k, k);
    }
    assert!(alloc.live_bytes.get() > 0);

    drain(&mut map);
    assert!(map.is_empty());
    // The root may retain its buffers until the map is dropped.
    drop(map);
    assert_eq!(alloc.live_bytes.get(), 0);
}

#[test]
fn buffer_bytes_tracks_live_allocations() {
    let alloc = CountingAlloc::default();
    // Odd capacities exercise padding between the u32 keys and u64 values.
    let mut map = BTreeMapA::with_tuning(CustomTuning::new_in(6, 3, &alloc));
    assert_eq!(map.buffer_bytes(), 0);
    for k in 0..N {
        map.insert(k, u64::from(k));
        assert_eq!(map.buffer_bytes(), alloc.live_bytes.get());
    }
    for _ in 0..N {
        map.pop_first();
        assert_eq!(map.buffer_bytes(), alloc.live_bytes.get());
    }
    map.clear();
    assert_eq!(map.buffer_bytes(), 0);
}

#[test]
fn pop_first_releases_empty_children() {
    check_drain(|map| {
        for k in 0..N {
            assert_eq!(map.pop_first(), Some((k, k)));
        }
    });
}

#[test]
fn pop_last_releases_empty_children() {
    check_drain(|map| {
        for k in (0..N).rev() {
            assert_eq!(map.pop_last(), Some((k, k)));
        }
    });
}

#[test]
fn descending_removals_release_empty_children() {
    check_drain(|map| {
        for k in (0..N).rev() {
            assert_eq!(map.remove(&k), Some(k));
        }
    });
}
