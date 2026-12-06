use std::{mem, slice};

/// Canonicalize undirected topic edges in place. The first returned-length
/// pairs are unique and in lexicographic order, including self-loops.
///
/// # Safety
/// For nonzero `len`, `data` must point to `len` aligned, writable pairs of
/// native-endian u32s under exclusive access for the duration of this call.
/// A null, misaligned, or oversized nonempty buffer returns `usize::MAX`.
#[no_mangle]
pub unsafe extern "C" fn lumin_topic_edges_v1(data: *mut [u32; 2], len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    if data.is_null()
        || !data.is_aligned()
        || len > isize::MAX as usize / mem::size_of::<[u32; 2]>()
    {
        return usize::MAX;
    }
    let edges = unsafe { slice::from_raw_parts_mut(data, len) };
    for endpoints in edges.iter_mut() {
        if endpoints[0] > endpoints[1] {
            endpoints.swap(0, 1);
        }
    }
    edges.sort_unstable();
    let mut unique = 1;
    for index in 1..edges.len() {
        if edges[index] != edges[unique - 1] {
            edges[unique] = edges[index];
            unique += 1;
        }
    }
    unique
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_loops_and_extreme_ids_and_combines_parallel_edges() {
        let mut edges = [[9, 2], [9, 9], [2, 9], [u32::MAX, 0], [2, 9], [1, 1]];
        let len = unsafe { lumin_topic_edges_v1(edges.as_mut_ptr(), edges.len()) };
        assert_eq!(&edges[..len], &[[0, u32::MAX], [1, 1], [2, 9], [9, 9]]);
    }

    #[test]
    fn checks_bounds_before_forming_a_slice() {
        let mut pair = [0u32; 2];
        unsafe {
            assert_eq!(lumin_topic_edges_v1(std::ptr::null_mut(), 0), 0);
            assert_eq!(lumin_topic_edges_v1(std::ptr::null_mut(), 1), usize::MAX);
            assert_eq!(lumin_topic_edges_v1(&mut pair, usize::MAX), usize::MAX);
        }
    }
}
