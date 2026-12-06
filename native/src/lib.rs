mod topic_edges;

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::slice;

#[derive(Clone, Copy)]
struct Hit {
    score: f32,
    row: usize,
}

impl Ord for Hit {
    fn cmp(&self, other: &Self) -> Ordering {
        // Scores are finite. An earlier row wins ties, including -0.0 and 0.0.
        self.score
            .partial_cmp(&other.score)
            .unwrap()
            .then_with(|| other.row.cmp(&self.row))
    }
}

impl PartialOrd for Hit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Hit {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score && self.row == other.row
    }
}

impl Eq for Hit {}

fn top_k(scores: &[f32], output: &mut [usize]) -> bool {
    let k = output.len();
    if k > scores.len() {
        return false;
    }
    if k == 0 {
        return true;
    }
    if k == scores.len() {
        if scores.iter().any(|score| !score.is_finite()) {
            return false;
        }
        for (row, out) in output.iter_mut().enumerate() {
            *out = row;
        }
        output
            .sort_unstable_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap().then(a.cmp(&b)));
        return true;
    }
    let mut best = BinaryHeap::with_capacity(k);
    for (row, &score) in scores.iter().enumerate() {
        if !score.is_finite() {
            return false;
        }
        let hit = Hit { score, row };
        if best.len() < k {
            best.push(Reverse(hit));
        } else if hit > best.peek().unwrap().0 {
            *best.peek_mut().unwrap() = Reverse(hit);
        }
    }
    for row in output.iter_mut().rev() {
        *row = best.pop().unwrap().0.row;
    }
    true
}

/// Rank existing cosine scores without copying the input or allocating per corpus row.
///
/// # Safety
/// For nonzero k, input and output must be disjoint, aligned buffers valid for
/// `len` readable f32s and `k` writable usize values for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn lumin_top_k_v1(
    input: *const f32,
    len: usize,
    output: *mut usize,
    k: usize,
) -> bool {
    if k == 0 {
        return true;
    }
    if input.is_null()
        || output.is_null()
        || !input.is_aligned()
        || !output.is_aligned()
        || len > isize::MAX as usize / size_of::<f32>()
        || k > isize::MAX as usize / size_of::<usize>()
        || k > len
    {
        return false;
    }
    top_k(unsafe { slice::from_raw_parts(input, len) }, unsafe {
        slice::from_raw_parts_mut(output, k)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_order_at_the_cutoff() {
        let scores = [-0.0, 3.0, 3.0, 0.0, -4.0, 3.0];
        for k in 0..=scores.len() {
            let mut rows = vec![usize::MAX; k];
            assert!(top_k(&scores, &mut rows));
            assert_eq!(rows, [1, 2, 5, 0, 3, 4][..k]);
        }
    }

    #[test]
    fn rejects_invalid_scores_and_limits() {
        assert!(!top_k(&[2.0, f32::NAN], &mut [0]));
        assert!(!top_k(&[f32::INFINITY], &mut [0]));
        assert!(!top_k(&[1.0], &mut [0, 0]));
    }
}
