//! Recursive walkers behind the transform execution models.
//!
//! Each byte-row entry is generic over a backend tag `B` chosen once per
//! call by the dispatch macro, so a whole recursion monomorphizes onto one
//! backend instead of dispatching per butterfly.

use ::core::ops::Range;

use fgf::binary::BinaryField;
use fgf::ops::{self, Coeff};
use fgf::{FieldBuffer, FieldElem};

use crate::kernel::{
    ButterflyBackend, FactorView, fused_forward_into_prepared, fused_forward_prepared,
    fused_inverse_into_prepared, fused_inverse_prepared,
};

pub(super) fn forward_node<E: FieldElem>(
    values: &mut [E],
    factors: &[E],
    node: usize,
    dimension: usize,
) {
    let half = values.len() / 2;
    let factor = factors[node];
    for position in 0..half {
        let low = values[position];
        let high = values[half + position];
        let left = low.add(factor.mul(high));
        values[position] = left;
        values[half + position] = left.add(high);
    }
    if dimension > 1 {
        let (left, right) = values.split_at_mut(half);
        forward_node(left, factors, node * 2, dimension - 1);
        forward_node(right, factors, node * 2 + 1, dimension - 1);
    }
}

pub(super) fn inverse_node<E: FieldElem>(
    values: &mut [E],
    factors: &[E],
    node: usize,
    dimension: usize,
) {
    let half = values.len() / 2;
    if dimension > 1 {
        let (left, right) = values.split_at_mut(half);
        inverse_node(left, factors, node * 2, dimension - 1);
        inverse_node(right, factors, node * 2 + 1, dimension - 1);
    }
    let factor = factors[node];
    for position in 0..half {
        let left = values[position];
        let right = values[half + position];
        let high = left.add(right);
        values[position] = left.add(factor.mul(high));
        values[half + position] = high;
    }
}

fn derivative_into_bytes_add_node<F: BinaryField + FieldBuffer>(
    derivative: &mut [u8],
    coefficients: &[u8],
    factors: &[Coeff<F>],
    dimension: usize,
) {
    if dimension == 0 {
        return;
    }
    let half = coefficients.len() / 2;
    let (coefficient_low, coefficient_high) = coefficients.split_at(half);
    let (derivative_low, derivative_high) = derivative.split_at_mut(half);
    let factor = &factors[dimension - 1];
    ops::mul_add_with::<F>(derivative_low, factor, coefficient_high);
    derivative_into_bytes_add_node(derivative_low, coefficient_low, factors, dimension - 1);
    derivative_into_bytes_add_node(derivative_high, coefficient_high, factors, dimension - 1);
}

pub(super) fn derivative_into_bytes_overwrite_node<F: BinaryField + FieldBuffer>(
    derivative: &mut [u8],
    coefficients: &[u8],
    factors: &[Coeff<F>],
    dimension: usize,
) {
    if dimension == 0 {
        derivative.fill(0);
        return;
    }
    let half = coefficients.len() / 2;
    let (coefficient_low, coefficient_high) = coefficients.split_at(half);
    let (derivative_low, derivative_high) = derivative.split_at_mut(half);
    let factor = &factors[dimension - 1];
    ops::mul_into_with::<F>(derivative_low, factor, coefficient_high);
    derivative_into_bytes_add_node(derivative_low, coefficient_low, factors, dimension - 1);
    derivative_into_bytes_overwrite_node(derivative_high, coefficient_high, factors, dimension - 1);
}

/// Deepest dimension handled by the explicit fused base cases instead of
/// recursion: a subtree spans at most `2^BASE_DIMENSION` rows, whose
/// butterflies all touch one cache-resident block.
const BASE_DIMENSION: usize = 3;

#[inline]
fn split_quarters(rows: &mut [u8]) -> [&mut [u8]; 4] {
    let quarter = rows.len() / 4;
    let (low, high) = rows.split_at_mut(2 * quarter);
    let (q0, q1) = low.split_at_mut(quarter);
    let (q2, q3) = high.split_at_mut(quarter);
    [q0, q1, q2, q3]
}

#[inline]
fn split_quarters_ref(rows: &[u8]) -> [&[u8]; 4] {
    let quarter = rows.len() / 4;
    let (low, high) = rows.split_at(2 * quarter);
    let (q0, q1) = low.split_at(quarter);
    let (q2, q3) = high.split_at(quarter);
    [q0, q1, q2, q3]
}

#[inline]
fn split_slice_quarters<'a, 'b>(rows: &'a mut [&'b mut [u8]]) -> [&'a mut [&'b mut [u8]]; 4] {
    let quarter = rows.len() / 4;
    let (low, high) = rows.split_at_mut(2 * quarter);
    let (q0, q1) = low.split_at_mut(quarter);
    let (q2, q3) = high.split_at_mut(quarter);
    [q0, q1, q2, q3]
}

#[inline]
fn split_slice_quarters_ref<'a, 'b>(rows: &'a [&'b [u8]]) -> [&'a [&'b [u8]]; 4] {
    let quarter = rows.len() / 4;
    let (low, high) = rows.split_at(2 * quarter);
    let (q0, q1) = low.split_at(quarter);
    let (q2, q3) = high.split_at(quarter);
    [q0, q1, q2, q3]
}

// ---------------------------------------------------------------------------
// Contiguous byte-row walkers (in-place and out-of-place)
// ---------------------------------------------------------------------------

/// Fused base case, forward order: radix-4 where two layers remain, radix-2
/// for the odd leaf layer.
fn forward_bytes_base<F: BinaryField + FieldBuffer, B: ButterflyBackend<F>>(
    rows: &mut [u8],
    factors: FactorView<'_, F>,
    node: usize,
    dimension: usize,
) {
    match dimension {
        1 => {
            let (low_half, high_half) = rows.split_at_mut(rows.len() / 2);
            fused_forward_prepared::<F, B>(low_half, high_half, factors, node);
        }
        2 => B::forward_radix4_prepared(
            split_quarters(rows),
            factors,
            [node, node * 2, node * 2 + 1],
        ),
        3 => {
            let [q0, q1, q2, q3] = split_quarters(rows);
            B::forward_radix4_prepared(
                [&mut *q0, &mut *q1, &mut *q2, &mut *q3],
                factors,
                [node, node * 2, node * 2 + 1],
            );
            for (i, quarter) in [q0, q1, q2, q3].into_iter().enumerate() {
                let (low, high) = quarter.split_at_mut(quarter.len() / 2);
                fused_forward_prepared::<F, B>(low, high, factors, node * 4 + i);
            }
        }
        _ => {}
    }
}

/// Fused base case, inverse order: leaf layer first, then radix-4.
fn inverse_bytes_base<F: BinaryField + FieldBuffer, B: ButterflyBackend<F>>(
    rows: &mut [u8],
    factors: FactorView<'_, F>,
    node: usize,
    dimension: usize,
) {
    match dimension {
        1 => {
            let (low_half, high_half) = rows.split_at_mut(rows.len() / 2);
            fused_inverse_prepared::<F, B>(low_half, high_half, factors, node);
        }
        2 => B::inverse_radix4_prepared(
            split_quarters(rows),
            factors,
            [node, node * 2, node * 2 + 1],
        ),
        3 => {
            let [q0, q1, q2, q3] = split_quarters(rows);
            for (i, quarter) in [&mut *q0, &mut *q1, &mut *q2, &mut *q3]
                .into_iter()
                .enumerate()
            {
                let (low, high) = quarter.split_at_mut(quarter.len() / 2);
                fused_inverse_prepared::<F, B>(low, high, factors, node * 4 + i);
            }
            B::inverse_radix4_prepared([q0, q1, q2, q3], factors, [node, node * 2, node * 2 + 1]);
        }
        _ => {}
    }
}

pub(super) fn forward_bytes_node<F: BinaryField + FieldBuffer, B: ButterflyBackend<F>>(
    rows: &mut [u8],
    factors: FactorView<'_, F>,
    node: usize,
    dimension: usize,
) {
    if dimension <= BASE_DIMENSION {
        forward_bytes_base::<F, B>(rows, factors, node, dimension);
        return;
    }
    let [q0, q1, q2, q3] = split_quarters(rows);
    B::forward_radix4_prepared(
        [&mut *q0, &mut *q1, &mut *q2, &mut *q3],
        factors,
        [node, node * 2, node * 2 + 1],
    );
    for (i, quarter) in [q0, q1, q2, q3].into_iter().enumerate() {
        forward_bytes_node::<F, B>(quarter, factors, node * 4 + i, dimension - 2);
    }
}

pub(super) fn inverse_bytes_node<F: BinaryField + FieldBuffer, B: ButterflyBackend<F>>(
    rows: &mut [u8],
    factors: FactorView<'_, F>,
    node: usize,
    dimension: usize,
) {
    if dimension <= BASE_DIMENSION {
        inverse_bytes_base::<F, B>(rows, factors, node, dimension);
        return;
    }
    let [q0, q1, q2, q3] = split_quarters(rows);
    for (i, quarter) in [&mut *q0, &mut *q1, &mut *q2, &mut *q3]
        .into_iter()
        .enumerate()
    {
        inverse_bytes_node::<F, B>(quarter, factors, node * 4 + i, dimension - 2);
    }
    B::inverse_radix4_prepared([q0, q1, q2, q3], factors, [node, node * 2, node * 2 + 1]);
}

pub(super) fn forward_bytes_into_node<F: BinaryField + FieldBuffer, B: ButterflyBackend<F>>(
    dst: &mut [u8],
    src: &[u8],
    factors: FactorView<'_, F>,
    node: usize,
    dimension: usize,
) {
    if dimension == 1 {
        let half = dst.len() / 2;
        let (dl, dh) = dst.split_at_mut(half);
        let (sl, sh) = src.split_at(half);
        fused_forward_into_prepared::<F, B>(dl, dh, sl, sh, factors, node);
        return;
    }
    let [d0, d1, d2, d3] = split_quarters(dst);
    let s = split_quarters_ref(src);
    B::forward_radix4_into_prepared(
        [&mut *d0, &mut *d1, &mut *d2, &mut *d3],
        s,
        factors,
        [node, node * 2, node * 2 + 1],
    );
    if dimension > 2 {
        for (i, quarter) in [d0, d1, d2, d3].into_iter().enumerate() {
            forward_bytes_node::<F, B>(quarter, factors, node * 4 + i, dimension - 2);
        }
    }
}

pub(super) fn inverse_bytes_into_node<F: BinaryField + FieldBuffer, B: ButterflyBackend<F>>(
    dst: &mut [u8],
    src: &[u8],
    factors: FactorView<'_, F>,
    node: usize,
    dimension: usize,
) {
    match dimension {
        1 => {
            let half = dst.len() / 2;
            let (dl, dh) = dst.split_at_mut(half);
            let (sl, sh) = src.split_at(half);
            fused_inverse_into_prepared::<F, B>(dl, dh, sl, sh, factors, node);
        }
        2 => {
            B::inverse_radix4_into_prepared(
                split_quarters(dst),
                split_quarters_ref(src),
                factors,
                [node, node * 2, node * 2 + 1],
            );
        }
        3 => {
            let [d0, d1, d2, d3] = split_quarters(dst);
            let [s0, s1, s2, s3] = split_quarters_ref(src);
            for (i, (dq, sq)) in [
                (&mut *d0, s0),
                (&mut *d1, s1),
                (&mut *d2, s2),
                (&mut *d3, s3),
            ]
            .into_iter()
            .enumerate()
            {
                let half = dq.len() / 2;
                let (dl, dh) = dq.split_at_mut(half);
                let (sl, sh) = sq.split_at(half);
                fused_inverse_into_prepared::<F, B>(dl, dh, sl, sh, factors, node * 4 + i);
            }
            B::inverse_radix4_prepared([d0, d1, d2, d3], factors, [node, node * 2, node * 2 + 1]);
        }
        _ => {
            let [d0, d1, d2, d3] = split_quarters(dst);
            let [s0, s1, s2, s3] = split_quarters_ref(src);
            for (i, (dq, sq)) in [
                (&mut *d0, s0),
                (&mut *d1, s1),
                (&mut *d2, s2),
                (&mut *d3, s3),
            ]
            .into_iter()
            .enumerate()
            {
                inverse_bytes_into_node::<F, B>(dq, sq, factors, node * 4 + i, dimension - 2);
            }
            B::inverse_radix4_prepared([d0, d1, d2, d3], factors, [node, node * 2, node * 2 + 1]);
        }
    }
}

pub(super) fn forward_bytes_selected_node<F: BinaryField + FieldBuffer, B: ButterflyBackend<F>>(
    rows: &mut [u8],
    row_len: usize,
    factors: FactorView<'_, F>,
    node: usize,
    dimension: usize,
    row_offset: usize,
    selected: &[usize],
) {
    let row_count = rows.len() / row_len;
    if selected.len() == row_count {
        forward_bytes_node::<F, B>(rows, factors, node, dimension);
        return;
    }
    let half_rows = row_count / 2;
    let middle = row_offset + half_rows;
    let split = selected.partition_point(|&index| index < middle);
    if dimension >= 2 && split != 0 && split != selected.len() {
        let quarter_rows = half_rows / 2;
        let [q0, q1, q2, q3] = split_quarters(rows);
        B::forward_radix4_prepared(
            [&mut *q0, &mut *q1, &mut *q2, &mut *q3],
            factors,
            [node, node * 2, node * 2 + 1],
        );
        if dimension == 2 {
            return;
        }
        let s01 = &selected[..split];
        let s23 = &selected[split..];
        let split_lo = s01.partition_point(|&index| index < row_offset + quarter_rows);
        let split_hi = s23.partition_point(|&index| index < middle + quarter_rows);
        let quarter_slices = [
            (q0, row_offset, &s01[..split_lo]),
            (q1, row_offset + quarter_rows, &s01[split_lo..]),
            (q2, middle, &s23[..split_hi]),
            (q3, middle + quarter_rows, &s23[split_hi..]),
        ];
        for (i, (q, q_off, q_sel)) in quarter_slices.into_iter().enumerate() {
            if !q_sel.is_empty() {
                forward_bytes_selected_node::<F, B>(
                    q,
                    row_len,
                    factors,
                    node * 4 + i,
                    dimension - 2,
                    q_off,
                    q_sel,
                );
            }
        }
        return;
    }
    let half_bytes = rows.len() / 2;
    let (low_half, high_half) = rows.split_at_mut(half_bytes);
    fused_forward_prepared::<F, B>(low_half, high_half, factors, node);
    if dimension <= 1 {
        return;
    }
    if split != 0 {
        forward_bytes_selected_node::<F, B>(
            low_half,
            row_len,
            factors,
            node * 2,
            dimension - 1,
            row_offset,
            &selected[..split],
        );
    }
    if split != selected.len() {
        forward_bytes_selected_node::<F, B>(
            high_half,
            row_len,
            factors,
            node * 2 + 1,
            dimension - 1,
            middle,
            &selected[split..],
        );
    }
}

pub(super) fn forward_bytes_range_node<F: BinaryField + FieldBuffer, B: ButterflyBackend<F>>(
    rows: &mut [u8],
    row_len: usize,
    factors: FactorView<'_, F>,
    node: usize,
    dimension: usize,
    range_start: usize,
    range_end: usize,
) {
    let row_count = rows.len() / row_len;
    if range_start == 0 && range_end == row_count {
        forward_bytes_node::<F, B>(rows, factors, node, dimension);
        return;
    }
    let half_rows = row_count / 2;
    if dimension >= 2 && range_start < half_rows && range_end > half_rows {
        let quarter_rows = half_rows / 2;
        let [q0, q1, q2, q3] = split_quarters(rows);
        B::forward_radix4_prepared(
            [&mut *q0, &mut *q1, &mut *q2, &mut *q3],
            factors,
            [node, node * 2, node * 2 + 1],
        );
        if dimension == 2 {
            return;
        }
        for (i, q) in [q0, q1, q2, q3].into_iter().enumerate() {
            let q_start = i * quarter_rows;
            let q_end = q_start + quarter_rows;
            if range_start < q_end && range_end > q_start {
                forward_bytes_range_node::<F, B>(
                    q,
                    row_len,
                    factors,
                    node * 4 + i,
                    dimension - 2,
                    range_start.saturating_sub(q_start),
                    range_end.min(q_end) - q_start,
                );
            }
        }
        return;
    }
    let half_bytes = rows.len() / 2;
    let (low_half, high_half) = rows.split_at_mut(half_bytes);
    fused_forward_prepared::<F, B>(low_half, high_half, factors, node);
    if dimension <= 1 {
        return;
    }
    if range_start < half_rows {
        forward_bytes_range_node::<F, B>(
            low_half,
            row_len,
            factors,
            node * 2,
            dimension - 1,
            range_start,
            range_end.min(half_rows),
        );
    }
    if range_end > half_rows {
        forward_bytes_range_node::<F, B>(
            high_half,
            row_len,
            factors,
            node * 2 + 1,
            dimension - 1,
            range_start.saturating_sub(half_rows),
            range_end - half_rows,
        );
    }
}

pub(super) fn forward_bytes_truncated_range_node<
    F: BinaryField + FieldBuffer,
    B: ButterflyBackend<F>,
>(
    rows: &mut [u8],
    row_len: usize,
    factors: FactorView<'_, F>,
    node: usize,
    dimension: usize,
    active: usize,
    range: Range<usize>,
) {
    let row_count = rows.len() / row_len;
    if active == row_count {
        forward_bytes_range_node::<F, B>(
            rows,
            row_len,
            factors,
            node,
            dimension,
            range.start,
            range.end,
        );
        return;
    }
    let half_bytes = rows.len() / 2;
    let half_rows = half_bytes / row_len;
    let (low_half, high_half) = rows.split_at_mut(half_bytes);

    // The active prefix fits in the low half: the high half's coefficients
    // are all zero, so the butterfly degenerates to a copy and only the
    // low half needs recursion.
    if active <= half_rows {
        if dimension <= 1 {
            if range.end > half_rows {
                high_half[..active * row_len].copy_from_slice(&low_half[..active * row_len]);
            }
            return;
        }
        let need_low = range.start < half_rows;
        let need_high = range.end > half_rows;
        if need_high {
            high_half[..active * row_len].copy_from_slice(&low_half[..active * row_len]);
        }
        if need_low {
            forward_bytes_truncated_range_node::<F, B>(
                low_half,
                row_len,
                factors,
                node * 2,
                dimension - 1,
                active,
                range.start..range.end.min(half_rows),
            );
        }
        if need_high {
            forward_bytes_truncated_range_node::<F, B>(
                high_half,
                row_len,
                factors,
                node * 2 + 1,
                dimension - 1,
                active,
                range.start.saturating_sub(half_rows)..range.end - half_rows,
            );
        }
        return;
    }

    // Only the high rows inside the active prefix carry coefficients. The
    // remaining high rows are zero on entry, so their outputs equal the
    // untouched low rows; copying there avoids reading the caller's zero
    // tail at all.
    let right_active = active - half_rows;
    let right_bytes = right_active * row_len;
    fused_forward_prepared::<F, B>(
        &mut low_half[..right_bytes],
        &mut high_half[..right_bytes],
        factors,
        node,
    );
    if range.end > half_rows && right_bytes < half_bytes {
        high_half[right_bytes..].copy_from_slice(&low_half[right_bytes..]);
    }
    if dimension <= 1 {
        return;
    }
    if range.start < half_rows {
        forward_bytes_range_node::<F, B>(
            low_half,
            row_len,
            factors,
            node * 2,
            dimension - 1,
            range.start,
            range.end.min(half_rows),
        );
    }
    if range.end > half_rows {
        forward_bytes_range_node::<F, B>(
            high_half,
            row_len,
            factors,
            node * 2 + 1,
            dimension - 1,
            range.start.saturating_sub(half_rows),
            range.end - half_rows,
        );
    }
}

pub(super) fn inverse_bytes_truncated_node<F: BinaryField + FieldBuffer, B: ButterflyBackend<F>>(
    rows: &mut [u8],
    row_len: usize,
    factors: FactorView<'_, F>,
    node: usize,
    dimension: usize,
    active: usize,
    scratch: &mut [u8],
) {
    let row_count = rows.len() / row_len;
    if row_count == 1 {
        return;
    }
    if active == row_count {
        inverse_bytes_node::<F, B>(rows, factors, node, dimension);
        return;
    }
    let half_rows = row_count / 2;
    let half_bytes = half_rows * row_len;
    let (low_half, high_half) = rows.split_at_mut(half_bytes);
    if active <= half_rows {
        inverse_bytes_truncated_node::<F, B>(
            low_half,
            row_len,
            factors,
            node * 2,
            dimension - 1,
            active,
            scratch,
        );
        return;
    }

    let right_active = active - half_rows;
    inverse_bytes_node::<F, B>(low_half, factors, node * 2, dimension - 1);

    // The recovered low half's tail (coefficients right_active..half) is
    // part of the active prefix and generally nonzero: subtract its forward
    // evaluation over the high subtree from the high half's evaluations
    // before recursing, so the recursion sees evaluations of a polynomial
    // truncated to right_active coefficients.
    let tail_start = right_active * row_len;
    {
        let known_tail = &mut scratch[..half_bytes];
        known_tail.fill(0);
        known_tail[tail_start..].copy_from_slice(&low_half[tail_start..]);
        forward_bytes_range_node::<F, B>(
            known_tail,
            row_len,
            factors,
            node * 2 + 1,
            dimension - 1,
            0,
            right_active,
        );
        ops::add_assign::<F>(&mut high_half[..tail_start], &known_tail[..tail_start]);
    }
    inverse_bytes_truncated_node::<F, B>(
        high_half,
        row_len,
        factors,
        node * 2 + 1,
        dimension - 1,
        right_active,
        scratch,
    );

    let active_bytes = right_active * row_len;
    fused_inverse_prepared::<F, B>(
        &mut low_half[..active_bytes],
        &mut high_half[..active_bytes],
        factors,
        node,
    );
}

// ---------------------------------------------------------------------------
// Slice-of-slices walkers (in-place and out-of-place, zero staging copy)
// ---------------------------------------------------------------------------

#[inline]
fn forward_slices_radix2<F: BinaryField + FieldBuffer, B: ButterflyBackend<F>>(
    low: &mut [&mut [u8]],
    high: &mut [&mut [u8]],
    factors: FactorView<'_, F>,
    node: usize,
) {
    for (l, h) in low.iter_mut().zip(high.iter_mut()) {
        fused_forward_prepared::<F, B>(l, h, factors, node);
    }
}

#[inline]
fn forward_slices_radix4<F: BinaryField + FieldBuffer, B: ButterflyBackend<F>>(
    q0: &mut [&mut [u8]],
    q1: &mut [&mut [u8]],
    q2: &mut [&mut [u8]],
    q3: &mut [&mut [u8]],
    factors: FactorView<'_, F>,
    nodes: [usize; 3],
) {
    for (((r0, r1), r2), r3) in q0
        .iter_mut()
        .zip(q1.iter_mut())
        .zip(q2.iter_mut())
        .zip(q3.iter_mut())
    {
        B::forward_radix4_prepared([r0, r1, r2, r3], factors, nodes);
    }
}

#[inline]
fn inverse_slices_radix4<F: BinaryField + FieldBuffer, B: ButterflyBackend<F>>(
    q0: &mut [&mut [u8]],
    q1: &mut [&mut [u8]],
    q2: &mut [&mut [u8]],
    q3: &mut [&mut [u8]],
    factors: FactorView<'_, F>,
    nodes: [usize; 3],
) {
    for (((r0, r1), r2), r3) in q0
        .iter_mut()
        .zip(q1.iter_mut())
        .zip(q2.iter_mut())
        .zip(q3.iter_mut())
    {
        B::inverse_radix4_prepared([r0, r1, r2, r3], factors, nodes);
    }
}

pub(super) fn forward_byte_slices_node<F: BinaryField + FieldBuffer, B: ButterflyBackend<F>>(
    rows: &mut [&mut [u8]],
    factors: FactorView<'_, F>,
    node: usize,
    dimension: usize,
) {
    if dimension == 1 {
        let (low, high) = rows.split_at_mut(1);
        fused_forward_prepared::<F, B>(low[0], high[0], factors, node);
        return;
    }
    let [q0, q1, q2, q3] = split_slice_quarters(rows);
    forward_slices_radix4::<F, B>(q0, q1, q2, q3, factors, [node, node * 2, node * 2 + 1]);
    if dimension > 2 {
        for (i, quarter) in [q0, q1, q2, q3].into_iter().enumerate() {
            forward_byte_slices_node::<F, B>(quarter, factors, node * 4 + i, dimension - 2);
        }
    }
}

pub(super) fn inverse_byte_slices_node<F: BinaryField + FieldBuffer, B: ButterflyBackend<F>>(
    rows: &mut [&mut [u8]],
    factors: FactorView<'_, F>,
    node: usize,
    dimension: usize,
) {
    if dimension == 1 {
        let (low, high) = rows.split_at_mut(1);
        fused_inverse_prepared::<F, B>(low[0], high[0], factors, node);
        return;
    }
    let [q0, q1, q2, q3] = split_slice_quarters(rows);
    if dimension > 2 {
        for (i, quarter) in [&mut *q0, &mut *q1, &mut *q2, &mut *q3]
            .into_iter()
            .enumerate()
        {
            inverse_byte_slices_node::<F, B>(quarter, factors, node * 4 + i, dimension - 2);
        }
    }
    inverse_slices_radix4::<F, B>(q0, q1, q2, q3, factors, [node, node * 2, node * 2 + 1]);
}

pub(super) fn forward_byte_slices_into_node<
    F: BinaryField + FieldBuffer,
    B: ButterflyBackend<F>,
>(
    dst: &mut [&mut [u8]],
    src: &[&[u8]],
    factors: FactorView<'_, F>,
    node: usize,
    dimension: usize,
) {
    if dimension == 1 {
        let (dl, dh) = dst.split_at_mut(1);
        fused_forward_into_prepared::<F, B>(dl[0], dh[0], src[0], src[1], factors, node);
        return;
    }
    let [d0, d1, d2, d3] = split_slice_quarters(dst);
    let [s0, s1, s2, s3] = split_slice_quarters_ref(src);
    let nodes = [node, node * 2, node * 2 + 1];
    for ((((((r0, r1), r2), r3), (p0, p1)), p2), p3) in d0
        .iter_mut()
        .zip(d1.iter_mut())
        .zip(d2.iter_mut())
        .zip(d3.iter_mut())
        .zip(s0.iter().zip(s1.iter()))
        .zip(s2.iter())
        .zip(s3.iter())
    {
        B::forward_radix4_into_prepared([r0, r1, r2, r3], [p0, p1, p2, p3], factors, nodes);
    }
    if dimension > 2 {
        for (i, quarter) in [d0, d1, d2, d3].into_iter().enumerate() {
            forward_byte_slices_node::<F, B>(quarter, factors, node * 4 + i, dimension - 2);
        }
    }
}

pub(super) fn inverse_byte_slices_into_node<
    F: BinaryField + FieldBuffer,
    B: ButterflyBackend<F>,
>(
    dst: &mut [&mut [u8]],
    src: &[&[u8]],
    factors: FactorView<'_, F>,
    node: usize,
    dimension: usize,
) {
    match dimension {
        1 => {
            let (dl, dh) = dst.split_at_mut(1);
            fused_inverse_into_prepared::<F, B>(dl[0], dh[0], src[0], src[1], factors, node);
        }
        2 => {
            let [d0, d1, d2, d3] = split_slice_quarters(dst);
            B::inverse_radix4_into_prepared(
                [d0[0], d1[0], d2[0], d3[0]],
                [src[0], src[1], src[2], src[3]],
                factors,
                [node, node * 2, node * 2 + 1],
            );
        }
        _ => {
            let [d0, d1, d2, d3] = split_slice_quarters(dst);
            let [s0, s1, s2, s3] = split_slice_quarters_ref(src);
            for (i, (dq, sq)) in [
                (&mut *d0, s0),
                (&mut *d1, s1),
                (&mut *d2, s2),
                (&mut *d3, s3),
            ]
            .into_iter()
            .enumerate()
            {
                inverse_byte_slices_into_node::<F, B>(dq, sq, factors, node * 4 + i, dimension - 2);
            }
            inverse_slices_radix4::<F, B>(d0, d1, d2, d3, factors, [node, node * 2, node * 2 + 1]);
        }
    }
}

pub(super) fn forward_byte_slices_range_node<
    F: BinaryField + FieldBuffer,
    B: ButterflyBackend<F>,
>(
    rows: &mut [&mut [u8]],
    factors: FactorView<'_, F>,
    node: usize,
    dimension: usize,
    range_start: usize,
    range_end: usize,
) {
    let row_count = rows.len();
    if range_start == 0 && range_end == row_count {
        forward_byte_slices_node::<F, B>(rows, factors, node, dimension);
        return;
    }
    let half_rows = row_count / 2;
    if dimension >= 2 && range_start < half_rows && range_end > half_rows {
        let quarter_rows = half_rows / 2;
        let [q0, q1, q2, q3] = split_slice_quarters(rows);
        forward_slices_radix4::<F, B>(q0, q1, q2, q3, factors, [node, node * 2, node * 2 + 1]);
        if dimension == 2 {
            return;
        }
        for (i, q) in [q0, q1, q2, q3].into_iter().enumerate() {
            let q_start = i * quarter_rows;
            let q_end = q_start + quarter_rows;
            if range_start < q_end && range_end > q_start {
                forward_byte_slices_range_node::<F, B>(
                    q,
                    factors,
                    node * 4 + i,
                    dimension - 2,
                    range_start.saturating_sub(q_start),
                    range_end.min(q_end) - q_start,
                );
            }
        }
        return;
    }
    let (low_half, high_half) = rows.split_at_mut(half_rows);
    forward_slices_radix2::<F, B>(low_half, high_half, factors, node);
    if dimension <= 1 {
        return;
    }
    if range_start < half_rows {
        forward_byte_slices_range_node::<F, B>(
            low_half,
            factors,
            node * 2,
            dimension - 1,
            range_start,
            range_end.min(half_rows),
        );
    }
    if range_end > half_rows {
        forward_byte_slices_range_node::<F, B>(
            high_half,
            factors,
            node * 2 + 1,
            dimension - 1,
            range_start.saturating_sub(half_rows),
            range_end - half_rows,
        );
    }
}
