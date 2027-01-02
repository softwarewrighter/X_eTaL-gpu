//! The frame ring keeps outputs on the device and overlaps their export
//! with later runs; every exported frame equals the blocking read's.
use std::{collections::HashMap, path::Path};
use xetal_gpu_opencl::{plan, Schedule};
use xetal_gpu_xir::{check, interp, Array, Scalar, Shape, Ty};

fn devices() -> Vec<xetal_gpu_runtime::DeviceInfo> {
    let devices = xetal_gpu_runtime::devices().unwrap();
    if devices.is_empty() {
        eprintln!("skipped: frame ring OpenCL checks (no device)");
    }
    devices
}

fn lower(src: &str, shape: &[usize], scalar: Scalar) -> xetal_gpu_xir::Checked {
    let ty = Ty {
        scalar,
        shape: Shape(shape.to_vec()),
    };
    let l = xetal_gpu_lower::lower_function_regions(src, &[("x".into(), ty)], Path::new("."), "", true).unwrap();
    check(l.program).unwrap()
}

/// Frames through the ring are the frames the blocking path reads: same
/// inputs, same arrays, across rebinding, repetition and ring wrap.
#[test]
fn ring_frames_equal_blocking_reads_across_rebinding_and_wrap() {
    let c = lower(
        "{ x -> m_ix '{ item -> item = 99 ? @ p_anic< \"poison\"; item * 1 2 3 } m_ap x }",
        &[4],
        Scalar::I64,
    );
    let p = plan(&c, &Schedule::default());
    let frames: Vec<Array> = (0..5).map(|n| Array::ints(Shape(vec![4]), vec![n, n + 1, n + 2, n + 3])).collect();
    for d in devices() {
        let inputs = HashMap::from([("x".to_string(), frames[0].clone())]);
        let (mut session, _) = xetal_gpu_runtime::Prepared::new(&c, &p, &inputs, d.index).unwrap();
        // A ring smaller than the sequence: slots are reused after take.
        let mut ring = session.ring(2).unwrap();
        let mut expected = Vec::new();
        let mut ringed = Vec::new();
        let mut pending: Option<usize> = None;
        for (n, frame) in frames.iter().enumerate() {
            session.rebind("x", frame).unwrap();
            expected.push(session.run_timed().unwrap().0);
            let (slot, _) = session.run_ring(&mut ring).unwrap();
            assert_eq!(ring.holds(slot), Some(n), "sequence numbers count ring runs");
            // Export the previous frame only after the next one's kernels
            // ran: its read overlapped them.
            if let Some(previous) = pending {
                ringed.push(ring.take(previous).unwrap().0);
            }
            pending = Some(slot);
        }
        ringed.push(ring.take(pending.unwrap()).unwrap().0);
        assert_eq!(expected, ringed);
    }
}

/// A full ring is refused rather than overwritten, a taken slot is empty,
/// and a failed run poisons nothing the next run cannot reset.
#[test]
fn ring_refuses_overwrites_and_recovers_after_region_failure() {
    let c = lower(
        "{ x -> m_ix '{ item -> item = 99 ? @ p_anic< \"poison\"; item * 1 2 3 } m_ap x }",
        &[4],
        Scalar::I64,
    );
    let p = plan(&c, &Schedule::default());
    let good = Array::ints(Shape(vec![4]), vec![1, 2, 3, 4]);
    let bad = Array::ints(Shape(vec![4]), vec![1, 99, 99, 4]);
    for d in devices() {
        let inputs = HashMap::from([("x".to_string(), good.clone())]);
        let (mut session, _) = xetal_gpu_runtime::Prepared::new(&c, &p, &inputs, d.index).unwrap();
        let mut ring = session.ring(1).unwrap();
        let (slot, _) = session.run_ring(&mut ring).unwrap();
        let full = session.run_ring(&mut ring).unwrap_err().0;
        assert!(full.contains("frame ring is full"), "{full}");
        let (out, _) = ring.take(slot).unwrap();
        assert_eq!(out, interp::run(&c, &inputs).unwrap());
        assert!(ring.take(slot).unwrap_err().0.contains("holds no frame"));
        // The first mapped lane's failure, through the ring path too.
        session.rebind("x", &bad).unwrap();
        assert_eq!(session.run_ring(&mut ring).unwrap_err().0, "poison");
        session.rebind("x", &good).unwrap();
        let (slot, _) = session.run_ring(&mut ring).unwrap();
        assert_eq!(ring.take(slot).unwrap().0, interp::run(&c, &inputs).unwrap());
    }
}
