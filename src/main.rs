use bulletproofs::{BulletproofGens, PedersenGens, RangeProof};
use curve25519_dalek::{scalar::Scalar, ristretto::CompressedRistretto};
use merlin::Transcript;
use rand::rngs::OsRng;
use std::{io::{self, BufRead, Write}, time::Instant};

fn ms(t: Instant) -> f64 { t.elapsed().as_secs_f64() * 1000.0 }
fn transcript(u: u64, v: u64, c: &CompressedRistretto) -> Transcript {
    let mut t = Transcript::new(b"VED-range-benchmark-v1");
    t.append_u64(b"u", u);
    t.append_u64(b"v", v);
    t.append_message(b"C_h", c.as_bytes());
    t
}
fn main() {
    // Fixed 32-bit proof size for reproducible comparisons. Two shifted values.
    let n = 32usize;
    let pc = PedersenGens::default();
    let bp = BulletproofGens::new(n, 2);
    let stdin = io::stdin();
    let mut out = io::stdout().lock();
    writeln!(out, "READY").unwrap(); out.flush().unwrap();
    for line in stdin.lock().lines() {
        let line = line.unwrap();
        let a: Result<Vec<u64>, _> = line.split_whitespace().map(str::parse).collect();
        let a = match a { Ok(a) if a.len() == 3 => a, _ => {writeln!(out,"ERROR input").unwrap();out.flush().unwrap();continue;} };
        let (h,u,v) = (a[0],a[1],a[2]);
        let total = Instant::now();
        if u > v || v-u > u32::MAX as u64 {
            writeln!(out,"ERROR bounds").unwrap();
        } else if h < u || h > v {
            writeln!(out,"OUT_OF_RANGE 0 0 0 0 {:.6}",ms(total)).unwrap();
        } else {
            let t = Instant::now();
            let r = Scalar::random(&mut OsRng);
            let c = pc.commit(Scalar::from(h), r).compress();
            let cm = ms(t);
            let t = Instant::now();
            let mut pt = transcript(u,v,&c);
            let (proof, _) = RangeProof::prove_multiple(&bp,&pc,&mut pt,&[h-u,v-h],&[r,-r],n).expect("prove");
            let wire = proof.to_bytes();
            let pm = ms(t);
            let t = Instant::now();
            // Verifier derives both commitments from the same C_h, never h.
            let c_point = c.decompress().expect("commitment");
            let commitments = [
                (c_point - pc.commit(Scalar::from(u),Scalar::ZERO)).compress(),
                (pc.commit(Scalar::from(v),Scalar::ZERO)-c_point).compress(),
            ];
            let mut vt = transcript(u,v,&c);
            let ok = RangeProof::from_bytes(&wire).and_then(|p|p.verify_multiple(&bp,&pc,&mut vt,&commitments,n)).is_ok();
            let vm = ms(t);
            writeln!(out,"{} {:.6} {:.6} {:.6} {} {:.6}",if ok {"RANGE_VERIFIED"} else {"UNVERIFIED"},cm,pm,vm,wire.len(),ms(total)).unwrap();
        }
        out.flush().unwrap();
    }
}
