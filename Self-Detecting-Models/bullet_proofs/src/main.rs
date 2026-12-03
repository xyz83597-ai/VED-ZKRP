use bulletproofs::RangeProof;
use bulletproofs::BulletproofGens;
use bulletproofs::PedersenGens;
use curve25519_dalek::scalar::Scalar;
use merlin::Transcript;
use rand::rngs::OsRng;
use std::time::Instant;

fn main() {

    let lower_bound: u64 = 21935373;
    let upp_bound: u64 = 46318399;

    let inp_value: u64 = 21935379;                 // secret value to check the range for
    let upper_bound_bits = 32;              // Upper bound bits i.e., the range is from [0,...2^32-1]
    // let upper_bound_bits: usize = 32;


    if inp_value < lower_bound {
        println!("Proof generation failed");
        return;
    } 
        
    
    let value: u64 = ((inp_value - lower_bound) as u128 * (1u128 << 32) / (upp_bound - lower_bound) as u128) as u64;
    
    

    let pc_gens = PedersenGens::default();
    let bp_gens = BulletproofGens::new(upper_bound_bits, 1);
    let blinding = Scalar::random(&mut OsRng);

   
    let mut prover_transcript = Transcript::new(b"MY_DOMAIN");
    let (proof, committed_value) = RangeProof::prove_single(
        &bp_gens,
        &pc_gens,
        &mut prover_transcript,
        value,
        &blinding,
        upper_bound_bits,
    ).expect("Proof generation failed");

    println!("Proof generated!");

    // Measure verification time
    let mut verifier_transcript = Transcript::new(b"MY_DOMAIN");
    let start = Instant::now();

    let result = proof.verify_single(
        &bp_gens,
        &pc_gens,
        &mut verifier_transcript,
        &committed_value,
        upper_bound_bits,
    );

    let duration = start.elapsed();

   
    match result {
        Ok(_) => println!("Proof is valid: value ∈ [0, 2^{})", upper_bound_bits),
        Err(e) => println!("Invalid proof: {:?}", e),
    }

    println!("Verification time: {:.4?}", duration);
    println!("Proof size: {} bytes", proof.to_bytes().len());
}
