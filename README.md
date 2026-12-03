VED local sequential latency benchmark (not production attestation)

1. Extract into /mnt/sdcard/VERA/ecg5000_hpc/ved_latency_benchmark.
2. Build on Coral: cd ved_latency_benchmark && cargo build --release
3. From /mnt/sdcard/VERA/ecg5000_hpc, activate existing venv and run:
   python3 ved_latency_benchmark/benchmark.py --worker ved_latency_benchmark/target/release/ved_latency_benchmark --event cache-misses --n-cal 500 --n-test 100 --repeats 1 --out results/ved_latency_pilot
4. If pilot works, use --n-test 500 --repeats 2 --out results/ved_latency_final.
   For a different calibrated counter specify e.g. --event raw:0x04 (architectural L1D_CACHE, verify support on your PMU); do not mix counter types in comparisons.

Dependencies: Rust toolchain with Cargo and crates access/cache; Python numpy and tflite_runtime; permitted perf_event_open. Run with the same CPU frequency/governor as prior experiments, and document it. No sudo or key provisioning is performed by the scripts. Counter is opened for calling thread, interpreter num_threads=1, pinned to chosen CPU. A persistent Rust worker inherits CPU affinity. Input copying/set_tensor is outside the timed region for all modes; inference and argmax are included; VED total includes counter read, local IPC, proof generation and local verification. Worker initialization and warmup excluded. No network, A71CH, OP-TEE, nonce or authentication implemented. No claim of measurement authenticity. Private laboratory logs contain raw HPC; do not publish them as verifier evidence.

The old proof uses single-value scaling. This benchmark uses a DIFFERENT, exact inclusive integer range encoding: h-u and v-h, with an aggregated 32-bit range proof and complementary blindings r,-r; verifier derives commitments from C_h. Bound width must fit 32 bits. Proof size and timings must be newly measured. The same process executes prover and verifier for benchmarking; production must isolate private inputs. OUT_OF_RANGE means no positive proof was produced, not a cryptographic proof of adversarial input. UNVERIFIED denotes measurement/proof failure. RANGE_VERIFIED means only range membership. These are benign-only latency tests, not detection or attack robustness evaluation. Calibration uses distinct benign IDs and single counter readings; held-out repetitions are not independent unique inputs. Results are descriptive and not a cross-session robustness test. Pipelined execution is not measured. Successful proof latency is reported separately so skipped proofs do not make the protocol appear faster.

Python syntax checked, Rust API checked against bulletproofs 5 documentation, not compiled or executed on Coral in this environment.
