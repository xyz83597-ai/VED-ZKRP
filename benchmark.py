#!/usr/bin/env python3
"""Local sequential ECG5000 benchmark. Raw CSV is private lab telemetry."""
import argparse, ctypes, fcntl, os, platform, struct, subprocess, time, csv, json
from pathlib import Path
import numpy as np

clock = time.perf_counter

def ms(t): return (clock()-t)*1000

class Attr(ctypes.Structure):
    _fields_ = [('type',ctypes.c_uint32),('size',ctypes.c_uint32),
                ('config',ctypes.c_uint64),('sample_period',ctypes.c_uint64),
                ('sample_type',ctypes.c_uint64),('read_format',ctypes.c_uint64),
                ('flags',ctypes.c_uint64),('wakeup_events',ctypes.c_uint32),
                ('bp_type',ctypes.c_uint32),('config1',ctypes.c_uint64),
                ('config2',ctypes.c_uint64)]

class Counter:
    def __init__(self,event):
        arch=platform.machine()
        nr=241 if arch=='aarch64' else 364 if arch.startswith('arm') else None
        if nr is None: raise RuntimeError('Run on ARM Coral')
        a=Attr(); a.size=ctypes.sizeof(a)
        if event=='cache-misses': a.type,a.config=0,3
        elif event.startswith('raw:'): a.type,a.config=4,int(event[4:],0)
        else: raise ValueError('event: cache-misses or raw:0xNN')
        a.read_format=3  # enabled and running, non-group
        a.flags=1|(1<<5)|(1<<6) # disabled, exclude kernel/hypervisor
        libc=ctypes.CDLL(None,use_errno=True); libc.syscall.restype=ctypes.c_long
        self.fd=libc.syscall(ctypes.c_long(nr),ctypes.byref(a),ctypes.c_int(0),ctypes.c_int(-1),ctypes.c_int(-1),ctypes.c_ulong(0))
        if self.fd<0:
            e=ctypes.get_errno(); raise OSError(e,os.strerror(e))
        self.prev=(0,0)
    def measure(self, invoke):
        fcntl.ioctl(self.fd,0x2403,0)
        fcntl.ioctl(self.fd,0x2400,0)
        try: invoke()
        finally: fcntl.ioctl(self.fd,0x2401,0)
        h,e,r=struct.unpack('QQQ',os.read(self.fd,24))
        de,dr=e-self.prev[0],r-self.prev[1]; self.prev=(e,r)
        return h, (dr/de if de>0 else 0.0)
    def close(self): os.close(self.fd)

def stats(x):
    x=np.array(x,dtype=float)
    if not len(x): return None
    return dict(n=len(x),mean_ms=float(np.mean(x)),std_ms=float(np.std(x)),median_ms=float(np.median(x)),p95_ms=float(np.percentile(x,95)))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',default='artifacts/ecg5000_float32.tflite')
    ap.add_argument('--benign',default='cache_experiment/benign.npz')
    ap.add_argument('--worker',required=True)
    ap.add_argument('--event',required=True)
    ap.add_argument('--core',type=int,default=2)
    ap.add_argument('--n-cal',type=int,default=500)
    ap.add_argument('--n-test',type=int,default=500)
    ap.add_argument('--repeats',type=int,default=2)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--out',default='results/ved_latency')
    args=ap.parse_args()
    if min(args.n_cal,args.n_test,args.repeats)<1: ap.error('positive sample counts required')
    os.sched_setaffinity(0,{args.core})
    from tflite_runtime.interpreter import Interpreter
    rng=np.random.default_rng(args.seed)
    with np.load(args.benign) as d:
        X=d['X'].astype(np.float32); ids=d['ids'] if 'ids' in d else np.arange(len(X))
    if len(np.unique(ids))!=len(ids): raise ValueError('duplicate sample IDs')
    if args.n_cal+args.n_test>len(X): raise ValueError('not enough distinct benign inputs')
    order=rng.permutation(len(X)); cal=order[:args.n_cal]; test=order[args.n_cal:args.n_cal+args.n_test]
    interpreter=Interpreter(model_path=args.model,num_threads=1); interpreter.allocate_tensors()
    ii=interpreter.get_input_details()[0]['index']; oi=interpreter.get_output_details()[0]['index']
    buffer=np.empty_like(X[:1])
    def prepare(i):
        np.copyto(buffer,X[i:i+1]); interpreter.set_tensor(ii,buffer)
    def output(): return int(interpreter.get_tensor(oi).argmax())
    for i in rng.choice(cal,100): prepare(i); interpreter.invoke(); output()
    ctr=Counter(args.event); worker=None
    try:
        # Fresh single-inference calibration. Do NOT reuse 10-inference mean bounds.
        hs=[]
        for i in cal:
            prepare(i); h,f=ctr.measure(interpreter.invoke); output()
            if f>=.99: hs.append(h)
        if len(hs)!=len(cal): raise RuntimeError('invalid calibration PMU running fractions; rerun')
        u=int(np.floor(np.percentile(hs,2.5))); v=int(np.ceil(np.percentile(hs,97.5)))
        if v-u>2**32-1: raise ValueError('range too wide for 32-bit proof')
        print('Frozen bounds:',u,v,'event:',args.event,flush=True)
        worker=subprocess.Popen([str(Path(args.worker).resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,universal_newlines=True,bufsize=1)
        if worker.stdout.readline().strip()!='READY': raise RuntimeError('worker failed to start')
        def proof(h):
            worker.stdin.write('{} {} {}\n'.format(h,u,v)); worker.stdin.flush()
            a=worker.stdout.readline().split()
            if len(a)!=6: raise RuntimeError('worker error: '+str(a))
            return a[0],float(a[1]),float(a[2]),float(a[3]),int(a[4]),float(a[5])
        # Exclude generator creation and initial proof warm-up from steady-state times.
        for _ in range(3):
            if proof((u+v)//2)[0]!='RANGE_VERIFIED': raise RuntimeError('proof self-test failed')
        if proof(u)[0]!='RANGE_VERIFIED' or proof(v)[0]!='RANGE_VERIFIED': raise RuntimeError('endpoint self-test failed')
        if proof(v+1)[0]!='OUT_OF_RANGE': raise RuntimeError('out-of-range self-test failed')
        prefix=Path(args.out); prefix.parent.mkdir(parents=True,exist_ok=True)
        rows=[]
        for rep in range(args.repeats):
            for i in rng.permutation(test):
                d={'sample_id':int(ids[i]),'rep':rep+1}
                # Three matched modes; randomize order to reduce systematic drift.
                for mode in rng.permutation(['baseline','hpc','ved']):
                    prepare(i); t=clock()
                    if mode=='baseline':
                        interpreter.invoke(); pred=output(); d.update(baseline_ms=ms(t),baseline_pred=pred)
                    else:
                        h,f=ctr.measure(interpreter.invoke); pred=output(); mon=ms(t)
                        if mode=='hpc': d.update(hpc_ms=mon,hpc_running_fraction=f)
                        else:
                            d.update(ved_monitor_ms=mon,h=h,running_fraction=f,ved_pred=pred)
                            if f<.99: verdict,cm,pm,vm,nb,internal='UNVERIFIED',0,0,0,0,0
                            else: verdict,cm,pm,vm,nb,internal=proof(h)
                            d.update(ved_total_ms=ms(t),verdict=verdict,commit_ms=cm,prove_ms=pm,verify_ms=vm,proof_bytes=nb,worker_ms=internal)
                rows.append(d)
            print('Completed repeat',rep+1,flush=True)
        with open(str(prefix)+'.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        valid=[r for r in rows if r['running_fraction']>=.99 and r['hpc_running_fraction']>=.99]
        verified=[r for r in valid if r['verdict']=='RANGE_VERIFIED']; rejected=[r for r in valid if r['verdict']=='OUT_OF_RANGE']
        result={'event':args.event,'lower':u,'upper':v,'n_cal':len(hs),'n_test_distinct':len(test),'repeats':args.repeats,'total_rows':len(rows),'valid_rows':len(valid),'verified':len(verified),'out_of_range':len(rejected),'invalid_or_error':len(rows)-len(verified)-len(rejected),'proof_bytes':sorted(set(r['proof_bytes'] for r in verified)), 'timing':{}}
        for name,group in [('all_valid',valid),('verified_only',verified),('out_of_range_only',rejected)]:
            s={k:stats([r[k] for r in group]) for k in ['baseline_ms','hpc_ms','ved_monitor_ms','ved_total_ms']}
            if group:
                b=s['baseline_ms']['mean_ms']; z=s['ved_total_ms']['mean_ms']; s['slowdown']=z/b; s['overhead_pct']=100*(z-b)/b
                s['paired_extra_ms']=stats([r['ved_total_ms']-r['baseline_ms'] for r in group])
            result['timing'][name]=s
        result['timing']['successful_crypto_only']={k:stats([r[k] for r in verified]) for k in ['commit_ms','prove_ms','verify_ms','worker_ms']}
        result['pred_mismatches']=sum(r['baseline_pred']!=r['ved_pred'] for r in rows)
        with open(str(prefix)+'_summary.json','w') as f: json.dump(result,f,indent=2)
        print(json.dumps(result,indent=2))
    finally:
        ctr.close()
        if worker is not None:
            worker.stdin.close(); worker.wait()
if __name__=='__main__': main()
