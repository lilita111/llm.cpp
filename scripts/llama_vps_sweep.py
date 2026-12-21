#!/usr/bin/env python3
"""Greedy n-dimensional llama.cpp server benchmark; Linux, stdlib only."""
import argparse, csv, fcntl, json, math, os, pathlib, re, shlex, shutil, signal, socket, subprocess, sys, threading, time, urllib.request
from dataclasses import dataclass, asdict, replace

P = argparse.ArgumentParser(description=__doc__)
P.add_argument('--llama', default=None, help='executable path')
P.add_argument('--cli', action='store_true', help='use llama-cli and native timing, without HTTP')
P.add_argument('--model', default='ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M', help='HF repo[:quant]; use same quant throughout')
P.add_argument('--out', default='./sweep-results', help='directory on inference disk')
P.add_argument('--prompt-file', type=pathlib.Path, help='text to split into synthetic historical chat turns')
P.add_argument('--prompt-tokens', type=int, default=120, help='target formatted prompt tokens for short synthetic trials')
P.add_argument('--records', type=int, help='override short token-targeted prompt with N synthetic historical records')
P.add_argument('--predict', type=int, default=32)
P.add_argument('--threads', type=int, default=None, help='fixed generation thread count (-t); defaults to available CPUs')
P.add_argument('-n', '--followups', type=int, default=3, help='number of scored inference runs per configuration (default: 3); with --prefix, prefix preparation is separate from offset and scored requests')
P.add_argument('--run-offset', type=int, default=0, help='execute N unscored requests before the -n scored requests (default: 0)')
P.add_argument('--startup-timeout', type=int, default=1800)
P.add_argument('--request-timeout', type=int, default=10800)
P.add_argument('--finalists', type=int, default=1, help='repeat locked winner N times with restart test; 0 disables')
P.add_argument('--freeze', '--fix', action='append', default=[], metavar='PARAM,VALUE', help='freeze a sweep parameter or forward a fixed llama.cpp flag; repeat --fix=FLAG,VALUE or --fix=FLAG')
rank=P.add_mutually_exclusive_group()
rank.add_argument('--gen-toks', dest='metric', action='store_const', const='gen')
rank.add_argument('--end-to-end', dest='metric', action='store_const', const='latency')
P.set_defaults(metric='gen')
P.add_argument('--prefix', action='store_true', help='gen-toks: one generation + offset and scored cached requests; end-to-end: reuse prefix, or generate and retry')
P.add_argument('--keep-prefixes', action='store_true', help='retain all trial and reference prefixes after the sweep (default: keep only winner)')
P.add_argument('--long-prompt-file', type=pathlib.Path, help='optional longer history text for finalist trials')
P.add_argument('--test-mtp', action='store_true', help='after locking other axes, test native MTP draft lengths if supported by the model')
P.add_argument('--api-key', default=os.environ.get('SWEEP_API_KEY', ''), help='if local build requires auth')
# argparse treats negative-looking values as options. Normalize freeze values
# to --freeze=VALUE so -b,1024 and quoted "-b 1024" both work.
argv=sys.argv[1:]
normalized=[]
i=0
while i<len(argv):
    if argv[i] in ('--freeze','--fix') and i+1<len(argv):
        normalized.append(argv[i]+'='+argv[i+1])
        i+=2
    else:
        normalized.append(argv[i])
        i+=1
a=P.parse_args(normalized)
if a.cli and a.prefix: P.error('--cli cannot verify server disk-prefix reuse; omit --prefix or use server mode')
if (a.threads is not None and a.threads<1) or a.predict<0 or (a.predict==0 and a.metric!='latency') or min(a.prompt_tokens,a.startup_timeout,a.request_timeout)<1 or (a.records is not None and a.records<1) or a.followups<1 or a.run_offset<0 or a.finalists<0: P.error('invalid numeric arguments')
# One sweep per user on this host, even across different output directories.
lock=open(f'/tmp/llama-vps-sweep-{os.getuid()}.lock','a')
try:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:
    P.error('another sweep is already running (or its model process is still alive)')

def stop(signum,frame):
    raise SystemExit(f'sweep interrupted by signal {signum}')
signal.signal(signal.SIGTERM,stop)
exe=pathlib.Path(a.llama or ('./build-cli/bin/llama-cli' if a.cli else './build/bin/llama-server')).expanduser().resolve()
if not exe.is_file() or not os.access(exe,os.X_OK): P.error(f'not executable: {exe}')
base=[str(exe)] + ([] if a.cli or exe.name.startswith('llama-server') else ['serve'])
root=pathlib.Path(a.out).expanduser().resolve()/time.strftime('%Y%m%d-%H%M%S')
root.mkdir(parents=True,exist_ok=False)
references=root/'reference-prefixes'
if a.prefix: references.mkdir()
help_run=subprocess.run(base+['--help'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=60)
help_text=help_run.stdout
(root/'help.txt').write_text(help_text)
for flag in ([] if a.cli else ['--cache-disk','--load-mode','--lazy-mode','--repack',
             '--poll','--poll-batch','--cpu-strict','--cpu-mask',
             '--no-ui','--spec-type','--no-repack',
             '--cache-prompt','--metrics','--no-cont-batching','--timeout'] + (['--spec-draft-n-max'] if a.test_mtp else [])):
    if flag not in help_text: P.error(f'{flag} not found in server --help; see {root}/help.txt')
extra=[]  # --cache-disk enables persistence; do not pass legacy flags
if a.api_key and '--api-key ' in help_text: extra+=['--api-key',a.api_key]
# Only operational arguments are mandatory. Do not impose benchmark tuning defaults.
fixed=(['-hf',a.model] if a.cli else ['-hf',a.model]+(['--cache-disk','./prefixes'] if a.prefix else [])+extra)

# Use all CPUs and scale the initial batch sizes to physical RAM, excluding swap.
# 4 CPUs / 4 GiB => t=tb=4, b=512, ub=128, 
allowed=os.sched_getaffinity(0)
cpus=len(allowed)
threads=a.threads if a.threads is not None else cpus
cpu_mask=format(sum(1 << cpu for cpu in allowed),'x')
mem_kib=int(next(line.split()[1] for line in pathlib.Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemTotal:')))
ram_gib=mem_kib/1048576
# Respect tighter cgroup-v2 memory limits if present.
try:
    cg=next(line.split(':',2)[2] for line in pathlib.Path('/proc/self/cgroup').read_text().splitlines() if line.startswith('0::'))
    p=pathlib.Path('/sys/fs/cgroup')/cg.lstrip('/')
    for parent in [p,*p.parents]:
        if parent==pathlib.Path('/sys/fs'):
            break
        limit=parent/'memory.max'
        if limit.is_file():
            value=limit.read_text().strip()
            if value!='max':
                ram_gib=min(ram_gib,int(value)/1073741824)
except (OSError,StopIteration,ValueError):
    pass

def power2(value,low,high):
    return max(low,min(high,2**round(math.log2(max(1,value)))))

ram_per_cpu=ram_gib/cpus
# Per CPU, at 1 GiB/CPU: 128 batch, 32 microbatch.
# Scale linearly by RAM/CPU and the number of available CPUs; round and cap.
default_b=power2(128*ram_per_cpu*cpus,16,2048)
default_ub=power2(32*ram_per_cpu*cpus,8,512)
batch_values=sorted({max(16,min(2048,default_b*2**i)) for i in [0,1,2]} | {max(16,default_b//2),max(16,default_b//4)})
ubatch_values=sorted({max(8,min(1024,default_ub*2**i)) for i in [0,1,2]} | {max(8,default_ub//2),max(8,default_ub//4)})

def node_cpus(path):
    cpuset=set()
    for item in path.read_text().strip().split(','):
        if not item:
            continue
        bounds=list(map(int,item.split('-')))
        cpuset.update(range(bounds[0],bounds[-1]+1))
    return cpuset

try:
    nodes=sum(bool(node_cpus(p)&allowed) for p in pathlib.Path('/sys/devices/system/node').glob('node*/cpulist'))
except (OSError,ValueError):
    nodes=1
print(f'Target: {cpus} CPUs, {ram_gib:.2f} GiB RAM ({ram_gib/cpus:.2f} GiB/CPU), {nodes} visible NUMA nodes',flush=True)
# Keep warmup policy identical; do not flush system page cache.
@dataclass(frozen=True)
class Config:
    # None means omit the flag and let llama.cpp choose its own default.
    t:int|None=a.threads; tb:int|None=None
    b:int|None=None; ub:int|None=None
    poll:int|None=None; poll_batch:int|None=None; cpu_strict:int|None=None
    numa:str|None=None; draft:int|None=None
    lm:str|None=None; lzm:str|None=None
    ctk:str|None=None; ctv:str|None=None; fa:str|None=None
    ctx:int|None=None; cpu_strict_batch:int|None=None
    repack:int|None=None; cpu_mask:str|None=None
    prio:int|None=None; prio_batch:int|None=None
    warmup:int|None=None; no_host:int|None=None; backend_sampling:int|None=None
    dev:str|None=None

    def args(self):
        result=[]
        values=[('-lm',self.lm),('-lzm',self.lzm),('-ctk',self.ctk),
                ('-ctv',self.ctv),('-fa',self.fa),('-c',self.ctx),
                ('--cpu-strict-batch',self.cpu_strict_batch),
                ('-t',self.t),('-tb',self.tb),('-b',self.b),('-ub',self.ub),
                ('--poll',self.poll),('--poll-batch',self.poll_batch),
                ('--cpu-strict',self.cpu_strict),('--numa',self.numa),
                ('--cpu-mask',self.cpu_mask),('--prio',self.prio),
                ('--prio-batch',self.prio_batch),('-dev',self.dev)]
        for flag,value in values:
            if value is not None:
                result.extend([flag,str(value)])
        if self.warmup is not None:
            result.append('--warmup' if self.warmup else '--no-warmup')
        if self.no_host:
            result.append('--no-host')
        if self.backend_sampling:
            result.append('-bs')
        if self.repack is not None:
            result.append('--repack' if self.repack else '--no-repack')
        if self.draft is not None:
            result.extend(['--spec-type','draft-mtp' if self.draft else 'none'])
            if self.draft:
                result.extend(['--spec-draft-n-max',str(self.draft)])
        return result

# Parse frozen llama.cpp flags once, before constructing the search axes.
# A comma form is safe for argparse: --freeze -b,1024.
# Quoted groups are also accepted: --freeze "(-b 1024 -lm dio)".
freeze_flags={
    '-lm':'lm','--load-mode':'lm','-lzm':'lzm','--lazy-mode':'lzm',
    '-fa':'fa','--flash-attn':'fa','-c':'ctx','--ctx-size':'ctx',
    '-b':'b','--batch-size':'b','-ub':'ub','--ubatch-size':'ub',
    '--poll':'poll','--poll-batch':'poll_batch',
    '--cpu-strict':'cpu_strict','--cpu-strict-batch':'cpu_strict_batch',
    '--numa':'numa','--spec-draft-n-max':'draft',
    '--repack':'repack','--cpu-mask':'cpu_mask',
    '--prio':'prio','--prio-batch':'prio_batch',
    '--warmup':'warmup','--no-warmup':'warmup',
    '--no-host':'no_host','-bs':'backend_sampling','--backend-sampling':'backend_sampling',
    '-ctk':'ctk','--cache-type-k':'ctk','-ctv':'ctv','--cache-type-v':'ctv',
    '-t':'t','--threads':'t',
    '-tb':'tb','--threads-batch':'tb',
    '-dev':'dev','--device':'dev'
}
freeze_values={}
passthrough=[]
for spec in a.freeze:
    spec=spec.strip()
    if spec.startswith('(') and spec.endswith(')'):
        spec=spec[1:-1].strip()
    # Split only the flag/value separator, preserving comma-separated values.
    if ',' in spec and not any(ch.isspace() for ch in spec.split(',',1)[0]):
        parts=list(spec.split(',',1))
    else:
        parts=shlex.split(spec)
    if not parts:
        P.error(f'invalid --freeze {spec!r}')
    i=0
    while i<len(parts):
        flag=parts[i]
        if not flag.startswith('-'):
            P.error(f'expected llama.cpp flag, got {flag!r}')
        if flag not in freeze_flags:
            # Unknown flags are forwarded unchanged; llama.cpp validates them.
            # Use one --fix per unknown flag when its value starts with '-'.
            if flag.split('=',1)[0] in ('--host','--port','--cache-disk','--api-key','-hf','--hf-repo','-m','--model'):
                P.error(f'{flag} is managed by the benchmark')
            passthrough.append(flag)
            i+=1
            if '=' not in flag and i<len(parts) and (not parts[i].startswith('-') or len(parts)==2):
                passthrough.append(parts[i])
                i+=1
            continue
        if i+1>=len(parts):
            P.error(f'{flag} requires a frozen value')
        value=parts[i+1]
        i+=2
        field=freeze_flags[flag]
        old=freeze_values.get(field)
        if old is not None and old!=value:
            P.error(f'conflicting --freeze for {field}: {old!r} versus {value!r}')
        freeze_values[field]=value
fixed+=passthrough
print('Fixed llama.cpp passthrough flags:',shlex.join(passthrough) or 'none',flush=True)
freeze_types={name:(str if name in ('lm','lzm','ctk','ctv','fa','numa','cpu_mask','dev') else int) for name in asdict(Config())}
for field,value in list(freeze_values.items()):
    try:
        freeze_values[field]=freeze_types[field](value)
    except (TypeError,ValueError):
        P.error(f'invalid --freeze value for {field}: {value!r}')
if 'b' in freeze_values and 'ub' in freeze_values and freeze_values['b']<freeze_values['ub']:
    P.error('frozen batch size must be >= frozen microbatch size')
if any(isinstance(value,int) and value<0 for value in freeze_values.values()):
    P.error('frozen numeric values cannot be negative')
if any(freeze_values.get(field) == 0 for field in ('b','ub','ctx','t','tb')):
    P.error('frozen batch, microbatch, context, and thread counts must be positive')
frozen_base=replace(Config(),**freeze_values)
# The first measured trial MUST be native defaults plus --threads and --fix only.
# Infrastructure arguments (-hf, server host/port and optional prefix storage)
# are kept separate from llama.cpp tuning flags.
expected_baseline=replace(Config(),**freeze_values)
assert frozen_base==expected_baseline
assert frozen_base.args()==Config(**{**asdict(Config()),**freeze_values}).args()
print('Frozen parameters:',freeze_values if freeze_values else 'none',flush=True)
print('Baseline tuning flags:',shlex.join(passthrough+frozen_base.args()) or '(llama.cpp defaults)',flush=True)

def throughput(cold,warm):
    n=cold['generated']; m=a.followups*warm['generated']
    if a.metric=='effective':
        value=(n+m)/(cold['wall_s']+a.followups*warm['wall_s'])
    elif a.metric=='prompt':
        value=float(cold['prompt_tps'])
    else:
        value=(n+m)/(n/float(cold['gen_tps'])+(m/float(warm['gen_tps']) if m else 0))
    if not math.isfinite(value) or value<=0:
        raise RuntimeError('invalid throughput')
    return value

def make_prompt():
    return ('Review the following historical engineering records. Identify patterns and preserve relevant details.\n'+ '\n'.join(f'Record {i:05d}: subsystem {i%19}, observed latency {(i*37)%997} ms, checksum {i*2654435761%4294967296:08x}; inspect the memory budget, cache locality, and storage queue before selecting a corrective action.' for i in range(a.records))+'\nWrite a numbered technical summary of the records above.\n')
short_mode=a.prompt_file is None and a.records is None
prompt=a.prompt_file.read_text() if a.prompt_file else (make_prompt() if a.records is not None else None)
long_prompt=a.long_prompt_file.read_text() if a.long_prompt_file else prompt
if prompt is not None: (root/'prompt.txt').write_text(prompt)
if a.long_prompt_file: (root/'long-prompt.txt').write_text(long_prompt)
(root/'hardware.json').write_text(json.dumps({'cpus':cpus,'ram_gib':ram_gib,'ram_per_cpu':ram_gib/cpus,'baseline':asdict(Config()),'freeze_specs':a.freeze},indent=2)+'\n')
for name,cmd in [('cpu',['lscpu']),('memory',['free','-h']),('mount',['findmnt','-T',str(root)]),('disks',['lsblk','-o','NAME,SIZE,TYPE,FSTYPE,MOUNTPOINTS']),('swap',['swapon','--show']),('version',[str(exe),'--version'])]:
    try: (root/(name+'.txt')).write_text(subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=30).stdout)
    except (OSError,subprocess.TimeoutExpired): pass

def keyvals(path):
    try:
        return {k.rstrip(':'):int(v.split()[0]) for line in pathlib.Path(path).read_text().splitlines() if len(parts:=line.split(maxsplit=1))==2 for k,v in [parts] if v.split() and v.split()[0].isdigit()}
    except OSError: return {}

def vm(): return keyvals('/proc/vmstat')
class Monitor:
    def __init__(self,pid):
        self.pid=pid; self.stop=threading.Event(); self.rss=0; self.swap=0; self.read=0; self.maj=0
        self.worker=threading.Thread(target=self.loop,daemon=True); self.worker.start()
    def sample(self):
        s=keyvals(f'/proc/{self.pid}/status'); self.rss=max(self.rss,s.get('VmHWM',0),s.get('VmRSS',0)); self.swap=max(self.swap,s.get('VmSwap',0)); self.read=max(self.read,keyvals(f'/proc/{self.pid}/io').get('read_bytes',0))
        try: self.maj=max(self.maj,int(pathlib.Path(f'/proc/{self.pid}/stat').read_text().rsplit(')',1)[1].split()[9]))
        except (OSError,ValueError,IndexError): pass
    def loop(self):
        while not self.stop.is_set(): self.sample(); self.stop.wait(0.5)
    def finish(self): self.stop.set(); self.worker.join(); self.sample()

def freeport():
    with socket.socket() as s: s.bind(('127.0.0.1',0)); return s.getsockname()[1]

def request(port,path,data=None,timeout=5):
    headers={'Content-Type':'application/json'}
    if a.api_key: headers['Authorization']='Bearer '+a.api_key
    r=urllib.request.Request(f'http://127.0.0.1:{port}{path}',data=None if data is None else json.dumps(data).encode(),headers=headers)
    with urllib.request.urlopen(r,timeout=timeout) as resp: return json.load(resp)

def history(text):
    # Use real chat messages to exercise prefix reuse.
    # Use identical historical content and fixed replies for every trial.
    messages=[{'role':'system','content':'You are a technical assistant. Preserve relevant engineering details.'}]
    for i in range(0,len(text),1000):
        messages.extend([{'role':'user','content':text[i:i+1000]},
                         {'role':'assistant','content':'Recorded these engineering observations on cache locality, storage latency and memory pressure.'}])
    messages.append({'role':'user','content':'Write a detailed summary of the engineering records, focusing on disk I/O, cache and memory.'})
    return messages

short_history=None
def calibrated_history(port):
    global short_history
    if short_history is not None:
        return short_history
    # Calibrate once against the actual chat template and model vocabulary.
    # Keep the exact same formatted input for all subsequent trials.
    def candidate(n):
        return [
            {'role':'system','content':'You are a technical assistant.'},
            {'role':'user','content':'A server reads model weights from storage. RAM is limited.'+(' Cache' * n)},
            {'role':'assistant','content':'Monitor disk reads and memory pressure.'},
            {'role':'user','content':'Explain the bottleneck and suggest a practical improvement.'}]
    def count(messages):
        rendered=request(port,'/apply-template',{'messages':messages},30)['prompt']
        return len(request(port,'/tokenize',{'content':rendered,'add_special':True,'parse_special':True},30)['tokens'])
    lo=0
    hi=max(1,a.prompt_tokens)
    best=candidate(0)
    size=count(best)
    if size>a.prompt_tokens:
        raise RuntimeError(f'chat template and minimal messages require {size} tokens; increase --prompt-tokens')
    while lo<=hi:
        mid=(lo+hi)//2
        messages=candidate(mid)
        n=count(messages)
        if n<=a.prompt_tokens:
            best,size=messages,n
            lo=mid+1
        else:
            hi=mid-1
    short_history=best
    (root/'prompt.json').write_text(json.dumps(best,indent=2)+'\n')
    (root/'prompt-token-count.txt').write_text(str(size)+'\n')
    print(f'Calibrated cold prompt: {size} formatted tokens (target {a.prompt_tokens})',flush=True)
    return short_history

def followup(p):
    return p+[{'role':'assistant','content':'The bottleneck is storage latency and memory pressure.'},
              {'role':'user','content':'Give a practical recommendation.'}]

def complete(port,p,cache=True,predict=None):
    predict=a.predict if predict is None else predict
    start=time.monotonic(); r=request(port,'/v1/chat/completions',{'messages':p,'max_tokens':predict,'temperature':0,'seed':42,'cache_prompt':cache,'ignore_eos':True,'stream':False},a.request_timeout); wall=time.monotonic()-start
    t=r.get('timings') or {}; n=t.get('predicted_n',(r.get('usage') or {}).get('completion_tokens'))
    if 'error' in r or not isinstance(n,int) or n!=predict: raise RuntimeError(f'incomplete generation: predicted={n}, expected={predict}, error={r.get("error")}, truncated={r.get("truncated")}')
    if r.get('truncated'): raise RuntimeError('prompt truncated')
    cached=t.get('cache_n',r.get('tokens_cached')) or 0
    return {'wall_s':round(wall,3),'prompt_n':t.get('prompt_n'),'prompt_tps':t.get('prompt_per_second'),'gen_tps':t.get('predicted_per_second'),'generated':n,'cached_n':cached,'prefix_used':bool(cached)},r

def cli_session(cfg,folder,tag,requests):
    if len(requests)>1:
        all_results=[]; all_stats=[]
        for index,item in enumerate(requests):
            result,stats=cli_session(cfg,folder,f'{tag}-{index}',[item])
            all_results.extend(result); all_stats.append(stats)
        return all_results,{'startup_s':None,'process_wall_s':sum(x['process_wall_s'] for x in all_stats)}
    label,p=requests[0]
    if p is None:
        p='A server reads model weights from storage. RAM is limited. '+('Cache locality matters. '*max(1,a.prompt_tokens//6))+' Explain the bottleneck.'
    else:
        p='\n'.join(m['role']+': '+m['content'] for m in p)
    cmd=base+fixed+cfg.args()+['-p',p,'-n',str(a.predict),'--ignore-eos']
    (folder/(tag+'.command')).write_text(shlex.join(cmd)+'\n')
    start=time.monotonic()
    with (folder/(tag+'.log')).open('w') as log:
        proc=subprocess.Popen(cmd,cwd=folder,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            proc.wait(timeout=a.startup_timeout+a.request_timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL); proc.wait()
            raise TimeoutError('CLI process exceeded startup + request timeout')
    output=(folder/(tag+'.log')).read_text(errors='replace')
    if proc.returncode:
        raise RuntimeError(f'CLI exited {proc.returncode}; see {tag}.log')
    def timing(kind):
        pattern=r'(?:llama_perf_context_print|llama_print_timings):\s*'+kind+r'\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens?\s*\(\s*([\d.]+)\s*tokens? per second'
        matches=re.findall(pattern,output)
        if not matches:
            raise RuntimeError(f'CLI {kind} timing missing; see {tag}.log')
        ms,n,tps=matches[-1]
        return float(ms)/1000,int(n),float(tps)
    prompt_s,prompt_n,prompt_tps=timing('prompt eval time')
    gen_s,n,gen_tps=timing('eval time')
    if n not in (a.predict,a.predict-1):
        raise RuntimeError(f'CLI reported {n} eval tokens, expected {a.predict} or {a.predict-1}')
    result={'wall_s':round(prompt_s+gen_s,3),'process_wall_s':round(time.monotonic()-start,3),
            'prompt_n':prompt_n,'prompt_tps':prompt_tps,'gen_tps':gen_tps,'generated':a.predict,'cached_n':0,'prefix_used':False}
    (folder/(label+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    return [result],{'startup_s':None,'process_wall_s':result['process_wall_s']}

def session(cfg,folder,tag,requests):
    if a.cli: return cli_session(cfg,folder,tag,requests)
    port=freeport(); cmd=base+fixed+cfg.args()+['--host','127.0.0.1','--port',str(port)]
    # Do not print secrets into benchmark artifacts.
    safe=cmd.copy()
    if '--api-key' in safe: safe[safe.index('--api-key')+1]='REDACTED'
    (folder/(tag+'.command')).write_text(shlex.join(safe)+'\n')
    before=vm(); start=time.monotonic(); results=[]
    with (folder/(tag+'.log')).open('w') as log:
        proc=subprocess.Popen(cmd,cwd=folder,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
        mon=Monitor(proc.pid)
        try:
            while True:
                if proc.poll() is not None: raise RuntimeError(f'server exited {proc.returncode}; see {tag}.log')
                if time.monotonic()-start>a.startup_timeout: raise TimeoutError('server startup timeout')
                try:
                    if request(port,'/health').get('status')=='ok': break
                except (OSError,ValueError): pass
                time.sleep(0.25)
            startup=time.monotonic()-start
            for label,p in requests:
                if p is None:
                    p=calibrated_history(port)
                metrics,raw=complete(port,p,cache=a.prefix,predict=None)
                results.append(metrics)
                (folder/(label+'.json')).write_text(json.dumps(raw,indent=2))
                if label.startswith('measure-'):
                    index=int(label.rsplit('-',1)[1])
                    hit=('prefix hit' if metrics['prefix_used'] else 'prefix miss') if a.prefix else 'prefix disabled'
                    excluded=' | excluded' if index<=a.run_offset else ''
                    print(f'  RUN {index}/{a.run_offset+a.followups}: {metrics["gen_tps"]:.2f} tok/s | {metrics["wall_s"]:.3f}s | {hit}{excluded}',flush=True)
                else:
                    print(f'  PREFIX: {label} | {metrics["wall_s"]:.3f}s',flush=True)
        except Exception:
            if proc.poll()==-signal.SIGKILL:
                raise SweepKilled('server received SIGKILL; check kernel OOM log') from None
            raise
        finally:
            mon.finish()
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try: proc.wait(timeout=30)
                except subprocess.TimeoutExpired: os.killpg(proc.pid,signal.SIGKILL); proc.wait()
    after=vm(); pagesize=os.sysconf('SC_PAGE_SIZE')
    return results,{'startup_s':round(startup,3),'peak_rss_mib':round(mon.rss/1024,1),'peak_swap_mib':round(mon.swap/1024,1),'read_mib':round(mon.read/1048576,1),'major_faults':mon.maj,'system_swapin_mib':round((after.get('pswpin',0)-before.get('pswpin',0))*pagesize/1048576,1),'system_swapout_mib':round((after.get('pswpout',0)-before.get('pswpout',0))*pagesize/1048576,1)}

class SweepKilled(RuntimeError): pass

rows=[]; seen={}; seen_argv={}

def effective_key(cfg):
    return tuple(fixed+cfg.args())
reuse_dir=root/'reusable-prefix'
reuse_key=None
def compatibility_key(cfg):
    return (cfg.lm,cfg.lzm,cfg.fa,cfg.ctx,cfg.ctk,cfg.ctv,cfg.draft,cfg.repack,cfg.no_host,cfg.backend_sampling)
def has_prefix(path):
    return path.is_dir() and any(p.is_file() for p in path.rglob('*'))
def old_prefixes(cfg):
    # Older sweeps stored snapshots under reference-prefixes without a
    # per-trial command file. Offer them for restoration, not regeneration.
    # A failed restore is handled by the normal regeneration fallback.
    for previous in sorted(root.parent.iterdir(),reverse=True):
        if previous==root or not previous.is_dir(): continue
        for base in (previous/'reference-prefixes',previous/'reusable-prefix'):
            if has_prefix(base):
                yield base
            if base.is_dir():
                for candidate in sorted(base.iterdir(),reverse=True):
                    if candidate.is_dir() and has_prefix(candidate):
                        yield candidate
        csv_path=previous/'results.csv'
        if csv_path.is_file():
            try:
                with csv_path.open(newline='') as handle:
                    trials=list(csv.DictReader(handle))
                for trial in reversed(trials):
                    name=trial.get('trial','')
                    if name and name not in ('.','..') and pathlib.Path(name).name==name:
                        candidate=previous/name/'prefixes'
                        if has_prefix(candidate):
                            yield candidate
            except (OSError,csv.Error):
                pass
def copy_prefix(src,dst):
    # Copy-on-write where supported; never hardlink mutable cache files.
    subprocess.run(['cp','-a','--reflink=auto',str(src)+'/.',str(dst)],
                   check=True)


def save():
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (root/'results.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)

def run(cfg,stage,final=False):
    key=effective_key(cfg)
    if not final and key in seen_argv:
        row=seen_argv[key]
        seen[cfg]=row
        print(f'  REUSE {stage}: {row["trial"]} ({row["status"]}) | {shlex.join(cfg.args()) or "defaults"}',flush=True)
        return row
    folder=root/f'{len(rows)+1:03d}-{stage}'; folder.mkdir(); (folder/'prefixes').mkdir()
    p=long_prompt if final else prompt
    p=history(p) if p is not None else None
    q=followup(p) if p is not None else None
    row={'trial':folder.name,'stage':stage,**asdict(cfg),'status':'failed','score_s':None}
    print(f'[{folder.name}] {shlex.join(cfg.args()) or "(llama.cpp defaults)"}',flush=True)
    if stage=='baseline' and cfg!=frozen_base:
        raise RuntimeError('baseline unexpectedly contains sweep tuning flags')
    try:
        cache=folder/'prefixes'
        cold=[]
        if a.prefix:
            # Prefix preparation plus offset and scored cached requests,
            # irrespective of whether the metric is generation or end-to-end.
            global reuse_key
            source=(reuse_dir if reuse_key==compatibility_key(cfg) and has_prefix(reuse_dir) else next(old_prefixes(cfg),None))
            compatible=source is not None
            row['prefix_source']=str(source) if compatible else None
            row['prefix_candidates']=int(compatible)
            row['prefix_invalid_count']=0
            if compatible:
                copy_prefix(source,cache)
                print(f'  PREFIX: restored candidate {source}',flush=True)
                cold=[]; initial_stats={'reused_seed':True}
            else:
                cold,initial_stats=session(cfg,folder,'generate-prefix',[('prefix-generation',p)])
            rr,mm=session(cfg,folder,'restored-prefix',
                          [(f'measure-{i+1}',p) for i in range(a.run_offset+a.followups)])
            if any(not x['prefix_used'] for x in rr) and compatible:
                row['prefix_invalid_count']+=1
                shutil.rmtree(cache,ignore_errors=True)
                cache.mkdir()
                cold,initial_stats=session(cfg,folder,'regenerate-prefix',[('prefix-generation',p)])
                rr,mm=session(cfg,folder,'retry-restored-prefix',[(f'measure-{i+1}',p) for i in range(a.run_offset+a.followups)])
                compatible=False
            if any(not x['prefix_used'] for x in rr):
                row['prefix_invalid_count']+=1
                raise RuntimeError('prefix restoration failed in a scored request')
            if not any(x.is_file() for x in cache.rglob('*')):
                raise RuntimeError('server produced no disk prefix')
            if a.keep_prefixes:
                ref=references/f'{len(rows)+1:03d}'
                shutil.copytree(cache,ref)
                row['reference_created']=ref.name
            row['prefix_status']='reused' if compatible else 'generated-and-restored'
            if not a.keep_prefixes:
                shutil.rmtree(reuse_dir,ignore_errors=True)
                copy_prefix(cache,reuse_dir)
                reuse_key=compatibility_key(cfg)
            row['warmup']=json.dumps(cold[0] if cold else None)
            row['warmup_stats']=json.dumps(initial_stats)
        else:
            rr,mm=session(cfg,folder,'initial',
                          [(f'measure-{i+1}',p) for i in range(a.run_offset+a.followups)])
            row['prefix_status']='disabled'
            row['prefix_source']=None
            row['prefix_candidates']=0
            row['prefix_invalid_count']=0
        row['prefix_attempts']=json.dumps([{'source':row['prefix_source'],'valid':compatible}] if a.prefix and row.get('prefix_candidates') else [])
        expected=a.run_offset+a.followups
        if len(rr)!=expected:
            raise RuntimeError(f'expected {expected} measurements, got {len(rr)}')
        row['all_runs']=json.dumps(cold+rr)
        row['run_offset']=a.run_offset
        row['excluded_runs']=json.dumps(rr[:a.run_offset])
        rr=rr[a.run_offset:]
        row['measurements']=json.dumps(rr)
        row['prefix_used_count']=sum(bool(x['prefix_used']) for x in rr)
        row['measurement_count']=len(rr)
        row['wall_s_samples']=json.dumps([x['wall_s'] for x in rr])
        row['gen_tps_samples']=json.dumps([x['gen_tps'] for x in rr])
        for prefix,values in [('request',rr[0]),('initial',mm)]:
            row.update({prefix+'_'+k:v for k,v in values.items()})
        row['score_s']=sum(x['wall_s'] for x in rr)/len(rr)
        row['objective_tps']=(sum(float(x['gen_tps']) for x in rr)/len(rr)) if a.predict else None
        row['objective']=(-row['score_s'] if a.metric=='latency' else row['objective_tps'])
        if row['objective'] is None or not math.isfinite(row['objective']):
            raise RuntimeError('invalid objective')
        row['status']='ok'; print(f'  MEAN: {row["objective_tps"] if row["objective_tps"] is None else format(row["objective_tps"], ".2f")} tok/s | {row["score_s"]:.3f}s | prefix={row["prefix_status"]}',flush=True)
    except SweepKilled as e:
        row['error']=str(e); print('  ABORT:',e,flush=True)
        raise
    except Exception as e: row['error']=str(e); print('  FAILED:',e,flush=True)
    finally:
        # Clean each trial immediately, including failures and Ctrl-C.
        if not a.keep_prefixes:
            shutil.rmtree(folder/'prefixes',ignore_errors=True)
        rows.append(row); save()
    if not final:
        seen[cfg]=row
        seen_argv[key]=row
    return row

def search(current, axes, measure, lookup, on_lock):
    """Sweep every remaining axis at the current incumbent, lock one winner.
    Reuse identical measurements; never change a previously locked axis.
    """
    remaining=dict(axes)
    measure(current,'baseline')
    round_no=0
    while remaining:
        round_no+=1
        started=time.monotonic()
        fresh=reused=failed=0
        print(f'ROUND {round_no}: {len(remaining)} axes; incumbent={shlex.join(current.args()) or "defaults"}',flush=True)
        choices=[]
        for name,make in remaining.items():
            candidates=list(dict.fromkeys([current]+make(current)))
            for cfg in candidates:
                cached=effective_key(cfg) in seen_argv
                row=measure(cfg,'probe-'+name)
                reused+=int(cached)
                fresh+=int(not cached)
                failed+=int(row['status']!='ok')
            valid=[c for c in candidates if lookup(c)['status']=='ok']
            if not valid:
                continue
            win=max(valid,key=lambda c:lookup(c)['objective'])
            scores=[lookup(c)['objective'] for c in valid]
            choices.append((name,win,max(scores),max(scores)-min(scores)))
        print(f'ROUND {round_no} SUMMARY: RUN={fresh} REUSE={reused} FAILED={failed} (including reused failures); elapsed={time.monotonic()-started:.3f}s',flush=True)
        if not choices:
            raise RuntimeError('No successful configuration; see trial logs')
        # All axes have the same incumbent. Highest throughput wins;
        # if tied, prefer the axis with greatest measured sensitivity.
        name,win,score,spread=max(choices,key=lambda x:(x[2],x[3]))
        current=win
        del remaining[name]
        on_lock(name,current,score,spread,len(remaining))
    return current

# A batch must be at least as large as its microbatch. Once an axis
# is locked, later axes may only choose compatible values.
axes={
    'lm':lambda c:[replace(c,lm=v) for v in ['none','mmap','dio'] if c.lzm in (None,'off') or v=='mmap'],
    'lzm':lambda c:[replace(c,lzm=v) for v in (['off','auto','on'] if c.lm=='mmap' else ['off'])],
    'fa':lambda c:[replace(c,fa=v) for v in ['on','off','auto'] if v!='off' or c.ctv=='f16'],
    'cpu_strict_batch':lambda c:[replace(c,cpu_strict_batch=v) for v in [0,1]],
    'ctx':lambda c:[replace(c,ctx=v) for v in [8192,32768,65536,131072,512000]],
    'b':lambda c:[replace(c,b=b) for b in batch_values if c.ub is None or b>=c.ub],
    'ub':lambda c:[replace(c,ub=u) for u in ubatch_values if c.b is None or u<=c.b],
    'poll':lambda c:[replace(c,poll=v) for v in [0,25,50,100]],
    'poll_batch':lambda c:[replace(c,poll_batch=v) for v in [0,1]],
    'cpu_strict':lambda c:[replace(c,cpu_strict=v) for v in [0,1]],
    'repack':lambda c:[replace(c,repack=v) for v in [0,1]],
    'cpu_mask':lambda c:[replace(c,cpu_mask=v) for v in [cpu_mask]],
    'prio':lambda c:[replace(c,prio=v) for v in [0,1,2]],
    'prio_batch':lambda c:[replace(c,prio_batch=v) for v in [0,1,2]],
    'warmup':lambda c:[replace(c,warmup=v) for v in [0,1]],
    'no_host':lambda c:[replace(c,no_host=v) for v in [0,1]],
    'backend_sampling':lambda c:[replace(c,backend_sampling=v) for v in [0,1]],
}
if nodes>1 and '--numa' in help_text:
    axes['numa']=lambda c:[replace(c,numa=v) for v in ['default','distribute','isolate']]
# Native MTP is a separate opt-in experiment after the main axes are locked.
for frozen_axis in freeze_values:
    axes.pop(frozen_axis,None)
axis_count=len(axes)+int(a.test_mtp and 'draft' not in freeze_values)
locks=[]
def on_lock(name,cfg,score,spread,remaining):
    record={'axis':name,'value':getattr(cfg,name),'objective':score,
            'spread':spread,'remaining':axis_count-len(locks)-1,'config':asdict(cfg)}
    locks.append(record)
    (root/'locks.json').write_text(json.dumps(locks,indent=2)+'\n')
    print(f'LOCK {len(locks)}/{axis_count}: {name}={record["value"]} '
          f'-> {score:.3f} ({a.metric} objective); {record["remaining"]} axes left',flush=True)

try:
    ctx_axis=axes.pop('ctx',None)
    winner=search(frozen_base,axes,run,seen.__getitem__,on_lock)
    if a.test_mtp and 'draft' not in freeze_values:
        winner=search(winner,{'draft':lambda c:[replace(c,draft=v) for v in [0,1,2,3,4,6,8]]},run,seen.__getitem__,on_lock)
    if ctx_axis is not None:
        winner=search(winner,{'ctx':ctx_axis},run,seen.__getitem__,on_lock)
except RuntimeError as e:
    raise SystemExit(f'{e}. Results: {root}') from e
# Retest only the fully locked configuration; an earlier candidate may
# violate later locks. A longer validation prompt is optional.
wr=seen[winner]
validation=[run(winner,'validation',True) for _ in range(a.finalists)]
valid=[r for r in validation if r['status']=='ok']
if len(valid)!=len(validation):
    print('WARNING: winner failed at least one validation run; inspect logs.',flush=True)
# Preserve fixed flags; omit credentials, benchmark host and port.
clean=fixed.copy()
if '--api-key' in clean:
    i=clean.index('--api-key'); del clean[i:i+2]
args=clean+winner.args()
if a.cli: args+=['-p','<PROMPT>','-n',str(a.predict),'--ignore-eos']
# Shell-quote the complete argv without assuming flag arity.
command=shlex.join(base+args)
(root/'winner.txt').write_text(command+'\n')
(root/'winner.json').write_text(json.dumps({'metric':a.metric,'winner':wr,'locks':locks,'validation':validation},indent=2)+'\n')
# Generate an idempotent systemd installer using the measured winner.
# Never install automatically: the user must explicitly execute this script.
if not a.cli:
    service_name='llama-benchmark.service'
    service_args=base+clean+winner.args()
    # Use an absolute persistent prefix path, never the benchmark's relative
    # ./prefixes directory (which is relative to the service working directory).
    service_dir=pathlib.Path(a.out).expanduser().resolve()/'systemd'
    service_dir.mkdir(parents=True,exist_ok=True)
    if a.prefix:
        for idx in range(len(service_args)-1):
            if service_args[idx]=='--cache-disk':
                service_args[idx+1]=str(service_dir/'prefixes')
                break
    service_args+=['--host','127.0.0.1','--port','8080']
    # systemd's ExecStart has its own quoting rules; escape percent expansion.
    def systemd_arg(value):
        return json.dumps(str(value).replace('%','%%'))
    exec_line=' '.join(systemd_arg(x) for x in service_args)
    unit=('[Unit]\nDescription=llama.cpp benchmark-selected inference server\n'
          'After=network.target\n\n[Service]\nType=simple\n'
          'User='+str(os.getuid())+'\n'
          'WorkingDirectory='+str(exe.parent)+'\n'
          'ExecStart='+exec_line+'\n'
          'Restart=on-failure\nRestartSec=5\n'
          'TimeoutStopSec=45\n'
          '[Install]\nWantedBy=multi-user.target\n')
    installer=('#!/usr/bin/env bash\nset -euo pipefail\n'
               'if [[ $(id -u) -ne 0 ]]; then echo "Run with sudo: sudo bash $0" >&2; exit 1; fi\n'
               'unit=/etc/systemd/system/'+service_name+'\n'
               'install -d -m 0755 '+shlex.quote(str(service_dir))+'\n'
               + ('install -d -m 0755 '+shlex.quote(str(service_dir/'prefixes'))+'\n' if a.prefix else '')
               +'cat > "$unit" <<'+"'LLAMA_SYSTEMD_UNIT'"+'\n'
               +unit+'LLAMA_SYSTEMD_UNIT\n'
               'systemctl daemon-reload\n'
               'systemctl enable '+service_name+'\n'
               'systemctl restart '+service_name+'\n'
               'systemctl --no-pager status '+service_name+' || true\n')
    installer_path=root/'init_systemd.sh'
    installer_path.write_text(installer)
    installer_path.chmod(0o755)
    print(f'Systemd installer: {installer_path}',flush=True)

# Prefix snapshots are deleted per trial unless --keep-prefixes is set.
if a.prefix:
    if not a.keep_prefixes:
        shutil.rmtree(reuse_dir,ignore_errors=True)
    print(f'Prefix retention: {"all trial snapshots" if a.keep_prefixes else "none (cleaned after each trial)"}',flush=True)
print('\nWINNER (greedy search; not an exhaustive global optimum):',flush=True)
print(f'{wr["objective"]:.3f} ({a.metric} objective)\n{command}\nResults: {root}',flush=True)
