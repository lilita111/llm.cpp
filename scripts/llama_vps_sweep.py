#!/usr/bin/env python3
"""Greedy n-dimensional llama.cpp server benchmark; Linux, stdlib only."""
import argparse, csv, json, math, os, pathlib, shlex, shutil, signal, socket, subprocess, threading, time, urllib.request
from dataclasses import dataclass, asdict, replace

P = argparse.ArgumentParser(description=__doc__)
P.add_argument('--llama', default='./build/bin/llama', help='llama executable (or llama-server)')
P.add_argument('--model', default='ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M', help='HF repo[:quant]; use same quant throughout')
P.add_argument('--out', default='./sweep-results', help='directory on inference disk')
P.add_argument('--prompt-file', type=pathlib.Path, help='real conversation or text; raw completion prompt')
P.add_argument('--records', type=int, default=240, help='synthetic prompt records, if no prompt file')
P.add_argument('--predict', type=int, default=96)
P.add_argument('--followups', type=int, default=3, help='weight assigned to one measured follow-up')
P.add_argument('--startup-timeout', type=int, default=1800)
P.add_argument('--request-timeout', type=int, default=10800)
P.add_argument('--finalists', type=int, default=1, help='repeat locked winner N times with restart test; 0 disables')
P.add_argument('--metric', choices=['gen','effective','prompt'], default='gen', help='maximise generated tokens/s, end-to-end output tokens/s, or cold prompt tokens/s')
P.add_argument('--keep-prefixes', action='store_true', help='retain each trial cache; can consume many GiB')
P.add_argument('--long-prompt-file', type=pathlib.Path, help='optional longer raw prompt for finalist trials')
P.add_argument('--api-key', default=os.environ.get('SWEEP_API_KEY', ''), help='if local build requires auth')
a=P.parse_args()
if min(a.records,a.predict,a.startup_timeout,a.request_timeout)<1 or min(a.followups,a.finalists)<0: P.error('invalid numeric arguments')
exe=pathlib.Path(a.llama).expanduser().resolve()
if not exe.is_file() or not os.access(exe,os.X_OK): P.error(f'not executable: {exe}')
base=[str(exe)] + ([] if exe.name.startswith('llama-server') else ['serve'])
root=pathlib.Path(a.out).expanduser().resolve()/time.strftime('%Y%m%d-%H%M%S')
root.mkdir(parents=True,exist_ok=False)
help_run=subprocess.run(base+['--help'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=60)
help_text=help_run.stdout
(root/'help.txt').write_text(help_text)
for flag in ['--dynamic-kv','--cache-disk','--cache-ram','--load-mode','--lazy-mode','--repack']:
    if flag not in help_text: P.error(f'{flag} not found in server --help; see {root}/help.txt')
extra=['--save-prefixes'] if '--save-prefixes' in help_text else []
if a.api_key and '--api-key ' in help_text: extra+=['--api-key',a.api_key]
fixed=['-c','512000','-hf',a.model,'--dynamic-kv','--cache-disk','./prefixes','-ctk','q8_0','-ctv','q4_0','-np','1','-ngl','0','-fit','off','-fa','on','--no-mmproj','-lm','none','-lzm','off']+extra
# The default warmup is kept identical across all trials. No system page-cache flushing.
cpus=len(os.sched_getaffinity(0)); thread_values=sorted({min(cpus,x) for x in [1,2,4,6,8,12,16,24,32]} | {cpus})
@dataclass(frozen=True)
class Config:
    t:int=min(8,cpus); tb:int=min(8,cpus); b:int=512; ub:int=128
    repack:bool=True; ram:int=512
    def args(self):
        return ['-t',str(self.t),'-tb',str(self.tb),'-b',str(self.b),'-ub',str(self.ub),'--cache-ram',str(self.ram)]+(['--repack'] if self.repack else ['-nr'])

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
prompt=a.prompt_file.read_text() if a.prompt_file else make_prompt()
long_prompt=a.long_prompt_file.read_text() if a.long_prompt_file else prompt
(root/'prompt.txt').write_text(prompt)
if a.long_prompt_file: (root/'long-prompt.txt').write_text(long_prompt)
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

def complete(port,p):
    start=time.monotonic(); r=request(port,'/completion',{'prompt':p,'n_predict':a.predict,'temperature':0,'seed':42,'cache_prompt':True,'ignore_eos':True,'stream':False},a.request_timeout); wall=time.monotonic()-start
    t=r.get('timings') or {}; n=t.get('predicted_n',r.get('tokens_predicted'))
    if 'error' in r or not isinstance(n,int) or n!=a.predict: raise RuntimeError(f'incomplete generation: predicted={n}, expected={a.predict}, error={r.get("error")}, truncated={r.get("truncated")}')
    if r.get('truncated'): raise RuntimeError('prompt truncated')
    return {'wall_s':round(wall,3),'prompt_n':t.get('prompt_n'),'prompt_tps':t.get('prompt_per_second'),'gen_tps':t.get('predicted_per_second'),'generated':n,'cached_n':t.get('cache_n',r.get('tokens_cached'))},r

def session(cfg,folder,tag,requests):
    port=freeport(); cmd=base+fixed+cfg.args()+['--host','127.0.0.1','--port',str(port)]
    # Do not print secrets into benchmark artifacts.
    safe=cmd.copy()
    if '--api-key' in safe: safe[safe.index('--api-key')+1]='REDACTED'
    (folder/(tag+'.command')).write_text(shlex.join(safe)+'\n')
    before=vm(); start=time.monotonic(); results=[]
    with (folder/(tag+'.log')).open('w') as log:
        proc=subprocess.Popen(cmd,cwd=folder,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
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
                metrics,raw=complete(port,p); results.append(metrics)
                (folder/(label+'.json')).write_text(json.dumps(raw,indent=2))
        finally:
            mon.finish()
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try: proc.wait(timeout=30)
                except subprocess.TimeoutExpired: os.killpg(proc.pid,signal.SIGKILL); proc.wait()
    after=vm(); pagesize=os.sysconf('SC_PAGE_SIZE')
    return results,{'startup_s':round(startup,3),'peak_rss_mib':round(mon.rss/1024,1),'peak_swap_mib':round(mon.swap/1024,1),'read_mib':round(mon.read/1048576,1),'major_faults':mon.maj,'system_swapin_mib':round((after.get('pswpin',0)-before.get('pswpin',0))*pagesize/1048576,1),'system_swapout_mib':round((after.get('pswpout',0)-before.get('pswpout',0))*pagesize/1048576,1)}

rows=[]; seen={}
def save():
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (root/'results.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)

def run(cfg,stage,final=False):
    if not final and cfg in seen: return seen[cfg]
    folder=root/f'{len(rows)+1:03d}-{stage}'; folder.mkdir(); (folder/'prefixes').mkdir()
    p=long_prompt if final else prompt
    q=p+'\nNow give a different detailed summary focused on disk I/O.\n'
    row={'trial':folder.name,'stage':stage,**asdict(cfg),'status':'failed','score_s':None}
    print(f'[{folder.name}] {shlex.join(cfg.args())}',flush=True)
    try:
        rr,mm=session(cfg,folder,'initial',[('cold',p),('warm',q)])
        for prefix,values in [('cold',rr[0]),('warm',rr[1]),('initial',mm)]: row.update({prefix+'_'+k:v for k,v in values.items()})
        row['score_s']=round(rr[0]['wall_s']+a.followups*rr[1]['wall_s'],3)
        row['objective_tps']=throughput(rr[0],rr[1])
        if final:
            files=[x for x in (folder/'prefixes').rglob('*') if x.is_file()]; row['prefix_files']=len(files); row['prefix_bytes']=sum(x.stat().st_size for x in files)
            rr2,mm2=session(cfg,folder,'restart',[('restored',q)])
            for prefix,values in [('restored',rr2[0]),('restart',mm2)]: row.update({prefix+'_'+k:v for k,v in values.items()})
            row['final_score_s']=round(row['score_s']+rr2[0]['wall_s'],3)
        row['status']='ok'; print(f'  objective={row["objective_tps"]:.3f} t/s; wall={row.get("final_score_s",row["score_s"])}s; cold={rr[0]["prompt_tps"]} t/s; gen={rr[0]["gen_tps"]} t/s; swap={mm["peak_swap_mib"]} MiB',flush=True)
    except Exception as e: row['error']=str(e); print('  FAILED:',e,flush=True)
    finally:
        if not a.keep_prefixes: shutil.rmtree(folder/'prefixes',ignore_errors=True)
        rows.append(row); save()
    if not final: seen[cfg]=row
    return row

def search(current, axes, measure, lookup, on_lock):
    """Sweep every remaining axis at the current incumbent, lock one winner.
    Reuse identical measurements; never change a previously locked axis.
    """
    remaining=dict(axes)
    measure(current,'baseline')
    while remaining:
        choices=[]
        for name,make in remaining.items():
            candidates=list(dict.fromkeys([current]+make(current)))
            for cfg in candidates:
                measure(cfg,'probe-'+name)
            valid=[c for c in candidates if lookup(c)['status']=='ok']
            if not valid:
                continue
            win=max(valid,key=lambda c:lookup(c)['objective_tps'])
            scores=[lookup(c)['objective_tps'] for c in valid]
            choices.append((name,win,max(scores),max(scores)-min(scores)))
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
    't':lambda c:[replace(c,t=t) for t in thread_values],
    'tb':lambda c:[replace(c,tb=t) for t in thread_values],
    'b':lambda c:[replace(c,b=b) for b in [128,256,512,1024,2048] if b>=c.ub],
    'ub':lambda c:[replace(c,ub=u) for u in [64,128,256,512,1024] if u<=c.b],
    'repack':lambda c:[replace(c,repack=v) for v in [True,False]],
    'ram':lambda c:[replace(c,ram=v) for v in [128,512,1024]],
}
locks=[]
def on_lock(name,cfg,score,spread,remaining):
    record={'axis':name,'value':getattr(cfg,name),'objective_tps':score,
            'spread_tps':spread,'remaining':remaining,'config':asdict(cfg)}
    locks.append(record)
    (root/'locks.json').write_text(json.dumps(locks,indent=2)+'\n')
    print(f'LOCK {len(locks)}/{len(axes)}: {name}={record["value"]} '
          f'-> {score:.3f} tokens/s ({a.metric}); {remaining} axes left',flush=True)

try:
    winner=search(Config(),axes,run,seen.__getitem__,on_lock)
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
switches={'--dynamic-kv','--no-mmproj','--save-prefixes','--repack','-nr'}
groups=[shlex.join(base)]
i=0
while i<len(args):
    n=1 if args[i] in switches else 2
    groups.append('  '+shlex.join(args[i:i+n]))
    i+=n
command=(' '+chr(92)+'\n').join(groups)
(root/'winner.txt').write_text(command+'\n')
(root/'winner.json').write_text(json.dumps({'metric':a.metric,'winner':wr,'locks':locks,'validation':validation},indent=2)+'\n')
print('\nWINNER (greedy search; not an exhaustive global optimum):',flush=True)
print(f'{wr["objective_tps"]:.3f} tokens/s ({a.metric})\n{command}\nResults: {root}',flush=True)
