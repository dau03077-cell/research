"""Explicit opt-in detached launcher. Failed/interrupted jobs are never resumed."""
import argparse
import os
import subprocess
import sys
import traceback
from pathlib import Path
from common import ROOT,require,read,write,sha,verify,source_record

def supervise(job,command,success_check):
    """Run one process, preserve its exact exit status and append-only log."""
    job=Path(job)
    require(not (job/'exit.json').exists() and not (job/'training.log').exists(),'Job already started; refusing restart')
    with (job/'training.log').open('x',encoding='utf-8') as log:
        try:
            process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
            write(job/'process.json',dict(pid=process.pid,supervisor_pid=os.getpid(),command=command))
            code=process.wait()
        except BaseException:
            log.write(traceback.format_exc());log.flush()
            # SIGKILL/host shutdown cannot be caught: absence of exit.json means UNKNOWN, never success.
            write(job/'exit.json',dict(passed=False,exit_code=1,process_exit_code=None,
                                      reason='Supervisor/process launch interrupted',log_sha256=sha(job/'training.log')))
            raise
    evidence={};reason=None
    if code==0:
        try:evidence=success_check()
        except Exception as exc:reason=type(exc).__name__+': '+str(exc)
    final_code=code if code!=0 else (1 if reason else 0)
    write(job/'exit.json',dict(passed=final_code==0,exit_code=final_code,process_exit_code=code,
                              reason=reason,log_sha256=sha(job/'training.log'),evidence=evidence))
    return final_code

def launch(project,run,preflight,job):
    project=Path(project).resolve();run=Path(run).resolve();job=Path(job).resolve()
    require(run.is_relative_to(project/'m0_runs') and run!=project/'m0_runs','Run must be project/m0_runs child')
    require(job.is_relative_to(project/'m0_jobs') and job!=project/'m0_jobs','Job must be project/m0_jobs child')
    require(not run.exists(),'Existing run retained; no automatic retraining')
    require(not (run.parent/(run.name+'_pending_contract.json')).exists(),'Existing contract retained')
    pre=read(preflight);src=source_record()
    require(pre['passed'] is True and pre['project']==str(project) and pre['source']==src,'Invalid preflight for source/project')
    job.mkdir(parents=True,exist_ok=False)
    write(job/'launch.json',dict(project=str(project),run=str(run),preflight=str(Path(preflight).resolve()),
                                preflight_sha256=sha(preflight),source=src,python=sys.executable))
    with (job/'supervisor.log').open('x',encoding='utf-8') as log:
        kwargs=dict(stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,cwd=ROOT)
        if os.name=='nt':kwargs['creationflags']=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP
        else:kwargs['start_new_session']=True
        process=subprocess.Popen([sys.executable,str(ROOT/'background.py'),'worker','--job',str(job)],**kwargs)
    write(job/'launcher.json',dict(supervisor_pid=process.pid,detached=True))
    print('Detached job launched:',job,'supervisor PID:',process.pid)

def worker(job):
    job=Path(job).resolve();r=read(job/'launch.json')
    require(r['source']==source_record() and sha(r['preflight'])==r['preflight_sha256'],'Launch inputs changed')
    command=[r['python'],str(ROOT/'train_clean.py'),'train','--project',r['project'],'--run',r['run'],'--preflight',r['preflight']]
    def success():
        run=Path(r['run']);verify(run)
        contract=run.parent/(run.name+'_pending_contract.json');c=read(contract)
        require(c['status']=='pending_manual_review' and not c['owner_attests_unwatermarked'],'Contract must remain pending')
        require(c['checkpoint_sha256']==sha(run/'final_m0.pt'),'Contract checkpoint mismatch')
        for p,h in c['evidence_sha256'].items():require(sha(p)==h,'Contract evidence changed: '+p)
        return dict(complete_sha256=sha(run/'complete.json'),pending_contract_sha256=sha(contract),
                    launch_sha256=sha(job/'launch.json'))
    return supervise(job,command,success)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['launch','worker','status']);p.add_argument('--job',required=True)
    p.add_argument('--project',default='/root/autodl-tmp/WatermarkNN');p.add_argument('--run');p.add_argument('--preflight')
    a=p.parse_args()
    if a.command=='launch':
        require(a.run and a.preflight,'--run --preflight required');return launch(a.project,a.run,a.preflight,a.job)
    if a.command=='worker':
        try:code=worker(a.job)
        except Exception:
            job=Path(a.job)
            if job.is_dir() and not (job/'exit.json').exists():
                log=job/'training.log'
                if not log.exists():
                    with log.open('x',encoding='utf-8') as f:f.write(traceback.format_exc())
                write(job/'exit.json',dict(passed=False,exit_code=1,process_exit_code=None,
                      reason='Supervisor startup/verification failed; inspect training.log and supervisor.log',log_sha256=sha(log)))
            raise
        raise SystemExit(code)
    path=Path(a.job)/'exit.json'
    if not path.exists():
        print('No exit record: running OR interrupted; completion is NOT established. Inspect process.json and logs.');return
    r=read(path);require(sha(Path(a.job)/'training.log')==r['log_sha256'],'Training log changed')
    print('passed=',r['passed'],'exit_code=',r['exit_code'],'process_exit_code=',r['process_exit_code'],'reason=',r['reason'])
    if not r['passed']:raise SystemExit(1)

if __name__=='__main__':main()
