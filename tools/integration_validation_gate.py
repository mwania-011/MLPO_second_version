"""Read-only-first MLPO-v5 integration gate. No automatic staging, reset or force push."""
import argparse, csv, hashlib, json, os, pathlib, py_compile, subprocess, sys, tempfile, datetime

EXPECTED="8231701c053ee093d36ab5f3a8b2817af347e1a4d4ed0fd06b39c7915eedef74"
BRANCH="issue4-local-methodology-integration"
def run(cmd,cwd,timeout=600):
    try:
        p=subprocess.run(cmd,cwd=cwd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=timeout)
        return p.returncode,p.stdout[-5000:]
    except (OSError,subprocess.TimeoutExpired) as e:return 125,str(e)
def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--repo",required=True);ap.add_argument("--search-root")
    ap.add_argument("--report-dir",required=True);ap.add_argument("--action",choices=["check","commit","push"],default="check")
    ap.add_argument("--message");ap.add_argument("--skip-tests",action="store_true")
    ap.add_argument("--pytest-arg",action="append",default=[])
    a=ap.parse_args();root=pathlib.Path(a.repo).resolve();records=[]
    def record(name,status,required=True,detail=None):
        records.append({"check":name,"status":status,"required":required,"detail":detail})
        print(f"{status:7} {name}",flush=True)
    def git(*args):return run(["git",*args],root,30)
    rc,top=git("rev-parse","--show-toplevel")
    record("repository", "PASS" if rc==0 and pathlib.Path(top.strip()).resolve()==root else "FAIL",detail=top.strip())
    rc,br=git("branch","--show-current")
    record("integration_branch","PASS" if rc==0 and br.strip()==BRANCH else "FAIL",detail=br.strip())
    rc,backup=git("show-ref","--verify","refs/heads/backup/issue4-local-before-sync")
    record("backup_branch","PASS" if rc==0 else "BLOCKED")
    rc,stashes=git("stash","list")
    record("safety_stash","PASS" if rc==0 and stashes.strip() else "BLOCKED",detail=stashes[:1000])
    required=["mlpo_v5/issue4_generalization.py","mlpo_v5/experiment_b3.py","mlpo_v5/reconstruction_r1.py","configs/phase2_confirmatory_approved.json","b22_attack_metrics_extract.csv"]
    missing=[p for p in required if not (root/p).is_file()]
    record("source_inventory","PASS" if not missing else "BLOCKED",detail={"missing":missing})
    protocol=root/"configs/phase2_confirmatory_approved.json"
    if protocol.is_file():
        try:
            obj=json.loads(protocol.read_text(encoding="utf-8"))
            record("phase2_json","PASS",detail={"sha256":digest(protocol),"top_level_keys":list(obj) if isinstance(obj,dict) else []})
        except Exception as e:record("phase2_json","FAIL",detail=str(e))
    else:record("phase2_json","BLOCKED")
    # Exact checkpoint hash, not filename. Never accept an observation bundle in its place.
    search=pathlib.Path(a.search_root or root).resolve();found=[];scanned=0
    for path in search.rglob("*.pt") if search.is_dir() else []:
        scanned+=1
        try:
            if digest(path)==EXPECTED:found.append(str(path))
        except OSError:pass
    record("b3_r1_checkpoint","PASS" if found else "BLOCKED",detail={"searched_pt_files":scanned,"matching_paths":found,"expected_sha256":EXPECTED})
    csvpath=root/"b22_attack_metrics_extract.csv"
    if csvpath.is_file():
        try:
            with csvpath.open(newline="",encoding="utf-8-sig") as f:rows=list(csv.DictReader(f))
            record("b22_csv_parse","PASS" if rows else "FAIL",detail={"rows":len(rows),"columns":list(rows[0]) if rows else []})
        except Exception as e:record("b22_csv_parse","FAIL",detail=str(e))
    else:record("b22_csv_parse","BLOCKED")
    record("b22_methodology_review","BLOCKED",detail="Coverage invariance across release counts requires source-level and metric-level review; no automatic PASS.")
    scripts=[root/p for p in ("mlpo_v5/issue4_generalization.py","mlpo_v5/experiment_b3.py","mlpo_v5/reconstruction_r1.py")]
    problems=[]
    for path in scripts:
        if path.exists():
            try:compile(path.read_bytes(),str(path),"exec")
            except Exception as e:problems.append(str(e))
        else:problems.append("missing: "+str(path))
    record("python_syntax","PASS" if not problems else "BLOCKED",detail=problems)
    rc,status=git("status","--porcelain=v1")
    record("git_worktree_inventory","PASS" if rc==0 else "FAIL",required=False,detail=status[:3000])
    if a.skip_tests:record("regression_tests","BLOCKED",detail="Tests explicitly skipped")
    else:
        rc,out=run([sys.executable,"-m","pytest","-q","-p","no:cacheprovider",*(a.pytest_arg or ["tests"])],root,1800)
        record("regression_tests","PASS" if rc==0 else "FAIL",detail={"exit_code":rc,"output_tail":out})
    # Mandatory checks cannot be waived by action.
    mandatory_pass=all(r["status"]=="PASS" for r in records if r["required"])
    action={"requested":a.action,"executed":False,"detail":"Check-only; no Git mutation"}
    if a.action!="check":
        if not mandatory_pass:action["detail"]="DENIED: required checks not all PASS"
        elif a.action=="commit":
            rc,staged=git("diff","--cached","--name-only")
            if rc or not staged.strip():action["detail"]="DENIED: no staged files"
            elif not a.message:action["detail"]="DENIED: --message required"
            else:
                rc,out=git("commit","-m",a.message)
                action={"requested":"commit","executed":rc==0,"detail":out}
        else:
            rc,clean=git("status","--porcelain=v1")
            rc2,fetch=git("fetch","origin",BRANCH)
            rc3,ancestor=git("merge-base","--is-ancestor","origin/"+BRANCH,"HEAD") if rc2==0 else (125,"fetch failed")
            if rc or clean.strip() or rc2 or rc3:
                action["detail"]="DENIED: clean tree and existing remote ancestor required"
            else:
                rc,out=git("push","origin","HEAD:refs/heads/"+BRANCH)
                action={"requested":"push","executed":rc==0,"detail":out}
    report={"schema_version":1,"created_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "repo":str(root),"branch":br.strip(),"mandatory_pass":mandatory_pass,
            "checks":records,"action":action}
    directory=pathlib.Path(a.report_dir).resolve();directory.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix="mlpo_gate_",suffix=".json",dir=directory)
    with os.fdopen(fd,"w",encoding="utf-8") as f:json.dump(report,f,indent=2)
    print("REPORT:",name)
    return 0 if mandatory_pass and (a.action=="check" or action["executed"]) else 2
if __name__=="__main__":sys.exit(main())
