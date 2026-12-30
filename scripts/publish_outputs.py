"""Publish only generated outputs on top of current main, preserving concurrent code changes."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

def git(*args,cwd=None):
    return subprocess.run(['git',*args],cwd=cwd,check=True,text=True,capture_output=True).stdout

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--training',action='store_true')
    args=parser.parse_args()
    root=Path.cwd()
    paths=[p for p in (root/'data/processed/dashboard_snapshot').glob('*') if p.is_file()]
    if args.training:
        paths=list((root/'reports/training').glob('*.csv'))+[root/'reports/training/evaluation_protocol.json']
        paths += [root/'data/processed/dashboard_snapshot/live_history.json',root/'data/processed/dashboard_snapshot/data_status.json']
    git('fetch','origin','main')
    # Worktrees share checkout's scoped GitHub credential configuration.
    with tempfile.TemporaryDirectory(prefix='agentweather-publish-') as tmp:
        target=Path(tmp)/'publication'
        git('worktree','add','--detach',str(target),'origin/main')
        try:
            for path in paths:
                dest=target/path.relative_to(root)
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(path,dest)
            git('config','user.name','github-actions[bot]',cwd=target)
            git('config','user.email','41898282+github-actions[bot]@users.noreply.github.com',cwd=target)
            git('add','data/processed/dashboard_snapshot','reports/training',cwd=target)
            if not git('diff','--cached','--name-only',cwd=target).strip():
                print('Generated outputs unchanged'); return
            git('commit','-m','Publish training evidence [skip ci]' if args.training else 'Publish live dashboard snapshot [skip ci]',cwd=target)
            print(git('push','origin','HEAD:main',cwd=target))
        finally:
            git('worktree','remove','--force',str(target))
if __name__=='__main__': main()
