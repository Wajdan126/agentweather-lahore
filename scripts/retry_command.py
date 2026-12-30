"""Retry idempotent storage reads/upserts in a fresh process after transient failures."""
import argparse
import subprocess
import sys
import time
from collections import deque

TRANSIENT = ('connection reset', 'connection aborted', 'connection refused', 'hdfsobjectstore',
             'timed out', 'timeout', 'temporarily unavailable', 'service unavailable',
             'bad gateway', 'gateway timeout', 'remote end closed', 'resource quota')


def run(command, attempts=3, delay=10):
    if not command:
        raise ValueError('A command is required')
    for attempt in range(1, attempts+1):
        tail=deque(maxlen=500)
        process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
        for line in process.stdout:
            print(line,end='',flush=True)
            tail.append(line.lower())
        result=process.wait()
        if result==0:
            return 0
        if attempt==attempts or not any(token in ''.join(tail) for token in TRANSIENT):
            return result
        print(f'Transient storage/network error; retrying in a fresh process ({attempt+1}/{attempts}).',flush=True)
        time.sleep(delay*attempt)
    return 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempts',type=int,default=3)
    parser.add_argument('command',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    command=args.command[1:] if args.command[:1]==['--'] else args.command
    if args.attempts<1:
        parser.error('attempts must be positive')
    return run(command,args.attempts)


if __name__=='__main__':
    raise SystemExit(main())
