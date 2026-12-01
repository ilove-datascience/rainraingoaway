"""Report local bounded timing logs; refuses to qualify incomplete evidence."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from timing_report import read_logs

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('logs',nargs='+');parser.add_argument('--output',type=Path)
    args=parser.parse_args();result=read_logs(args.logs);text=json.dumps(result,indent=2,allow_nan=False)
    if args.output:
        with args.output.open('x',encoding='utf-8') as stream:stream.write(text+'\n')
    else:print(text)
    raise SystemExit(0 if result['evidence_complete'] else 2)
