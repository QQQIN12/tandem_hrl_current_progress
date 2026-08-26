#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
NAME=20260825_canonical_anchored_command_rows0to9_from_symmetry5_10_env2048_seed42
REPORT="$ROOT/reports/phase1/atec_skill_training/${NAME}.json"
LOG="$ROOT/logs/train/${NAME}.log"
python3 - "$REPORT" "$LOG" <<'PY'
import json,re,sys
from pathlib import Path
report,log=map(Path,sys.argv[1:])
d=json.loads(report.read_text())
text=log.read_text(errors='replace')
d['logged_anchor_kl']=[float(v) for v in re.findall(r'Mean anchor_kl loss:\s*([-+0-9.eE]+)',text)]
d['completed']=(d.get('exit_code')==0 and len(d.get('checkpoints',[]))==3
                and len(d['logged_anchor_kl'])==10 and d.get('anchor_initialized_marker') is True)
d['report_parser_repaired']=True
report.write_text(json.dumps(d,indent=2)+'\n')
print(json.dumps({'completed':d['completed'],'logged_anchor_kl':d['logged_anchor_kl']}))
PY
