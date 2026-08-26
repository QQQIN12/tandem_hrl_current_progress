#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
NAME=20260825_canonical_leganchored_wheelsafe_from_anchored0_smoke1_env64_seed42
REPORT="$ROOT/reports/phase1/atec_skill_training/${NAME}.json"
LOG="$ROOT/logs/train/${NAME}.log"
python3 - "$REPORT" "$LOG" <<'PY'
import json,re,sys
from pathlib import Path
report,log=map(Path,sys.argv[1:])
d=json.loads(report.read_text()); text=log.read_text(errors='replace')
d['anchor_kl_values']=[float(v) for v in re.findall(r'(?:Mean )?anchor_kl(?: loss)?:\s*([-+0-9.eE]+)',text)]
d['passed']=(d.get('exit_code')==0 and bool(d.get('checkpoint')) and Path(d['checkpoint']).is_file()
             and bool(d['anchor_kl_values']) and bool(d.get('wheel_command_barrier_rewards'))
             and d.get('anchor_initialized_marker') is True)
d['report_parser_repaired']=True
report.write_text(json.dumps(d,indent=2)+'\n')
print(json.dumps({'passed':d['passed'],'anchor_kl_values':d['anchor_kl_values'],
                  'wheel_command_barrier_rewards':d['wheel_command_barrier_rewards']}))
PY
