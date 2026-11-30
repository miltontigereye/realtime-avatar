import json,subprocess,time,urllib.request
from pathlib import Path
pid=int(subprocess.check_output(['tmux','list-panes','-t','aura-sage-native','-F','#{pane_pid}'],text=True).strip())
path=Path('/workspace/avatar/research/aura/runs/rtx1-sage-native-20261123-01/service-monitor.jsonl')
with path.open('w') as log:
 while Path(f'/proc/{pid}').exists():
  row={'unix_time':time.time()}
  try:
   with urllib.request.urlopen('http://127.0.0.1:8000/api/config',timeout=3) as response:row['demo']=json.load(response)
  except Exception as e:row['error']=str(e)
  log.write(json.dumps(row)+'\n');log.flush();time.sleep(2)
