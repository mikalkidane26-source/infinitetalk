#!/usr/bin/env bash
set -Eeuo pipefail

scripts=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
python="${VENV_DIR:-/workspace/venv}/bin/python"
logs=/workspace/logs
mkdir -p "$logs"

arreter_machine() {
  local provider=runpod pod_id=${RUNPOD_POD_ID:-}
  if [[ -n ${NOVITA_WORKER_NAME:-} ]]; then
    provider=novita
    pod_id=$NOVITA_WORKER_NAME
  fi
  if [[ -z ${MASSCONTENT_BASE_URL:-} || -z ${WORKER_SECRET:-} || -z "$pod_id" ]]; then
    printf 'Arrêt distant impossible : configuration de la machine incomplète.\n' >&2
    return
  fi
  "$python" -c 'import json, sys; print(json.dumps(dict(podId=sys.argv[1], provider=sys.argv[2])))' "$pod_id" "$provider" |
    curl --fail --silent --show-error --max-time 15 -X POST \
      -H "x-pipeline-secret: $WORKER_SECRET" -H 'Content-Type: application/json' \
      --data-binary @- "${MASSCONTENT_BASE_URL%/}/api/workers/runpod/terminate" >/dev/null
}

"$python" - "$logs" <<'PYTHON' &
import http.server
import sys
from functools import partial
from pathlib import Path

root = Path(sys.argv[1]).resolve()

class Logs(http.server.SimpleHTTPRequestHandler):
    def send_head(self):
        target = Path(self.translate_path(self.path)).resolve()
        if not target.is_relative_to(root):
            self.send_error(403)
            return None
        return super().send_head()

http.server.ThreadingHTTPServer(("0.0.0.0", 8189), partial(Logs, directory=str(root))).serve_forever()
PYTHON
logs_pid=$!
superviser_comfy() {
  local child
  bash "$scripts/setup-prod.sh" &
  child=$!
  trap 'kill "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true; exit 0' TERM INT
  while true; do
    wait "$child" || true
    [[ -f "$logs/.comfy-ready" ]] || return 1
    printf 'ComfyUI arrêté. Redémarrage du serveur local.\n'
    "$python" "${COMFYUI_DIR:-/workspace/ComfyUI}/main.py" --listen 127.0.0.1 --port 8188 &
    child=$!
    sleep 2
  done
}
rm -f "$logs/.comfy-ready"
superviser_comfy >"$logs/comfyui.log" 2>&1 &
comfy_pid=$!
trap 'kill "$comfy_pid" "$logs_pid" 2>/dev/null || true' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

boot_timeout=${IT_SETUP_TIMEOUT:-${IT_BOOT_TIMEOUT_SECONDS:-3600}}
if [[ ! "$boot_timeout" =~ ^[1-9][0-9]*$ ]]; then
  printf 'Délai de démarrage invalide.\n' >&2
  arreter_machine || true
  exit 1
fi

debut=$SECONDS
until curl --silent --fail --max-time 3 http://127.0.0.1:8188/system_stats >/dev/null; do
  if ! kill -0 "$comfy_pid" 2>/dev/null || (( SECONDS - debut >= boot_timeout )); then
    printf 'ComfyUI indisponible. Consultation : %s/comfyui.log\n' "$logs" >&2
    arreter_machine || true
    exit 1
  fi
  sleep 5
done

touch "$logs/.comfy-ready"

if [[ ! -f "$scripts/worker.py" ]]; then
  printf 'Worker GPU absent.\n' >&2
  arreter_machine || true
  exit 1
fi
"$python" "$scripts/worker.py" 2>&1 | tee "$logs/worker.log"
