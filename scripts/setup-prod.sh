#!/usr/bin/env bash
set -Eeuo pipefail

comfy=${COMFYUI_DIR:-/workspace/ComfyUI}
venv=${VENV_DIR:-/workspace/venv}
python="$venv/bin/python"

checkout() {
  local repo=$1 ref=$2 chemin=$3
  if [[ -d "$chemin/.git" ]]; then
    [[ "$(git -C "$chemin" rev-parse HEAD)" == "$ref" ]] || {
      printf 'Révision inattendue dans %s\n' "$chemin" >&2
      return 1
    }
    return
  fi
  mkdir -p "$chemin"
  git -C "$chemin" init -q
  git -C "$chemin" fetch --depth 1 "https://github.com/$repo.git" "$ref"
  git -C "$chemin" -c advice.detachedHead=false checkout --detach FETCH_HEAD
}

installer_environnement() {
  checkout comfyanonymous/ComfyUI 96489a738aa2b10cf8505d63348543d5d9e0595a "$comfy"
  python -m venv --system-site-packages "$venv"
  local nodes="$comfy/custom_nodes"
  checkout kijai/ComfyUI-WanVideoWrapper a7439db30bed0c5b5fa437d77ae8a7bb220dfd00 "$nodes/ComfyUI-WanVideoWrapper"
  checkout kijai/ComfyUI-KJNodes a0fc6e47bdb6dd7419fcee52f711b378f67142d4 "$nodes/ComfyUI-KJNodes"
  checkout Kosinkadink/ComfyUI-VideoHelperSuite 775ae691ecbab6a6d09a2c186f95d130cf8a10d3 "$nodes/ComfyUI-VideoHelperSuite"
  checkout Fannovel16/ComfyUI-Frame-Interpolation 26545cc2dd95bc3d27f056016300673bdeee78f5 "$nodes/ComfyUI-Frame-Interpolation"

  # WanVideoWrapper, VideoHelperSuite and KJNodes require these interfaces.
  "$python" - "$comfy" <<'PY'
import ast
from pathlib import Path
import sys

for rel, symbol in [("comfy/ldm/flux/math.py", "apply_rope1"),
                    ("comfy/ldm/modules/attention.py", "wrap_attn"),
                    ("comfy_api/v0_0_2/__init__.py", "IO")]:
    tree = ast.parse((Path(sys.argv[1]) / rel).read_text())
    if not any((isinstance(n, ast.FunctionDef) and n.name == symbol) or
               (isinstance(n, ast.alias) and (n.asname or n.name) == symbol)
               for n in ast.walk(tree)):
        sys.exit(f"ComfyUI incompatible: {rel} lacks {symbol}")
PY

  local contraintes
  contraintes=$(mktemp)
  "$python" -c 'from importlib.metadata import version; print("\n".join(name+"=="+version(name) for name in ("torch","torchvision","torchaudio"))) ' >"$contraintes"
  "$python" -m pip install --no-cache-dir -c "$contraintes" \
    -r "$comfy/requirements.txt" \
    -r "$nodes/ComfyUI-WanVideoWrapper/requirements.txt" \
    -r "$nodes/ComfyUI-KJNodes/requirements.txt" \
    -r "$nodes/ComfyUI-VideoHelperSuite/requirements.txt" \
    -r "$nodes/ComfyUI-Frame-Interpolation/requirements-no-cupy.txt" \
    'cupy-cuda12x' 'huggingface_hub[cli,hf_xet]>=0.32,<1' 'hf_xet' setuptools wheel ninja packaging
  TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=${MAX_JOBS:-2} "$python" -m pip install --no-cache-dir --no-build-isolation \
    'git+https://github.com/thu-ml/SageAttention.git@eb615cf6cf4d221338033340ee2de1c37fbdba4a'
  rm -f "$contraintes"
  find "$comfy" -type d -name .git -prune -exec rm -rf {} +
  touch "$venv/.infinitetalk-env-ok"
}

if [[ ${IT_ENV_ONLY:-0} == 1 ]]; then
  [[ -f "$venv/.infinitetalk-env-ok" ]] || installer_environnement
  exit 0
fi

[[ -f "$venv/.infinitetalk-env-ok" ]] || {
  printf 'Environnement absent : reconstruire l’image avec IT_ENV_ONLY=1.\n' >&2
  exit 1
}

complet() {
  [[ -f "$1" && ! -e "$1.aria2" ]] && [[ $(wc -c <"$1") -gt $2 ]]
}

telecharger() {
  local repo=$1 fichier=$2 sous_dossier=$3 minimum=$4
  local dest="$comfy/models/$sous_dossier" nom=${fichier##*/}
  mkdir -p "$dest"
  if complet "$dest/$nom" "$minimum"; then return; fi
  local -a headers=()
  if [[ -n ${HF_TOKEN:-} ]]; then headers=(--header="Authorization: Bearer $HF_TOKEN"); fi
  if aria2c -x16 -s16 -c --max-tries=3 --retry-wait=5 --connect-timeout=15 \
      --timeout=30 --auto-file-renaming=false "${headers[@]}" \
      --dir="$dest" --out="$nom" "https://huggingface.co/$repo/resolve/main/$fichier" &&
      complet "$dest/$nom" "$minimum"; then
    return
  fi

  local repli
  repli=$(mktemp -d "$dest/.hf.XXXXXX")
  if "$python" - "$repo" "$fichier" "$repli" <<'PYTHON'
import os
import sys

from huggingface_hub import hf_hub_download

repo, chemin, dossier = sys.argv[1:]
hf_hub_download(repo_id=repo, filename=chemin, local_dir=dossier, token=os.getenv("HF_TOKEN") or None)
PYTHON
  then
    if complet "$repli/$fichier" "$minimum"; then
      mv -f "$repli/$fichier" "$dest/$nom"
      rm -f "$dest/$nom.aria2"
    fi
  fi
  rm -rf "$repli"
  complet "$dest/$nom" "$minimum" || {
    printf 'Modèle absent ou incomplet : %s/%s\n' "$repo" "$fichier" >&2
    return 1
  }
}

telecharger Kijai/WanVideo_comfy_fp8_scaled I2V/Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors diffusion_models 14000000000
telecharger Kijai/WanVideo_comfy_fp8_scaled InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors diffusion_models/InfiniteTalk 1000000000
telecharger Kijai/wav2vec2_safetensors wav2vec2-chinese-base_fp16.safetensors wav2vec2 100000000
telecharger Kijai/WanVideo_comfy umt5-xxl-enc-bf16.safetensors text_encoders 5000000000
telecharger Kijai/WanVideo_comfy Wan2_1_VAE_bf16.safetensors vae 100000000
telecharger Comfy-Org/Wan_2.1_ComfyUI_repackaged split_files/clip_vision/clip_vision_h.safetensors clip_vision 1000000000
telecharger Kijai/WanVideo_comfy Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors loras 100000000

cd "$comfy"
exec "$python" main.py --listen 127.0.0.1 --port 8188
