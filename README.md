# InfiniteTalk

Image GPU pour Avelomi. GitHub Actions construit `ghcr.io/mikalkidane26-source/infinitetalk-comfy:latest` à partir de PyTorch 2.7.1 et CUDA 12.8.

Au démarrage, `scripts/setup-prod.sh` récupère les poids Hugging Face sur le volume de la machine. ComfyUI écoute en local sur le port 8188. Le port 8189 sert les journaux de `/workspace/logs`.

Variables d’exécution : `HF_TOKEN` si nécessaire, `MASSCONTENT_BASE_URL`, `WORKER_SECRET` et l’identifiant de la machine fourni par RunPod ou Novita. Les scripts Python du worker sont l’étape suivante.
