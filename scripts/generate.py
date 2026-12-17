"""Run the InfiniteTalk Single graph on the local ComfyUI server."""
import argparse
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

FPS = 25
WINDOW = 81
OVERLAP = 9
COMFY = "http://127.0.0.1:8188"
ROOT = Path(os.getenv("COMFYUI_DIR", "/workspace/ComfyUI"))
LOG = Path("/workspace/logs/comfyui.log")
GIB = 1024 ** 3
PROMPT = ("a person calmly speaking to the camera, talking naturally to a friend, "
          "realistic, highly detailed face, sharp")


def aligned_frames(seconds):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid audio duration")
    stride = WINDOW - OVERLAP
    return WINDOW + stride * max(0, math.ceil((math.ceil(seconds * FPS) - WINDOW) / stride))


def duration(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True, timeout=4,
    )
    seconds = float(result.stdout)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid media duration")
    return seconds


def memory_bytes():
    fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    total, available = (int(fields[key].split()[0]) * 1024 for key in ("MemTotal", "MemAvailable"))
    for limit_file, usage_file in (
        ("memory.max", "memory.current"), ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes"),
    ):
        try:
            limit = int((Path("/sys/fs/cgroup") / limit_file).read_text())
            used = int((Path("/sys/fs/cgroup") / usage_file).read_text())
        except (OSError, ValueError):
            continue
        total = min(total, limit)
        available = min(available, max(0, limit - used))
    return total, available


def gpu_info():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free,memory.total,compute_cap,name",
         "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=4,
    )
    fields = result.stdout.splitlines()
    visible = os.getenv("CUDA_VISIBLE_DEVICES", "").split(",")[0]
    index = int(visible) if visible.isdecimal() and int(visible) < len(fields) else 0
    free, total, arch, name = (part.strip() for part in fields[index].split(",", 3))
    return int(free), int(total), arch, name


def build_graph(image, audio, prefix, width, height, frames, arch, vram_mib, interpolate, seed):
    graph = {}

    def node(key, class_type, **inputs):
        graph[key] = {"class_type": class_type, "inputs": inputs}
        return [key, 0]

    still = node("image", "LoadImage", image=image)
    voice = node("audio", "LoadAudio", audio=audio)
    clip = node("clip", "CLIPVisionLoader", clip_name="clip_vision_h.safetensors")
    vision = node("vision", "WanVideoClipVisionEncode", clip_vision=clip, image_1=still,
                  strength_1=1.0, strength_2=1.0, crop="center", combine_embeds="average", force_offload=True)
    vae = node("vae", "WanVideoVAELoader", model_name="Wan2_1_VAE_bf16.safetensors", precision="bf16")
    image_embeds = node("image_embeds", "WanVideoImageToVideoMultiTalk", vae=vae, width=width, height=height,
                        frame_window_size=WINDOW, motion_frame=OVERLAP, force_offload=False, colormatch="mkl",
                        start_image=still, clip_embeds=vision, mode="infinitetalk")
    wav = node("wav", "Wav2VecModelLoader", model="wav2vec2-chinese-base_fp16.safetensors",
               base_precision="fp16", load_device="main_device")
    audio_embeds = node("audio_embeds", "MultiTalkWav2VecEmbeds", wav2vec_model=wav, audio_1=voice,
                        normalize_loudness=False, num_frames=frames, fps=FPS,
                        audio_scale=1.0, audio_cfg_scale=1.0, multi_audio_type="para")
    talk = node("talk", "MultiTalkModelLoader",
                model="InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors")
    lora = node("lora", "WanVideoLoraSelect", lora="lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors",
                strength=1.0, merge_loras=False)
    attention = os.getenv("IT_ATTENTION") or ("sageattn" if arch.startswith("12.") else "sdpa")
    if attention not in {"sageattn", "sdpa"}:
        raise ValueError("Unsupported IT_ATTENTION")
    blocks = int(os.getenv("IT_BLOCKSWAP") or (20 if vram_mib <= 25 * 1024 else 10))
    if not 0 <= blocks <= 40:
        raise ValueError("IT_BLOCKSWAP must be between 0 and 40")
    swap = node("swap", "WanVideoBlockSwap", blocks_to_swap=blocks,
                offload_img_emb=False, offload_txt_emb=False, prefetch_blocks=1)
    model = node("model", "WanVideoModelLoader", model="Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors",
                 base_precision="bf16", quantization="disabled", load_device="offload_device",
                 attention_mode=attention,
                 block_swap_args=swap, lora=lora, multitalk_model=talk)
    prompt = node("text", "WanVideoTextEncodeCached", model_name="umt5-xxl-enc-bf16.safetensors",
                  precision="bf16", positive_prompt=PROMPT, negative_prompt="", quantization="disabled",
                  use_disk_cache=True, device="gpu")
    samples = node("sample", "WanVideoSampler", model=model, image_embeds=image_embeds, text_embeds=prompt,
                   multitalk_embeds=audio_embeds, steps=4, cfg=1.0, shift=3.0, seed=seed,
                   force_offload=True, scheduler="euler", riflex_freq_index=0)
    images = node("images", "WanVideoPassImagesFromSamples", samples=samples)
    if interpolate:
        images = node("rife", "RIFE VFI", ckpt_name="rife49.pth", frames=images, multiplier=2,
                      clear_cache_after_n_frames=10, fast_mode=True, ensemble=False, scale_factor=1.0,
                      dtype="float32", torch_compile=False, batch_size=1)
    node("video", "VHS_VideoCombine", images=images, audio=voice, frame_rate=FPS * (2 if interpolate else 1),
         loop_count=0, filename_prefix=prefix, format="video/h264-mp4", pix_fmt="yuv420p", crf=19,
         save_metadata=False, trim_to_audio=False, pingpong=False, save_output=True)
    return graph


def comfy_request(path, body=None, timeout=5):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(COMFY + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read() or b"{}")


def run_graph(graph, frames, deadline):
    offset = LOG.stat().st_size if LOG.exists() else 0
    last_report = float("-inf")
    done = 0
    started = time.monotonic()
    try:
        prompt_id = comfy_request("/prompt", {"prompt": graph})["prompt_id"]
    except urllib.error.HTTPError as error:
        # A missing class is reported in error.details with empty node_errors.
        # Keep messages limited to our own node names, never server input or URLs.
        try:
            with error:
                response = json.loads(error.read(65536))
        except (ValueError, UnicodeError):
            response = {}
        if not isinstance(response, dict):
            response = {}
        nodes = response.get("node_errors")
        failed = [key for key in graph if isinstance(nodes, dict) and key in nodes]
        reason = response.get("error")
        if not failed and isinstance(reason, dict):
            failed = [key for key in graph if reason.get("details") == f"Node ID '#{key}'"]
        if len(failed) == 1:
            key = failed[0]
            raise GraphError(key, f"HTTP {error.code}, {graph[key]['class_type']}") from None
        names = ", ".join(failed) or "unknown"
        raise RuntimeError(f"ComfyUI rejected graph ({error.code}), nodes: {names}") from None

    while time.monotonic() < deadline:
        if LOG.exists():
            with LOG.open("rb") as log:
                log.seek(offset)
                chunk = log.read()
                offset = log.tell()
            for end in re.findall(rb"Sampling audio indices \d+-(\d+):\s*100%", chunk):
                done = min(frames, max(done, int(end)))
        now = time.monotonic()
        if now - last_report >= 30:
            print(f"gen PROGRESSION images={done}/{frames} fps={done / max(now - started, 1):.2f}", flush=True)
            last_report = now
        history = comfy_request("/history/" + prompt_id).get(prompt_id)
        if history:
            state = history["status"]
            if state["status_str"] == "error":
                for kind, detail in state["messages"]:
                    if kind == "execution_error":
                        raise GraphError(detail.get("node_id"), detail.get("exception_type", "unknown"))
                raise GraphError(None, "unknown")
            files = history["outputs"].get("video", {}).get("gifs", [])
            for item in files:
                root = (ROOT / "output").resolve()
                output = (root / item["subfolder"] / item["filename"]).resolve()
                if item["type"] == "output" and output.is_relative_to(root) and output.suffix == ".mp4":
                    print(f"gen PROGRESSION images={frames}/{frames}", flush=True)
                    return output
            raise RuntimeError("ComfyUI did not produce an MP4")
        time.sleep(min(2, max(0, deadline - time.monotonic())))
    try:
        comfy_request("/interrupt", {})
    except OSError:
        pass
    raise TimeoutError("ComfyUI generation exceeded deadline")


class GraphError(RuntimeError):
    def __init__(self, node, error_type):
        super().__init__(f"ComfyUI node {node}: {error_type}")
        self.node = node


def generate(args):
    started = time.monotonic()
    frames = aligned_frames(duration(args.audio))
    configured_limit = os.getenv("IT_MAX_FRAMES")
    if configured_limit and frames > int(configured_limit):
        raise ValueError("Audio exceeds the configured IT_MAX_FRAMES budget")
    total, available = memory_bytes()
    free_vram, vram, arch, _ = gpu_info()
    frame_bytes = frames * args.width * args.height * 3 * 4
    floor = 16 * GIB + math.ceil(frame_bytes * 1.6)
    if total < floor or free_vram < 20 * 1024:
        print(f"gen MACHINE TROP PETITE: RAM conteneur~{total / GIB:.1f}Go, "
              f"plancher physique~{floor / GIB:.1f}Go, VRAM disponible {free_vram}MiB", flush=True)
        return 6
    interpolate = available >= frame_bytes * 3 * 1.6
    seed = secrets.randbits(32)
    prefix = "infinitetalk-" + secrets.token_hex(8)
    with tempfile.TemporaryDirectory(prefix=prefix + "-", dir=ROOT / "input") as directory:
        work = Path(directory)
        image = work / "image.png"
        audio = work / "padded.wav"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", args.image, "-frames:v", "1",
                        "-vf", f"scale={args.width}:{args.height}:force_original_aspect_ratio=increase,"
                        f"crop={args.width}:{args.height},setsar=1", "-threads", "1", str(image)],
                       check=True, timeout=30)
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", args.audio, "-af", "apad",
                        "-t", str(frames / FPS), "-ar", "16000", "-ac", "1", str(audio)],
                       check=True, timeout=30)
        try:
            for use_rife in ([True, False] if interpolate else [False]):
                graph = build_graph(f"{work.name}/{image.name}", f"{work.name}/{audio.name}", prefix,
                                    args.width, args.height, frames, arch, vram, use_rife, seed)
                try:
                    generated = run_graph(graph, frames, started + 5400)
                except (GraphError, ConnectionError, urllib.error.URLError) as error:
                    rife_failed = isinstance(error, GraphError) and error.node == "rife"
                    server_stopped = isinstance(error, (ConnectionError, urllib.error.URLError))
                    if not use_rife or not (rife_failed or server_stopped):
                        raise
                    print("gen Reprise à 25 images/s après une erreur avec RIFE", flush=True)
                    recovery_deadline = min(started + 5400, time.monotonic() + 90)
                    while True:
                        try:
                            comfy_request("/free", {"unload_models": True, "free_memory": True})
                            break
                        except (ConnectionError, urllib.error.URLError):
                            if time.monotonic() >= recovery_deadline:
                                raise
                            time.sleep(2)
                    continue
                shutil.move(generated, args.output)
                break
        finally:
            for artifact in (ROOT / "output").glob(prefix + "_*"):
                if artifact.is_file():
                    artifact.unlink()
    print(f"gen DONE in {time.monotonic() - started:.1f}s -> {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("audio")
    parser.add_argument("output")
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=1280)
    raise SystemExit(generate(parser.parse_args()))
