"""Claim and render avatar jobs using scoped, presigned media URLs."""
import collections
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from generate import comfy_request, duration, gpu_info, memory_bytes

UPLOAD_ATTEMPTS = 4
UPLOAD_SECONDS = 960
NETWORK_EXITS = {5, 6, 7, 16, 18, 28, 35, 52, 55, 56, 92, 95, 96}
PROGRESS = re.compile(r"gen PROGRESSION images=(\d+)/(\d+)")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class WorkerApi:
    def __init__(self, base, secret, pod, provider):
        if urllib.parse.urlsplit(base).scheme != "https" or not secret or not pod:
            raise ValueError("Missing or invalid worker configuration")
        self.url = base.rstrip("/") + "/api/workers/runpod/"
        self.headers = {"Content-Type": "application/json", "x-pipeline-secret": secret}
        self.identity = {"podId": pod, "provider": provider}
        self.opener = urllib.request.build_opener(NoRedirect())
        self.claim_method = "POST"

    def request(self, path, body=None):
        data = None if body is None else json.dumps({**self.identity, **body}).encode()
        request = urllib.request.Request(self.url + path, data, self.headers)
        with self.opener.open(request, timeout=30) as response:
            return json.loads(response.read() or b"{}")

    def claim(self):
        free, total, _, name = gpu_info()
        ram_total, ram_free = memory_bytes()
        machine = {"gpu": name, "gpuFreeMiB": free, "gpuTotalMiB": total,
                   "memoryAvailableBytes": ram_free, "memoryTotalBytes": ram_total}
        path = "claim?" + urllib.parse.urlencode({**self.identity, **machine})
        if self.claim_method == "POST":
            try:
                return self.request(path, machine).get("job")
            except urllib.error.HTTPError as error:
                if error.code != 405:
                    raise
                self.claim_method = "GET"  # Compatibility with the existing Avelomi route.
        return self.request(path).get("job")


def transfer(url, *, output=None, source=None, timeout):
    if urllib.parse.urlsplit(url).scheme != "https":
        raise ValueError("Media URL must use HTTPS")
    if source is None:
        args = ["--output", str(output)]
    else:
        args = ["--upload-file", str(source), "--header", "Content-Type: video/mp4",
                "--output", os.devnull]
    result = subprocess.run(
        ["curl", "--silent", "--proto", "=https", "--connect-timeout", "15",
         "--max-time", str(timeout), "--write-out", "%{http_code}", *args, "--", url],
        capture_output=True, text=True,
    )
    return result.returncode, int(result.stdout) if result.stdout.isdecimal() else 0


def succeeded(rc, status):
    return rc == 0 and 200 <= status < 300


def upload(url, path, *, send=transfer, clock=time.monotonic, sleep=time.sleep):
    deadline = clock() + UPLOAD_SECONDS
    rc = status = 0
    for attempt in range(UPLOAD_ATTEMPTS):
        remaining = deadline - clock()
        if remaining <= 0:
            break
        rc, status = send(url, source=path, timeout=min(240, remaining))
        if succeeded(rc, status):
            return
        retryable = status in (408, 429) or 500 <= status <= 599
        if not (retryable or ((status == 0 or 200 <= status < 300) and rc in NETWORK_EXITS)):
            break
        if attempt + 1 < UPLOAD_ATTEMPTS:
            sleep(min(2 ** attempt, max(0, deadline - clock())))
    raise RuntimeError(f"upload S3 echec (HTTP {status}, curl rc={rc})")


class JobProgress:
    def __init__(self, api, job_id, interval):
        self.api = api
        self.job_id = job_id
        self.interval = interval
        self.lines = collections.deque(maxlen=50)
        self.lock = threading.Lock()
        self.finished = threading.Event()
        self.started = time.monotonic()
        self.done = self.total = 0
        self.thread = threading.Thread(target=self.report, daemon=True)

    def append(self, line):
        line = line.rstrip()[-800:]
        with self.lock:
            self.lines.append(line)
            match = PROGRESS.search(line)
            if match:
                self.done, self.total = map(int, match.groups())
        print(line, flush=True)

    def snapshot(self):
        with self.lock:
            speed = self.done / max(1, time.monotonic() - self.started)
            return {
                "jobId": self.job_id, "status": "RUNNING", "framesDone": self.done,
                "framesTotal": self.total, "fps": round(speed, 2),
                "note": f"images={self.done}/{self.total} fps={speed:.2f}",
                "logsTail": "\n".join(self.lines),
            }

    def report(self):
        while not self.finished.is_set():
            try:
                self.api.request("progress", self.snapshot())
            except (OSError, ValueError):
                print("Progress update could not be delivered", flush=True)
            self.finished.wait(self.interval)


def render(job, progress, directory):
    image, audio, video = (directory / name for name in ("image", "audio", "avatar.mp4"))
    for name, path in (("image", image), ("audio", audio)):
        rc, status = transfer(job[name + "Url"], output=path, timeout=120)
        if not succeeded(rc, status):
            raise RuntimeError(f"download {name} echec (HTTP {status}, curl rc={rc})")
    audio_seconds = duration(audio)
    command = [sys.executable, str(Path(__file__).with_name("generate.py")), str(image), str(audio), str(video),
               "--width", str(int(job.get("width", 720))), "--height", str(int(job.get("height", 1280)))]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace",
                          env={**os.environ, "WORKER_SECRET": ""}) as process:
        def read_output():
            for line in process.stdout:
                progress.append(line)

        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
        try:
            rc = process.wait(timeout=7200)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise RuntimeError("generate exceeded 7200 seconds") from None
        finally:
            reader.join(timeout=2)
        if rc:
            raise RuntimeError(f"generate rc={rc}\n" + progress.snapshot()["logsTail"][-1800:])
    video_seconds = duration(video)
    upload(job["uploadUrl"], video)
    return {"status": "completed", "videoS3Key": job["outputKey"], "videoUrl": job.get("outputUrl"),
            "audioSec": audio_seconds, "videoSec": video_seconds}


def process_job(api, job, heartbeat):
    started = time.monotonic()
    progress = JobProgress(api, job["jobId"], heartbeat)
    progress.thread.start()
    try:
        with tempfile.TemporaryDirectory(prefix="infinitetalk-job-") as directory:
            result = render(job, progress, Path(directory))
    except RuntimeError as error:
        result = {"status": "failed", "error": str(error)}
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
        result = {"status": "failed", "error": f"Worker failed ({type(error).__name__})"}
    finally:
        progress.finished.set()
        progress.thread.join(timeout=31)
        try:
            comfy_request("/free", {"unload_models": True, "free_memory": True})
        except (OSError, ValueError):
            print("ComfyUI memory cleanup failed", flush=True)
    result.update(jobId=job["jobId"], videoId=job["videoId"],
                  durationMs=round(1000 * (time.monotonic() - started)))
    api.request("complete", result)


def positive_seconds(name, default):
    value = float(os.getenv(name, default))
    if not 0 < value < float("inf"):
        raise ValueError(f"Invalid interval: {name}")
    return value


def main():
    novita = os.getenv("NOVITA_WORKER_NAME")
    api = WorkerApi(os.environ["MASSCONTENT_BASE_URL"], os.environ["WORKER_SECRET"],
                    novita or os.getenv("RUNPOD_POD_ID"), "novita" if novita else "runpod")
    idle_limit = positive_seconds("IDLE_EXIT_SECONDS", 600)
    poll = positive_seconds("POLL_EMPTY_SECONDS", 10)
    heartbeat = positive_seconds("HEARTBEAT_SECONDS", 45)
    idle_since = time.monotonic()
    try:
        while time.monotonic() - idle_since < idle_limit:
            try:
                job = api.claim()
            except (OSError, ValueError, subprocess.SubprocessError):
                job = None
                print("Claim unavailable", flush=True)
            if job:
                process_job(api, job, heartbeat)
                idle_since = time.monotonic()
            else:
                time.sleep(max(0, min(poll, idle_limit - (time.monotonic() - idle_since))))
    finally:
        try:
            api.request("terminate", {})
        except (OSError, ValueError):
            print("Termination request could not be delivered", flush=True)


if __name__ == "__main__":
    main()
