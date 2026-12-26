import argparse
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
from platform import machine
import shutil
import socket
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

from local_model import CHAT_MODEL, CHAT_PORT, CHAT_URL, EMBEDDING_PORT, EMBEDDING_URL, LOCAL_CONNECTION


PROJECT = Path(__file__).resolve().parent
RUNTIME = PROJECT.parent / "study-agent-local-runtime"
SERVER = RUNTIME / "bin" / ("llama-server.exe" if sys.platform == "win32" else "llama-server")
CHAT_FILE = RUNTIME / "models" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
EMBEDDING_FILE = RUNTIME / "models" / "all-minilm.gguf"


def local_child_environment():
    env = os.environ.copy()
    for name in ("OPENAI_API_KEY", "GROQ_API_KEY"):
        env.pop(name, None)
    return env


def download(path, url, sha256):
    if path.is_file():
        with path.open("rb") as existing:
            if hashlib.file_digest(existing, "sha256").hexdigest() == sha256:
                return

    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {path.name}...", flush=True)
    request = Request(url, headers={"User-Agent": "Personal AI Study Agent"})
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as output:
        temporary = Path(output.name)
        try:
            with urlopen(request, timeout=60) as source:
                shutil.copyfileobj(source, output, 1024 * 1024)
            output.close()
            with temporary.open("rb") as saved:
                if hashlib.file_digest(saved, "sha256").hexdigest() != sha256:
                    raise RuntimeError(f"The download checksum did not match for {path.name}.")
            temporary.replace(path)
        finally:
            output.close()
            temporary.unlink(missing_ok=True)


def setup():
    if not SERVER.is_file():
        archive = RUNTIME / "llama-b7793-bin-win-cpu-x64.zip"
        download(
            archive,
            "https://github.com/ggml-org/llama.cpp/releases/download/b7793/" + archive.name,
            "8b2dc2964078f333727aadc21062ec657dce80dae0fdfb489fb799fa82a72678",
        )
        with ZipFile(archive) as package:
            package.extractall(SERVER.parent)
        archive.unlink()
    download(
        CHAT_FILE,
        "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/"
        "91cad51170dc346986eccefdc2dd33a9da36ead9/" + CHAT_FILE.name,
        "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
    )
    embedding_hash = "797b70c4edf85907fe0a49eb85811256f65fa0f7bf52166b147fd16be2be4662"
    download(
        EMBEDDING_FILE,
        f"https://registry.ollama.ai/v2/library/all-minilm/blobs/sha256:{embedding_hash}",
        embedding_hash,
    )


def stop_server(process):
    if process.poll() is None:
        process.terminate()
        process.wait()


def start_server(stack, port, model, alias, options):
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as error:
            raise RuntimeError(f"Port {port} is already in use. Close the other local study session first.") from error

    log_path = RUNTIME / f"{alias}.log"
    log = stack.enter_context(log_path.open("wb"))
    process = subprocess.Popen(
        [str(SERVER), "--host", "127.0.0.1", "--port", str(port), "--model", str(model),
         "--alias", alias, "--n-gpu-layers", "0", "--parallel", "1", "--threads", "4", *options],
        stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=local_child_environment(),
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )
    stack.callback(stop_server, process)
    return process, log_path


def wait_for_server(address, process, log_path):
    deadline = monotonic() + 60
    while process.poll() is None and monotonic() < deadline:
        try:
            with LOCAL_CONNECTION.open(f"{address}/health", timeout=2):
                if process.poll() is None:
                    return
        except (URLError, TimeoutError):
            sleep(0.25)
    raise RuntimeError(f"The local model did not start. See {log_path}.")


def main():
    parser = argparse.ArgumentParser(description="Run the study agent with the downloaded local models.")
    parser.add_argument("--setup", action="store_true", help="Download and verify the runtime and models first.")
    parser.add_argument("--setup-only", action="store_true", help="Download and verify the Windows runtime and models, then exit.")
    parser.add_argument("--web", action="store_true", help="Open the browser interface instead of the terminal tutor.")
    parser.add_argument("--web-address", choices=["127.0.0.1", "0.0.0.0"], default="127.0.0.1",
                        help="Browser interface bind address. The Docker configuration publishes only to localhost.")
    args = parser.parse_args()

    if sys.platform not in {"win32", "linux"} or machine().casefold() not in {"amd64", "x86_64"}:
        parser.error("This launcher requires 64-bit Windows or Linux on an Intel or AMD processor.")
    if args.web_address != "127.0.0.1" and os.getenv("STUDY_REQUIRE_LOGIN") != "1":
        parser.error("Binding outside localhost requires sign-in mode.")
    try:
        if args.setup or args.setup_only:
            if sys.platform != "win32":
                parser.error("Use the bundled Docker configuration to set up the Linux runtime.")
            setup()
        if args.setup_only:
            return 0
        if not all(path.is_file() for path in (SERVER, CHAT_FILE, EMBEDDING_FILE)):
            parser.error("Local AI files are missing. Run this command again with --setup.")

        print("Starting the local study models...", flush=True)
        with ExitStack() as stack:
            chat_server = start_server(stack, CHAT_PORT, CHAT_FILE, CHAT_MODEL, ["--ctx-size", "8192", "--jinja"])
            embedding_server = start_server(stack, EMBEDDING_PORT, EMBEDDING_FILE, "all-minilm", [
                "--embedding", "--pooling", "mean", "--ctx-size", "8192", "--batch-size", "8192", "--ubatch-size", "8192",
            ])
            wait_for_server(CHAT_URL, *chat_server)
            wait_for_server(EMBEDDING_URL, *embedding_server)
            env = {**local_child_environment(), "STUDY_AI_PROVIDER": "local"}
            command = [sys.executable, str(PROJECT / "study_agent.py")]
            if args.web:
                command = [
                    sys.executable, "-m", "streamlit", "run", str(PROJECT / "web_app.py"),
                    "--server.address", args.web_address, "--server.headless", "true",
                    "--browser.gatherUsageStats", "false",
                ]
            return subprocess.call(command, cwd=PROJECT, env=env)
    except (OSError, RuntimeError) as error:
        print(f"Local AI setup could not finish. {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
