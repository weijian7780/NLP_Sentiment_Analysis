"""Set up and open the Sentiment Checker with Ollama.

    python start.py

The first start takes a while: it adds all three models to Ollama (two of them are downloaded,
about 2.9 GB) and installs the app's library in its own folder. After that, it only opens the app.
"""
import os
import shutil
import subprocess
import sys
import time
import venv
import webbrowser
from pathlib import Path
from urllib.request import urlopen

from evaluate_ollama import OLLAMA, call

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "models"  # holds the fine-tuned model file and its Modelfile
ENVIRONMENT = HERE / "env"
READY = ENVIRONMENT / "ready.txt"
PAGE = "http://localhost:8502"  # not 8501, Streamlit's usual address, in case another app uses it

FINE_TUNED = "qwen2.5-nusax:1.5b"
ORIGINALS = ("qwen2.5:1.5b", "qwen2.5:3b")


def answers(address):
    """Is something running at this address?"""
    try:
        with urlopen(address, timeout=3):
            return True
    except OSError:
        return False


def wait_for(address, seconds, program):
    """Wait until an address answers, or give up if its program stops."""
    end = time.monotonic() + seconds
    while time.monotonic() < end and program.poll() is None:
        if answers(address):
            return True
        time.sleep(0.5)
    return answers(address)


def find_ollama():
    """The Ollama program, also when it is installed but not on the PATH yet."""
    usual = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    return shutil.which("ollama") or (str(usual) if usual.exists() else None)


def installed():
    return {model["name"] for model in call("/api/tags")["models"]}


def add_models(ollama):
    """Make sure all three models are in Ollama. The app does not open without them."""
    if FINE_TUNED not in installed():
        if not (MODELS / "Modelfile").exists():
            raise SystemExit(f"The model files are missing. They should be in {MODELS}")
        print("Adding the fine-tuned model to Ollama...", flush=True)
        subprocess.run([ollama, "create", FINE_TUNED, "-f", "Modelfile"], cwd=MODELS, check=True)
    for model in ORIGINALS:
        if model not in installed():
            print(f"\nDownloading {model}. This is only needed once...", flush=True)
            subprocess.run([ollama, "pull", model], check=True)

    missing = {FINE_TUNED, *ORIGINALS} - installed()
    if missing:
        raise SystemExit(f"These models are still missing: {', '.join(sorted(missing))}. Please try again.")
    print("All three models are ready.", flush=True)


def prepare_library():
    """Install Streamlit in its own folder, so it cannot affect other Python projects."""
    python = ENVIRONMENT / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not READY.exists():  # also repeats an installation that was interrupted
        print("\nInstalling the app's library. This can take a few minutes...", flush=True)
        venv.create(ENVIRONMENT, clear=True, with_pip=True)
        subprocess.run([python, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                        "-r", HERE / "requirements.txt"], check=True)
        READY.write_text("ok\n", encoding="utf-8")
    return python


def main():
    if answers(PAGE + "/_stcore/health"):
        print(f"The app is already running. Opening {PAGE}")
        webbrowser.open(PAGE)
        return
    ollama = find_ollama()
    if not ollama:
        raise SystemExit("Ollama is not installed. Get it from https://ollama.com/download, then try again.")

    started = None
    try:
        if not answers(OLLAMA):
            print("Starting Ollama...", flush=True)
            started = subprocess.Popen([ollama, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if not wait_for(OLLAMA, 60, started):
                raise SystemExit("Ollama did not start. Open Ollama yourself, then try again.")
        add_models(ollama)
        python = prepare_library()

        print("\nOpening the app...", flush=True)
        app = subprocess.Popen([python, "-m", "streamlit", "run", "app.py", "--server.port=8502",
                                "--server.headless=true", "--browser.serverAddress=localhost"], cwd=HERE)
        try:
            if not wait_for(PAGE + "/_stcore/health", 90, app):
                raise SystemExit("The app did not start.")
            print(f"\nThe app is running at {PAGE}\nKeep this window open. Close it to stop the app.", flush=True)
            webbrowser.open(PAGE)
            app.wait()
        finally:
            app.terminate()
    except subprocess.CalledProcessError:
        raise SystemExit("Something went wrong in the last step. Check your internet and try again.")
    except KeyboardInterrupt:
        print("\nThe app has stopped.")
    finally:
        if started:
            started.terminate()


if __name__ == "__main__":
    main()
