import argparse
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys

from run_local import local_child_environment


PROJECT = Path(__file__).resolve().parent
PASSWORD_FILE = PROJECT / ".study-deployment.json"
PASSWORD_NAMES = ("STUDY_DEPLOY_ADMIN_PASSWORD", "STUDY_DEPLOY_APP_PASSWORD")


def deployment_passwords():
    if not PASSWORD_FILE.exists():
        values = {key: secrets.token_urlsafe(32) for key in PASSWORD_NAMES}
        with os.fdopen(os.open(PASSWORD_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as output:
            json.dump(values, output)
    values = json.loads(PASSWORD_FILE.read_text(encoding="utf-8"))
    if not isinstance(values, dict) or set(values) != set(PASSWORD_NAMES) or not all(
        isinstance(value, str) and value for value in values.values()
    ):
        raise ValueError("The local Docker password file is incomplete.")
    return values


def main():
    parser = argparse.ArgumentParser(description="Manage the local Docker study app and its PostgreSQL database.")
    parser.add_argument("command", choices=["up", "down", "logs", "check"])
    args = parser.parse_args()
    command = ["docker", "compose"]
    actions = {"up": ["up", "--build", "--wait"], "down": ["down"], "logs": ["logs", "--tail", "60"],
               "check": ["config", "--quiet"]}
    try:
        env = local_child_environment()
        if args.command == "up":
            subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], env=env, check=True)
            subprocess.run([sys.executable, str(PROJECT / "run_local.py"), "--setup-only"], cwd=PROJECT, env=env, check=True)
        env.update(deployment_passwords())
        result = subprocess.run(command + actions[args.command], cwd=PROJECT, env=env, check=False)
        if args.command == "up" and result.returncode == 0:
            print("Open http://127.0.0.1:8501 to create your account.")
        return result.returncode
    except subprocess.CalledProcessError as error:
        print("The Docker or model setup step failed. See the error above.", file=sys.stderr)
        return error.returncode
    except (OSError, ValueError):
        print("Could not start the deployment. Check Docker installation and access to the project folder.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
