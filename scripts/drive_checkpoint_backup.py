"""Authorize and copy run artifacts using only the Google Drive drive.file scope."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path

SCOPE = "https://www.googleapis.com/auth/drive.file"
DEFAULT_TOKEN = Path.home() / ".local/state/fusion3d/drive-token.json"


def save_private(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Open with private permissions from the first write, including when replacing a token.
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        os.fchmod(stream.fileno(), 0o600)
        stream.write(content)


def authorize(client_file, token):
    from google_auth_oauthlib.flow import InstalledAppFlow

    token = Path(token).resolve()
    project = Path(__file__).resolve().parents[1]
    if token.is_relative_to(project):
        raise ValueError("Keep OAuth tokens outside the source repository")
    configuration = json.loads(Path(client_file).read_text())
    if "installed" not in configuration:
        raise ValueError("Create an OAuth client of type Desktop app")
    flow = InstalledAppFlow.from_client_config(configuration, scopes=[SCOPE])
    credentials = flow.run_local_server(
        host="127.0.0.1",
        port=0,
        access_type="offline",
        prompt="consent",
        include_granted_scopes="false",
    )
    if credentials.granted_scopes and set(credentials.granted_scopes) != {SCOPE}:
        raise ValueError("Google granted unexpected scopes; do not use this authorization")
    save_private(token, credentials.to_json())
    print(f"Authorization saved locally: {token}")
    print(f"Requested scope: {SCOPE}")


def upload(run, token, state_path):
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseUpload

    run = Path(run).resolve()
    if not (run / "config.json").is_file():
        raise ValueError("Select a training run directory containing config.json")
    token = Path(token)
    saved = json.loads(token.read_text())
    if set(saved.get("scopes", [])) != {SCOPE}:
        raise ValueError("Use a new authorization requesting only drive.file")
    credentials = Credentials.from_authorized_user_info(saved, scopes=[SCOPE])
    if not credentials.valid:
        credentials.refresh(Request())
        save_private(token, credentials.to_json())
    service = build("drive", "v3", credentials=credentials, cache_discovery=False)
    state_path = Path(state_path)
    state = json.loads(state_path.read_text()) if state_path.exists() else {"runs": {}}

    def folder(name, parent=None):
        body = {"name": name, "mimeType": "application/vnd.google-apps.folder"}
        if parent:
            body["parents"] = [parent]
        return service.files().create(body=body, fields="id").execute()["id"]

    def save_state():
        state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(state_path)

    if "folder" not in state:
        state["folder"] = folder("cv-lidar-camera-fusion")
        save_state()
    key = str(run)
    if key not in state["runs"]:
        state["runs"][key] = {
            "folder": folder(f"{run.parent.name}-{run.name}", state["folder"]),
            "files": {},
        }
        save_state()
    remote = state["runs"][key]
    for path in sorted(run.iterdir()):
        if (
            not path.is_file()
            or path.is_symlink()
            or path.suffix
            not in {
                ".pt",
                ".json",
                ".csv",
                ".png",
                ".txt",
            }
        ):
            continue
        # Read one snapshot: checkpoint writers replace files atomically during training.
        # The same snapshot is hashed and uploaded, even if the live file changes meanwhile.
        content = path.read_bytes()
        checksum = hashlib.sha256(content).hexdigest()
        previous = remote["files"].get(path.name)
        if previous and previous["sha256"] == checksum:
            continue
        media = MediaIoBaseUpload(io.BytesIO(content), mimetype="application/octet-stream")
        if previous:
            response = service.files().update(fileId=previous["id"], media_body=media).execute()
            file_id = response.get("id", previous["id"])
        else:
            response = (
                service.files()
                .create(
                    body={"name": path.name, "parents": [remote["folder"]]},
                    media_body=media,
                    fields="id",
                )
                .execute()
            )
            file_id = response["id"]
        remote["files"][path.name] = {"id": file_id, "sha256": checksum}
        save_state()
        print(f"Copied: {path.name}")
    print(f"Backup folder: https://drive.google.com/drive/folders/{remote['folder']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    login = commands.add_parser("authorize")
    login.add_argument("--client-file", required=True)
    login.add_argument("--token", default=str(DEFAULT_TOKEN))
    backup = commands.add_parser("upload")
    backup.add_argument("--run", required=True)
    backup.add_argument("--token", default=str(DEFAULT_TOKEN))
    backup.add_argument("--state", default="outputs/drive-backup.json")
    args = parser.parse_args()
    if args.command == "authorize":
        authorize(args.client_file, args.token)
    else:
        upload(args.run, args.token, args.state)
