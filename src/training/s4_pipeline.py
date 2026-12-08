"""S4 Drive, checkpoint and attempt operations shared by the runner and tests."""
import calendar
import collections
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
import uuid
import zipfile

REVISION = "S4-pilot-autosave-v5"
NOTE = "chỉ kiểm tra pipeline, không phải kết quả"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


_DIRS_READY = set()


def _mkdir_once(p):
    if str(p) not in _DIRS_READY:
        Path(p).mkdir(parents=True, exist_ok=True)
        _DIRS_READY.add(str(p))


def write_json(path, value):
    """Atomic local state write; persistent artifacts use unique paths instead."""
    path = Path(path)
    _mkdir_once(path.parent)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def save_once(path, data):
    path = Path(path)
    _mkdir_once(path.parent)
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"Artifact đã có nội dung khác: {path}")
        return
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".partial")
    with tmp.open("xb") as f:
        f.write(data)
    if tmp.read_bytes() != data:
        raise OSError(f"Artifact copy chưa khớp: {tmp}")
    # Unique attempt paths have one writer. Publish only the closed full file.
    os.replace(tmp, path)


def save_json_once(path, value):
    save_once(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def read_jsonl(path):
    lines = Path(path).read_bytes().split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    result = []
    for i, line in enumerate(lines):
        if not line.strip():
            raise ValueError(f"Dòng rỗng giữa file: {path}:{i}; chưa sửa dữ liệu.")
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"Dòng JSON không phải object: {path}:{i}")
        result.append(row)
    return result


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_filter(source, dropped):
    """Filter ids refer to original source row numbers, never shuffled positions."""
    source = Path(source)
    rows = read_jsonl(source)
    if not rows:
        raise ValueError("Dữ liệu nguồn rỗng.")
    ids = {}
    for entry in dropped:
        stem, sep, suffix = str(entry.get("question_id", "")).rpartition(":")
        if not sep or stem != source.stem or not suffix.isdecimal():
            raise ValueError(f"Bộ lọc không thuộc file {source.name}: {entry}")
        i = int(suffix)
        if i in ids or not 0 <= i < len(rows):
            raise ValueError(f"ID trùng hoặc ngoài nguồn: {entry['question_id']}")
        if entry.get("db_id") != rows[i].get("db_id"):
            raise ValueError(f"DB không khớp nguồn tại dòng {i}")
        reason = entry.get("reason")
        if reason not in ("empty", "slow", "error"):
            raise ValueError(f"Lý do loại không hợp lệ: {reason}")
        if reason == "empty" and entry.get("n_rows") != 0:
            raise ValueError("Gold empty phải có n_rows=0")
        if reason == "slow" and entry.get("gold_runtime_rerun_s") is None:
            raise ValueError("Gold slow phải được kiểm tra lại theo script chung.")
        ids[i] = entry
    kept = []
    for i, row in enumerate(rows):
        if not all(row.get(k) for k in ("db_id", "question", "SQL")):
            raise ValueError(f"Nguồn thiếu db_id/question/SQL tại dòng {i}")
        if i not in ids:
            item = dict(row)
            item.setdefault("question_id", f"{source.stem}:{i}")
            kept.append(item)
    if not kept:
        raise ValueError("Bộ lọc loại toàn bộ dữ liệu; chưa tạo đầu vào pilot.")
    qids = [str(r.get("question_id", "")) for r in kept]
    if not all(qids) or len(set(qids)) != len(qids):
        raise ValueError("question_id của dữ liệu giữ lại rỗng hoặc trùng.")
    summary = dict(n_total=len(rows), n_dropped=len(ids), n_kept=len(kept),
                   by_reason=dict(collections.Counter(r["reason"] for r in dropped)),
                   by_db=dict(collections.Counter(r["db_id"] for r in dropped)))
    return kept, summary


def ensure_dbs(project, required, flat="/content/bird_db", bird="/content/bird"):
    """Extract missing DBs only, into local disk. Shared archives are read-only."""
    project, flat, bird = Path(project), Path(flat), Path(bird)
    required = set(required)
    if any(not isinstance(x, str) or Path(x).name != x or x in ("", ".", "..") for x in required):
        raise ValueError("db_id không hợp lệ")
    flat.mkdir(parents=True, exist_ok=True)
    missing = {d for d in required if not (flat / f"{d}.sqlite").is_file()}
    roots = (bird / "train/train_databases", bird / "dev_20240627/dev_databases")
    for db in list(missing):
        for root in roots:
            candidate = root / db / f"{db}.sqlite"
            if candidate.is_file():
                os.link(candidate, flat / f"{db}.sqlite")
                missing.remove(db)
                break
    for outer_name, inner_name, local_parent in (
        ("train.zip", "train_databases.zip", bird / "train"),
        ("dev.zip", "dev_databases.zip", bird / "dev_20240627"),
    ):
        if not missing:
            break
        archive = project / "data/bird" / outer_name
        local_parent.mkdir(parents=True, exist_ok=True)
        nested = local_parent / inner_name
        if not nested.is_file():
            print(f"Đang đọc {outer_name} và lưu {inner_name} vào ổ local; không cần GPU.", flush=True)
            with zipfile.ZipFile(archive) as outer:
                candidates = [i for i in outer.infolist()
                              if Path(i.filename).name == inner_name and not i.filename.startswith("__MACOSX/")]
                if len(candidates) != 1:
                    raise ValueError(f"Không tìm thấy ZIP lồng duy nhất trong {archive}")
                info = candidates[0]
                if shutil.disk_usage(flat).free < info.file_size + 4 * 2**30:
                    raise OSError("Ổ local chưa đủ chỗ cho ZIP lồng và DB; không sửa dữ liệu Drive.")
                temp = nested.with_suffix(".zip.partial")
                with outer.open(info) as src, temp.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
                os.replace(temp, nested)
        with zipfile.ZipFile(nested) as z:
            members = {}
            for info in z.infolist():
                p = Path(info.filename)
                if p.suffix == ".sqlite" and p.stem in missing and not info.filename.startswith("__MACOSX/"):
                    if p.stem in members:
                        raise ValueError(f"Có nhiều DB cùng tên trong ZIP: {p.stem}")
                    members[p.stem] = info
            total = sum(x.file_size for x in members.values())
            if shutil.disk_usage(flat).free < total + 2 * 2**30:
                raise OSError("Ổ local chưa đủ chỗ giải nén các DB cần dùng.")
            for db, info in members.items():
                print("Đang giải nén DB:", db, flush=True)
                dest = flat / f"{db}.sqlite"
                temp = dest.with_suffix(".sqlite.partial")
                with z.open(info) as src, temp.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
                timestamp_ns = calendar.timegm(info.date_time) * 10**9
                os.utime(temp, ns=(timestamp_ns, timestamp_ns))
                os.replace(temp, dest)
                missing.remove(db)
    if missing:
        raise FileNotFoundError(f"Thiếu DB sau khi đọc ZIP: {sorted(missing)}")
    for db in required:
        with (flat / f"{db}.sqlite").open("rb") as f:
            if f.read(16) != b"SQLite format 3\x00":
                raise ValueError(f"File DB không có header SQLite hợp lệ: {db}")
    print(f"DB local đã đủ: {len(required)} DB.", flush=True)
    return flat


def read_metrics(path):
    """Read the sole stream of this attempt, tolerating one partial final line."""
    path = Path(path)
    if not path.is_file():
        return [], b""
    raw = path.read_bytes()
    lines = raw.split(b"\n")
    rows, complete = [], []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break
            raise
        if not isinstance(row, dict):
            raise ValueError("Metric không phải object JSON")
        rows.append(row)
        complete.append(line + b"\n")
    return rows, b"".join(complete)


def copy_checkpoint(source, destination):
    """Restore the receipt's named files directly, including the native manifest."""
    source, destination = Path(source), Path(destination)
    if not (source / "COMPLETE").is_file():
        return False
    sidecar = source.parent / "_durable" / (source.name + ".json")
    if sidecar.is_file():
        inventory = validate_durable_checkpoint(source, verify_files=False, require_adapter=False)["files"]
    else:
        inventory = {p.relative_to(source).as_posix(): sha256(p) for p in source.rglob("*") if p.is_file()}
    if (destination / "COMPLETE").is_file():
        existing = {p.relative_to(destination).as_posix(): sha256(p) for p in destination.rglob("*") if p.is_file()}
        if existing != inventory:
            raise ValueError("Checkpoint trong cache khác với nguồn")
        return True
    destination.mkdir(parents=True, exist_ok=True)
    for name in [*sorted(inventory.keys() - {"COMPLETE"}), "COMPLETE"]:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file() or sha256(target) != inventory[name]:
            shutil.copyfile(source / name, target)
        if sha256(target) != inventory[name]:
            raise OSError(f"Checksum của bản copy khác nguồn: {name}")
    return True


def sync_attempt(spec, final=False):
    local, remote = Path(spec["local_dir"]), Path(spec["remote_dir"])
    _mkdir_once(remote)
    save_json_once(remote / "attempt.json", spec)
    metrics = local / "output/train/grpo_3b/metrics.jsonl"
    rows, data = read_metrics(metrics)
    updates = [r for r in rows if r.get("event") == "optimizer_update" and r.get("optimizer_updated") is True]
    restored = [r.get("step", 0) for r in rows if r.get("event") == "resume"]
    step = max([r["step"] for r in updates] + restored + [spec.get("resume", {}).get("step", 0)])
    name = "final.jsonl" if final else f"step_{step:04d}.jsonl"
    dest = remote / "metrics" / name
    if data and (final or not dest.exists()):
        save_once(dest, data)
    ckpts = []
    drive_root = spec.get("overrides", {}).get("S4_DRIVE_CHECKPOINT_DIR")
    if drive_root:
        for folder in sorted(Path(drive_root).glob("checkpoint-*")):
            try:
                validate_durable_checkpoint(folder, verify_files=False)
                ckpts.append(str(folder))
            except (OSError, ValueError):
                continue
        previous = spec.get("resume", {}).get("path")
        if previous and Path(previous, "COMPLETE").is_file():
            ckpts.append(previous)
    else:
        for folder in sorted((local / "output/train/grpo_3b").glob("checkpoint-*")):
            if folder.is_dir() and (folder / "COMPLETE").is_file():
                target = remote / "train/grpo_3b" / folder.name
                if copy_checkpoint(folder, target):
                    ckpts.append(str(target))
    if final:
        log = local / "launcher.log"
        if log.is_file():
            save_once(remote / "launcher.log", log.read_bytes())
        env_file = local / "output/train/grpo_3b/environment.json"
        if env_file.is_file():
            save_once(remote / "environment.json", env_file.read_bytes())
        for item in (local / "output").glob("dependency_snapshot*.json"):
            save_once(remote / item.name, item.read_bytes())
    return dict(step=step, snapshots=str(remote / "metrics"), checkpoints=ckpts,
                metrics_sha256=hashlib.sha256(data).hexdigest() if data else None)


def process_identity(pid):
    try:
        fields = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()
        return dict(pid=int(pid), state=fields[0], ppid=int(fields[1]), start_ticks=fields[19])
    except (OSError, ValueError, IndexError):
        return None


def is_same_process(identity):
    current = process_identity(identity["pid"]) if identity else None
    return bool(current and current["start_ticks"] == identity["start_ticks"] and current["state"] != "Z")


def stop_tree(identity):
    """Target one recorded process tree, including detached Jupyter kernels."""
    if not is_same_process(identity):
        return
    all_processes = []
    for path in Path("/proc").iterdir():
        if path.name.isdecimal():
            value = process_identity(int(path.name))
            if value:
                all_processes.append(value)
    selected = [identity]
    known = {identity["pid"]}
    while True:
        new = [p for p in all_processes if p["ppid"] in known and p["pid"] not in known]
        if not new:
            break
        selected.extend(new)
        known.update(p["pid"] for p in new)
    for item in reversed(selected):
        if is_same_process(item):
            try:
                os.kill(item["pid"], signal.SIGTERM)
            except ProcessLookupError:
                pass
    end = time.monotonic() + 5
    while time.monotonic() < end and any(is_same_process(p) for p in selected):
        time.sleep(0.1)
    for item in reversed(selected):
        if is_same_process(item):
            try:
                os.kill(item["pid"], signal.SIGKILL)
            except ProcessLookupError:
                pass


def supervise(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    local = Path(spec["local_dir"])
    state_path = local / "state.json"
    state = dict(attempt_id=spec["attempt_id"], supervisor=process_identity(os.getpid()),
                 started_unix=time.time(), runner_exit_code=None, phase="STARTING", last_sync_error=None)
    write_json(state_path, state)
    try:
        save_json_once(Path(spec["remote_dir"]) / "attempt.json", spec)
        with (local / "launcher.log").open("w", encoding="utf-8") as log:
            log.write(NOTE + "\n")
            log.flush()
            child = subprocess.Popen(spec["command"], cwd=spec["repo"], stdout=log,
                                     stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            state.update(runner=process_identity(child.pid), phase="RUNNING")
            write_json(state_path, state)
            last_sync = 0.0
            while child.poll() is None:
                if (local / "STOP_REQUESTED").exists():
                    state["phase"] = "STOPPING"
                    write_json(state_path, state)
                    stop_tree(state.get("runner"))
                if time.monotonic() - last_sync >= 30:
                    try:
                        state["sync"] = sync_attempt(spec)
                        state["last_sync_error"] = None
                    except Exception as exc:
                        state["last_sync_error"] = str(exc)
                    try:
                        write_json(Path(spec["remote_dir"]) / "live_status.json", dict(state, heartbeat_unix=time.time()))
                    except Exception as exc:
                        state["last_sync_error"] = str(exc)
                    last_sync = time.monotonic()
                state["heartbeat_unix"] = time.time()
                write_json(state_path, state)
                time.sleep(2)
            state.update(runner_exit_code=child.wait(), phase="STOPPED" if (local / "STOP_REQUESTED").exists() else "ENDED",
                         ended_unix=time.time())
        write_json(state_path, state)
        try:
            state["sync"] = sync_attempt(spec, final=True)
            state["last_sync_error"] = None
            save_json_once(Path(spec["remote_dir"]) / "completion.json", state)
            write_json(Path(spec["remote_dir"]) / "live_status.json", state)
        except Exception as exc:
            state["last_sync_error"] = str(exc)
        write_json(state_path, state)
        return 0 if state["runner_exit_code"] == 0 else 1
    except BaseException as exc:
        state.update(phase="SUPERVISOR_ERROR", error=str(exc))
        write_json(state_path, state)
        raise


def validate_durable_checkpoint(path, expected=None, verify_files=True, require_adapter=True):
    path = Path(path)
    receipt_path = path.parent / "_durable" / (path.name + ".json")
    if not (path / "COMPLETE").is_file() or not receipt_path.is_file():
        raise ValueError("Thiếu COMPLETE hoặc biên nhận checkpoint đã đọc lại")
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("schema") != 1 or type(receipt.get("step")) is not int or receipt["step"] < 1:
        raise ValueError("Biên nhận checkpoint không hợp lệ")
    if path.name != f"checkpoint-{receipt['step']}" or receipt.get("checkpoint_name") != path.name:
        raise ValueError("Tên checkpoint không khớp bước đã lưu")
    expected = expected or {}
    for key, value in expected.items():
        if key == "contract":
            if any(receipt.get("contract", {}).get(k) != v for k, v in value.items()):
                raise ValueError("Contract checkpoint không khớp")
        elif receipt.get(key) != value:
            raise ValueError(f"Checkpoint không khớp {key}")
    inventory = receipt.get("files", {})
    if not isinstance(inventory, dict) or not {"training_state.pt", "COMPLETE"}.issubset(inventory):
        raise ValueError("Checkpoint thiếu trạng thái optimizer/RNG")
    if require_adapter:
        needed = {"adapter_config.json", "tokenizer_config.json", "reference/adapter_config.json"}
        if not needed.issubset(inventory):
            raise ValueError("Checkpoint thiếu adapter/tokenizer/reference")
        for prefix in ("", "reference/"):
            if not any(prefix + name in inventory for name in ("adapter_model.safetensors", "adapter_model.bin")):
                raise ValueError("Checkpoint thiếu weights adapter")
    for relative, digest in inventory.items():
        p = Path(relative)
        if (not p.parts or p.is_absolute() or ".." in p.parts or relative != p.as_posix()
                or not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError("Đường dẫn/hash payload không hợp lệ")
    if verify_files:
        actual = {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()}
        # A mount can list fewer entries just after a write. Every expected file is read by name below.
        if actual - set(inventory):
            raise ValueError("Danh sách file checkpoint khác biên nhận")
        for relative, digest in inventory.items():
            if sha256(path / relative) != digest:
                raise ValueError(f"Checksum checkpoint sai: {relative}")
    return receipt


def select_resume_checkpoint(run_dir, expected):
    candidates, rejected = [], []
    for path in Path(run_dir).glob("attempts/*/train/grpo_3b/checkpoint-*"):
        if not path.is_dir():
            continue
        try:
            meta = validate_durable_checkpoint(path, expected, verify_files=False)
            candidates.append((meta["step"], path.parents[2].name, path, meta))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            rejected.append(dict(path=str(path), reason=str(exc)))
    for step, attempt_id, path, meta in sorted(candidates, key=lambda x: (x[0], x[1]), reverse=True):
        print("Đang xác minh checkpoint để tiếp tục:", path, flush=True)
        try:
            validate_durable_checkpoint(path, expected, verify_files=True)
        except (OSError, ValueError) as exc:
            rejected.append(dict(path=str(path), reason=str(exc)))
            continue
        receipt_path = path.parent / "_durable" / (path.name + ".json")
        return dict(path=str(path), step=step, attempt_id=attempt_id, receipt=meta,
                    receipt_sha256=sha256(receipt_path)), rejected
    return None, rejected


def assert_no_live_attempt(run_dir):
    for path in Path(run_dir).glob("attempts/*/live_status.json"):
        try:
            value = json.loads(path.read_text())
            age = time.time() - value.get("heartbeat_unix", 0)
            if value.get("phase") == "RUNNING" and value.get("runner_exit_code") is None and -60 <= age < 180:
                raise RuntimeError(f"Lần {path.parent.name} có heartbeat cách đây {round(age)} giây. "
                                   "Chưa khởi động thêm. Nếu VM cũ đã mất, chờ heartbeat quá 3 phút rồi chạy lại F.")
        except (OSError, ValueError):
            continue


def cleanup_m4(project, keep_sources, *, execute=False):
    """Archive verified obsolete m4 artifacts; unlink files only, never directories."""
    import re
    project = Path(project).resolve()
    member = project / "members/m4"
    work, reports = member / "work", member / "reports"
    run = project / "runs/m4-grpo-pilot-seed42"
    assert_no_live_attempt(run)
    registry = Path("/content/s4_grpo_pilot/current.json")
    if registry.is_file():
        value = json.loads(registry.read_text())
        if is_same_process(value.get("supervisor")):
            raise RuntimeError("Pilot đang chạy; chưa dọn file.")
    allowed = (work, run)
    if any(path.resolve() != path for path in allowed):
        raise ValueError("Cleanup scope must not contain symlinks")
    referenced = set()

    def collect_references(value):
        if isinstance(value, dict):
            for item in value.values():
                collect_references(item)
        elif isinstance(value, list):
            for item in value:
                collect_references(item)
        elif isinstance(value, str) and value.startswith("/"):
            try:
                p = Path(value)
                if p.is_file():
                    referenced.add(p.resolve())
            except OSError:
                pass

    for metadata in (member / "handin").glob("*/CHECKS.json"):
        try:
            collect_references(json.loads(metadata.read_text()))
        except (OSError, ValueError):
            continue
    selected = {}

    def add(path, reason):
        path = Path(path)
        if not path.is_file() or path.is_symlink():
            return
        resolved = path.resolve()
        if resolved in referenced:
            return
        if not any(resolved.is_relative_to(root) for root in allowed):
            return
        parts = path.relative_to(project).parts
        if "handin" in parts or "cleanup_archives" in parts or any(x.startswith("checkpoint-") for x in parts):
            return
        if path.name.startswith("S4_GRPO_Pilot_AnswerStop"):
            try:
                revision = json.loads(path.read_text()).get("metadata", {}).get("s4_revision")
            except (OSError, ValueError, AttributeError):
                return
            if revision != "S4-pilot-answer-stop-v3":
                return
        selected[str(path)] = (path, reason)

    for tree in (work / "src", work / "tests"):
        for path in tree.rglob("*.py"):
            if path.relative_to(work).as_posix() not in set(keep_sources):
                add(path, "private legacy source outside the current overlay")
    for pattern in ("S4_Drive_InputCheck_RewardTests*.ipynb", "S4_W1_Additional_Cells*.ipynb",
                    "S4_GRPO_Training*.ipynb", "S4_Verify_SQL_DB_Mapping*.ipynb", "S4_GRPO_Pilot_AnswerStop*.ipynb"):
        for path in work.glob(pattern):
            add(path, "superseded notebook; preserved in archive")
    for path in work.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix == ".pyc" and "__pycache__" in path.parts:
            add(path, "regenerable Python cache")
            continue
        m = re.fullmatch(r"(.+) \((\d+)\)(\.[^.]+)", path.name)
        if m:
            canonical = path.with_name(m[1] + m[3])
            if canonical.is_file() and sha256(path) == sha256(canonical):
                add(path, "byte-identical numbered copy; canonical retained")
    legacy_metrics = list((run / "train/grpo_3b").glob("metrics*.jsonl"))
    if any(time.time() - p.stat().st_mtime < 180 for p in legacy_metrics):
        raise RuntimeError("Log legacy vừa thay đổi; chưa dọn để tránh chạm vào lần chạy còn hoạt động.")
    for path in legacy_metrics:
        add(path, "legacy metric fragments; all original rows retained in ZIP")
    legacy_complete = any((p / "COMPLETE").is_file() for p in (run / "train/grpo_3b").glob("checkpoint-*"))
    if not legacy_complete:
        for launch in run.glob("launch-*.json"):
            try:
                meta = json.loads(launch.read_text())
            except (OSError, ValueError):
                continue
            if meta.get("run_id") == "m4-grpo-pilot-seed42" and not meta.get("overrides", {}).get("S4_DRIVE_CHECKPOINT_DIR"):
                add(launch, "old launch metadata; original patch retained in archive")
                patch_name = meta.get("patch", "")
                if patch_name and Path(patch_name).name == patch_name:
                    add(run / patch_name, "patch for archived legacy launch")
        for path in run.glob("launcher_*.log"):
            add(path, "old root launcher log")
        if (run / "pilot_launcher.json").is_file():
            add(run / "pilot_launcher.json", "legacy launcher pointer")
    if not selected:
        return dict(archived=0, deleted=0, archive=None, note="Không có file thuộc diện dọn an toàn.")
    inventory = []
    for path, reason in sorted(selected.values(), key=lambda x: str(x[0])):
        inventory.append(dict(path=path.relative_to(project).as_posix(), sha256=sha256(path),
                              size=path.stat().st_size, reason=reason))
    print(json.dumps(inventory, ensure_ascii=False, indent=2), flush=True)
    if not execute:
        return dict(archived=0, deleted=0, archive=None, candidates=inventory)
    archive_dir = reports / "cleanup_archives"
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive = archive_dir / ("m4_legacy_" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:6] + ".zip")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for entry in inventory:
            z.write(project / entry["path"], entry["path"])
        z.writestr("MANIFEST.json", json.dumps(dict(files=inventory, note="File-only cleanup; folders/data/handin/checkpoints preserved"), ensure_ascii=False, indent=2))
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise OSError("ZIP backup không qua kiểm tra; chưa xóa file gốc.")
        for entry in inventory:
            if hashlib.sha256(z.read(entry["path"])).hexdigest() != entry["sha256"]:
                raise OSError("Backup khác nguồn; chưa xóa file gốc.")
    deleted = []
    for entry in inventory:
        path = project / entry["path"]
        if (path.is_file() and not path.is_symlink()
                and any(path.resolve().is_relative_to(root) for root in allowed)
                and sha256(path) == entry["sha256"]):
            path.unlink()
            deleted.append(entry["path"])
    return dict(archived=len(inventory), deleted=len(deleted), archive=str(archive), deleted_files=deleted)


def probe_drive_checkpoint(package, local_parent, drive_parent):
    """Exercise the packaged writer on this mount before spending time on rollouts."""
    import tempfile
    import torch
    from src.training.checkpoint_sync import ACTIVE_SYNC, CheckpointSync, verify
    from src.training.runtime import load_checkpoint, save_checkpoint

    from src.training import train_grpo_generator as trainer
    with tempfile.TemporaryDirectory(dir=local_parent) as local_name, \
         tempfile.TemporaryDirectory(prefix=".s4-write-check-", dir=drive_parent) as remote_name:
        local, remote = Path(local_name), Path(remote_name)
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        model(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        manager = CheckpointSync(local, "grpo_3b")
        token = ACTIVE_SYNC.set(manager)
        try:
            checkpoint = save_checkpoint(local, model, optimizer, 1)
        finally:
            ACTIVE_SYNC.reset(token)
        trainer.seal_grpo_checkpoint(checkpoint, 1, "probe", {"kind": "io_probe"}, remote)
        published = remote / "checkpoint-1"
        meta = validate_durable_checkpoint(published, {"data_sha256": "probe"}, require_adapter=False)
        restored_path = local / "readback" / published.name
        if not copy_checkpoint(published, restored_path):
            raise RuntimeError("Chưa đọc lại được checkpoint thử từ Drive")
        restored_model = torch.nn.Linear(2, 1)
        restored_optimizer = torch.optim.AdamW(restored_model.parameters())
        state = load_checkpoint(restored_path, restored_model, restored_optimizer)
        if (meta["step"] != 1 or state["step"] != 1 or not restored_optimizer.state
                or verify(restored_path) != verify(checkpoint)):
            raise ValueError("Checkpoint thử đọc về từ Drive khác bản gốc")
        for saved, restored in zip(model.parameters(), restored_model.parameters()):
            torch.testing.assert_close(saved, restored, rtol=0, atol=0)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "probe-drive":
        probe_drive_checkpoint(*sys.argv[2:])
        raise SystemExit(0)
    if len(sys.argv) != 3 or sys.argv[1] != "supervise":
        raise SystemExit("Usage: s4_helpers.py supervise spec.json")
    raise SystemExit(supervise(sys.argv[2]))
