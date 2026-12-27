"""Atomic libliving v1.1.1-compatible manifest & rollback engine for gui-owl-local."""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import hashlib
import json
import os
import struct
import time
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

MAGIC = b"LLIVPMF1"
HEADER_LEN_FMT = "<I"
HEADER_LEN_SIZE = struct.calcsize(HEADER_LEN_FMT)
SHA256_SIZE = 32
SCHEMA_VERSION = "1.1.1"
LIVING_VERSION = 1
LIVING_ABI_MINOR = 1
LIVING_MAX_META_BYTES = 65536


class CommitState(IntEnum):
    EMPTY = 0
    STAGED = 1
    VERIFIED = 2
    ACTIVE = 3
    QUARANTINED = 4
    ROLLED_BACK = 5


class ManifestIntegrityError(RuntimeError):
    """Raised (fail-closed) on any tamper, hash mismatch, or schema violation."""


class SmokeGateError(RuntimeError):
    """Raised when attempting to promote a commit that has not passed smoke gate."""


@dataclass(frozen=True)
class SafeGroundThresholds:
    sigma_factor: float = 4.0
    lambda_1: float = 1.0
    lambda_2: float = 0.5
    tau_act: float = 0.05
    alpha: float = 0.05
    delta: float = 0.05

    def validate(self) -> None:
        for f in dataclasses.fields(self):
            val = getattr(self, f.name)
            if not isinstance(val, (int, float)) or not np.isfinite(val):
                raise ManifestIntegrityError(f"SafeGround threshold {f.name!r} must be finite")
        if self.sigma_factor <= 0.0:
            raise ManifestIntegrityError("sigma_factor must be > 0")
        if self.lambda_1 < 0.0 or self.lambda_2 < 0.0:
            raise ManifestIntegrityError("lambda_1 and lambda_2 must be >= 0")
        if not (0.0 < self.alpha < 1.0 and 0.0 < self.delta < 1.0):
            raise ManifestIntegrityError("alpha and delta must lie in (0, 1)")

    def to_dict(self) -> dict[str, float]:
        return {
            "sigma_factor": float(self.sigma_factor),
            "lambda_1": float(self.lambda_1),
            "lambda_2": float(self.lambda_2),
            "tau_act": float(self.tau_act),
            "alpha": float(self.alpha),
            "delta": float(self.delta),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SafeGroundThresholds":
        try:
            obj = cls(
                sigma_factor=float(data["sigma_factor"]),
                lambda_1=float(data["lambda_1"]),
                lambda_2=float(data["lambda_2"]),
                tau_act=float(data["tau_act"]),
                alpha=float(data["alpha"]),
                delta=float(data["delta"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ManifestIntegrityError(f"Invalid SafeGroundThresholds: {exc}") from exc
        obj.validate()
        return obj


def _normalize_sha256_hex(digest: str, label: str = "sha256") -> str:
    if not isinstance(digest, str):
        raise ManifestIntegrityError(f"{label} must be a hex string")
    clean = digest.strip().lower()
    if len(clean) != 64 or any(c not in "0123456789abcdef" for c in clean):
        raise ManifestIntegrityError(f"{label} must be a 64-char hex SHA-256 string")
    return clean


def compute_file_sha256(path: str | os.PathLike[str], chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _canonical_json_bytes(obj: dict[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _fsync_dir(dir_path: Path) -> None:
    fd = os.open(str(dir_path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        _fsync_dir(target.parent)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise


def _validate_array(arr: np.ndarray, name: str) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise ManifestIntegrityError(f"{name} must be a numpy.ndarray")
    if arr.dtype not in (np.float32, np.float64, np.float16):
        raise ManifestIntegrityError(f"{name} dtype {arr.dtype} must be float16/float32/float64")
    if arr.size == 0 or arr.ndim == 0:
        raise ManifestIntegrityError(f"{name} must be non-empty and >= 1D")
    if not np.all(np.isfinite(arr)):
        raise ManifestIntegrityError(f"{name} contains NaN or Inf values")
    return np.ascontiguousarray(arr)


@dataclass
class LivingPointerManifest:
    commit_id: int
    parent_id: int
    base_gguf_sha256: str
    pointer_W_T: np.ndarray
    pointer_W_V: np.ndarray
    tau: float
    thresholds: SafeGroundThresholds = field(default_factory=SafeGroundThresholds)
    state: CommitState = CommitState.QUARANTINED
    delta_state: dict[str, Any] = field(default_factory=dict)
    timestamp_unix_ns: int = field(default_factory=time.time_ns)
    wal_record_offset: int | None = None
    smoke_report: dict[str, Any] | None = None
    schema_version: str = SCHEMA_VERSION
    living_version: int = LIVING_VERSION
    living_abi_minor: int = LIVING_ABI_MINOR

    def __post_init__(self) -> None:
        self.commit_id = int(self.commit_id)
        self.parent_id = int(self.parent_id)
        if self.commit_id < 1:
            raise ManifestIntegrityError(f"commit_id must be >= 1, got {self.commit_id}")
        if self.parent_id < 0:
            raise ManifestIntegrityError(f"parent_id must be >= 0, got {self.parent_id}")
        self.base_gguf_sha256 = _normalize_sha256_hex(self.base_gguf_sha256, "base_gguf_sha256")
        self.pointer_W_T = _validate_array(self.pointer_W_T, "pointer_W_T")
        self.pointer_W_V = _validate_array(self.pointer_W_V, "pointer_W_V")
        if not np.isfinite(self.tau) or float(self.tau) <= 0.0:
            raise ManifestIntegrityError(f"tau must be finite and > 0, got {self.tau!r}")
        self.tau = float(self.tau)
        self.thresholds.validate()
        self.state = CommitState(int(self.state))

    def _payload_bytes(self) -> tuple[bytes, bytes]:
        return self.pointer_W_T.tobytes(order="C"), self.pointer_W_V.tobytes(order="C")

    def to_header_dict(self) -> dict[str, Any]:
        wt_bytes, wv_bytes = self._payload_bytes()
        payload = wt_bytes + wv_bytes
        return {
            "schema_version": self.schema_version,
            "living_version": int(self.living_version),
            "living_abi_minor": int(self.living_abi_minor),
            "commit_id": self.commit_id,
            "parent_id": self.parent_id,
            "state": int(self.state),
            "state_name": self.state.name,
            "timestamp_unix_ns": int(self.timestamp_unix_ns),
            "base_gguf_sha256": self.base_gguf_sha256,
            "tau": self.tau,
            "thresholds": self.thresholds.to_dict(),
            "delta_state": self.delta_state,
            "wal_record_offset": self.wal_record_offset,
            "smoke_report": self.smoke_report,
            "tensors": {
                "pointer_W_T": {
                    "dtype": str(self.pointer_W_T.dtype),
                    "shape": list(self.pointer_W_T.shape),
                    "offset": 0,
                    "n_bytes": len(wt_bytes),
                    "sha256": hashlib.sha256(wt_bytes).hexdigest(),
                },
                "pointer_W_V": {
                    "dtype": str(self.pointer_W_V.dtype),
                    "shape": list(self.pointer_W_V.shape),
                    "offset": len(wt_bytes),
                    "n_bytes": len(wv_bytes),
                    "sha256": hashlib.sha256(wv_bytes).hexdigest(),
                },
            },
            "payload_n_bytes": len(payload),
            "payload_sha256": hashlib.sha256(payload).hexdigest(),
        }

    def to_bytes(self) -> bytes:
        header_bytes = _canonical_json_bytes(self.to_header_dict())
        wt_bytes, wv_bytes = self._payload_bytes()
        frame = (
            MAGIC
            + struct.pack(HEADER_LEN_FMT, len(header_bytes))
            + header_bytes
            + wt_bytes
            + wv_bytes
        )
        return frame + hashlib.sha256(frame).digest()

    def frame_sha256(self) -> str:
        return hashlib.sha256(self.to_bytes()).hexdigest()

    def save(self, path: str | os.PathLike[str]) -> str:
        data = self.to_bytes()
        _atomic_write_bytes(Path(path), data)
        return hashlib.sha256(data).hexdigest()

    @classmethod
    def from_bytes(
        cls,
        raw: bytes,
        *,
        expected_base_gguf_sha256: str | None = None,
        base_gguf_path: str | os.PathLike[str] | None = None,
        expected_frame_sha256: str | None = None,
    ) -> "LivingPointerManifest":
        min_len = len(MAGIC) + HEADER_LEN_SIZE + SHA256_SIZE
        if len(raw) < min_len:
            raise ManifestIntegrityError(f"Manifest truncated: {len(raw)} < {min_len} bytes")
        if raw[: len(MAGIC)] != MAGIC:
            raise ManifestIntegrityError("Invalid manifest magic header")
        body = raw[:-SHA256_SIZE]
        if raw[-SHA256_SIZE:] != hashlib.sha256(body).digest():
            raise ManifestIntegrityError("Manifest frame SHA-256 mismatch (tampered or corrupt)")
        if expected_frame_sha256 is not None:
            exp = _normalize_sha256_hex(expected_frame_sha256, "expected_frame_sha256")
            if hashlib.sha256(raw).hexdigest() != exp:
                raise ManifestIntegrityError("Manifest frame SHA-256 does not match pinned HEAD hash")

        hdr_start = len(MAGIC)
        (hdr_len,) = struct.unpack_from(HEADER_LEN_FMT, body, hdr_start)
        json_start = hdr_start + HEADER_LEN_SIZE
        json_end = json_start + hdr_len
        if json_end > len(body):
            raise ManifestIntegrityError("Manifest JSON header length exceeds frame bounds")
        try:
            header = json.loads(body[json_start:json_end].decode("utf-8"))
        except Exception as exc:
            raise ManifestIntegrityError(f"Malformed manifest JSON header: {exc}") from exc

        if header.get("living_version") != LIVING_VERSION:
            raise ManifestIntegrityError(f"Unsupported living_version={header.get('living_version')!r}")

        payload = body[json_end:]
        if len(payload) != int(header.get("payload_n_bytes", -1)):
            raise ManifestIntegrityError("Manifest binary payload length mismatch")
        if hashlib.sha256(payload).hexdigest() != header.get("payload_sha256"):
            raise ManifestIntegrityError("Manifest binary payload SHA-256 mismatch")

        tensors = header.get("tensors", {})
        arrays: dict[str, np.ndarray] = {}
        for key in ("pointer_W_T", "pointer_W_V"):
            spec = tensors.get(key)
            if not isinstance(spec, dict):
                raise ManifestIntegrityError(f"Missing tensor descriptor for {key}")
            off, nbytes = int(spec["offset"]), int(spec["n_bytes"])
            if off < 0 or nbytes <= 0 or off + nbytes > len(payload):
                raise ManifestIntegrityError(f"Out-of-bounds tensor slice for {key}")
            chunk = payload[off : off + nbytes]
            if hashlib.sha256(chunk).hexdigest() != spec.get("sha256"):
                raise ManifestIntegrityError(f"SHA-256 mismatch for tensor {key}")
            arr = np.frombuffer(chunk, dtype=np.dtype(spec["dtype"])).reshape(
                tuple(int(d) for d in spec["shape"])
            ).copy()
            arrays[key] = _validate_array(arr, key)

        base_hash = _normalize_sha256_hex(header.get("base_gguf_sha256", ""), "base_gguf_sha256")
        if expected_base_gguf_sha256 is not None:
            if base_hash != _normalize_sha256_hex(expected_base_gguf_sha256, "expected_base_gguf_sha256"):
                raise ManifestIntegrityError("base_gguf_sha256 mismatch")
        if base_gguf_path is not None:
            if base_hash != compute_file_sha256(base_gguf_path):
                raise ManifestIntegrityError(f"base_gguf_sha256 mismatch against {base_gguf_path}")

        return cls(
            commit_id=int(header["commit_id"]),
            parent_id=int(header["parent_id"]),
            base_gguf_sha256=base_hash,
            pointer_W_T=arrays["pointer_W_T"],
            pointer_W_V=arrays["pointer_W_V"],
            tau=float(header["tau"]),
            thresholds=SafeGroundThresholds.from_dict(header["thresholds"]),
            state=CommitState(int(header["state"])),
            delta_state=dict(header.get("delta_state") or {}),
            timestamp_unix_ns=int(header["timestamp_unix_ns"]),
            wal_record_offset=header.get("wal_record_offset"),
            smoke_report=header.get("smoke_report"),
            schema_version=str(header.get("schema_version", SCHEMA_VERSION)),
            living_version=int(header["living_version"]),
            living_abi_minor=int(header.get("living_abi_minor", LIVING_ABI_MINOR)),
        )

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        expected_base_gguf_sha256: str | None = None,
        base_gguf_path: str | os.PathLike[str] | None = None,
        expected_frame_sha256: str | None = None,
    ) -> "LivingPointerManifest":
        return cls.from_bytes(
            Path(path).read_bytes(),
            expected_base_gguf_sha256=expected_base_gguf_sha256,
            base_gguf_path=base_gguf_path,
            expected_frame_sha256=expected_frame_sha256,
        )


class LivingManifestStore:
    def __init__(
        self,
        store_dir: str | os.PathLike[str],
        *,
        gguf_path: str | os.PathLike[str] | None = None,
        wal_path: str | os.PathLike[str] | None = None,
        living_lib: Any | None = None,
    ) -> None:
        self.root = Path(store_dir)
        self.quarantine_dir = self.root / "quarantine"
        self.commits_dir = self.root / "commits"
        self.head_path = self.root / "HEAD.json"
        self.index_path = self.root / "wal_index.json"
        self.lock_path = self.root / ".living_manifest.lock"
        self.gguf_path = Path(gguf_path) if gguf_path is not None else None
        self.wal_path = Path(wal_path) if wal_path is not None else None
        self._living_lib = living_lib
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)
        self.commits_dir.mkdir(parents=True, exist_ok=True)

    @contextlib.contextmanager
    def _exclusive_lock(self) -> Iterator[None]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.lock_path, "a+") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def _read_json(self, path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        return json.loads(path.read_text(encoding="utf-8"))

    def _write_json_atomic(self, path: Path, data: Any) -> None:
        _atomic_write_bytes(path, _canonical_json_bytes(data))

    def _quarantine_file(self, commit_id: int) -> Path:
        return self.quarantine_dir / f"{int(commit_id):08d}.lpmanifest"

    def _commit_file(self, commit_id: int) -> Path:
        return self.commits_dir / f"{int(commit_id):08d}.lpmanifest"

    def _current_head_id(self) -> int:
        head = self._read_json(self.head_path, None)
        return int(head["active_commit_id"]) if head else 0

    def quarantine_update(
        self,
        *,
        pointer_W_T: np.ndarray,
        pointer_W_V: np.ndarray,
        tau: float,
        base_gguf_sha256: str,
        thresholds: SafeGroundThresholds | None = None,
        delta_state: dict[str, Any] | None = None,
        wal_record_offset: int | None = None,
        commit_id: int | None = None,
    ) -> LivingPointerManifest:
        with self._exclusive_lock():
            index = self._read_json(self.index_path, {"commits": {}, "next_commit_id": 1})
            cid = int(commit_id) if commit_id is not None else int(index.get("next_commit_id", 1))
            if cid >= int(index.get("next_commit_id", 1)):
                index["next_commit_id"] = cid + 1
                self._write_json_atomic(self.index_path, index)
            manifest = LivingPointerManifest(
                commit_id=cid,
                parent_id=self._current_head_id(),
                base_gguf_sha256=base_gguf_sha256,
                pointer_W_T=pointer_W_T,
                pointer_W_V=pointer_W_V,
                tau=tau,
                thresholds=thresholds if thresholds is not None else SafeGroundThresholds(),
                state=CommitState.QUARANTINED,
                delta_state=dict(delta_state or {}),
                wal_record_offset=wal_record_offset,
            )
            manifest.save(self._quarantine_file(cid))
            return manifest

    def run_smoke_gate(
        self,
        commit_id: int,
        smoke_fn: Callable[[LivingPointerManifest], bool | tuple[bool, dict[str, Any]]],
        *,
        base_gguf_path: str | os.PathLike[str] | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        qpath = self._quarantine_file(commit_id)
        if not qpath.exists():
            raise FileNotFoundError(f"Quarantined commit {commit_id} not found at {qpath}")
        with self._exclusive_lock():
            manifest = LivingPointerManifest.load(qpath, base_gguf_path=base_gguf_path or self.gguf_path)
            try:
                result = smoke_fn(manifest)
                passed, details = (bool(result[0]), dict(result[1])) if isinstance(result, tuple) else (bool(result), {})
            except Exception as exc:
                passed, details = False, {"error": f"{type(exc).__name__}: {exc}"}
            report = {"passed": passed, "checked_at_unix_ns": time.time_ns(), **details}
            manifest.smoke_report = report
            manifest.state = CommitState.VERIFIED if passed else CommitState.QUARANTINED
            manifest.save(qpath)
            return passed, report

    def living_compact(
        self,
        commit_id: int,
        *,
        base_gguf_path: str | os.PathLike[str] | None = None,
        call_sdk_compact: bool = True,
    ) -> dict[str, Any]:
        qpath = self._quarantine_file(commit_id)
        if not qpath.exists():
            raise FileNotFoundError(f"Quarantined commit {commit_id} not found at {qpath}")
        with self._exclusive_lock():
            manifest = LivingPointerManifest.load(qpath, base_gguf_path=base_gguf_path or self.gguf_path)
            if manifest.state != CommitState.VERIFIED or not (
                manifest.smoke_report and manifest.smoke_report.get("passed") is True
            ):
                raise SmokeGateError(f"Commit {commit_id} cannot be compacted without passing run_smoke_gate()")
            manifest.state = CommitState.ACTIVE
            cpath = self._commit_file(commit_id)
            frame_hash = manifest.save(cpath)
            index = self._read_json(self.index_path, {"commits": {}, "next_commit_id": commit_id + 1})
            index["commits"][str(commit_id)] = {
                "commit_id": commit_id,
                "parent_id": manifest.parent_id,
                "path": cpath.name,
                "frame_sha256": frame_hash,
                "base_gguf_sha256": manifest.base_gguf_sha256,
                "wal_record_offset": manifest.wal_record_offset,
                "state": int(CommitState.ACTIVE),
                "timestamp_unix_ns": manifest.timestamp_unix_ns,
            }
            self._write_json_atomic(self.index_path, index)
            head = {
                "active_commit_id": commit_id,
                "frame_sha256": frame_hash,
                "base_gguf_sha256": manifest.base_gguf_sha256,
                "updated_at_unix_ns": time.time_ns(),
            }
            self._write_json_atomic(self.head_path, head)
            with contextlib.suppress(OSError):
                qpath.unlink()
            if call_sdk_compact and self._living_lib is not None and self.gguf_path and self.wal_path:
                if hasattr(self._living_lib, "compact"):
                    self._living_lib.compact(str(self.gguf_path), str(self.wal_path))
            return head

    def load_active(self, *, base_gguf_path: str | os.PathLike[str] | None = None) -> LivingPointerManifest:
        with self._exclusive_lock():
            head = self._read_json(self.head_path, None)
            if not head:
                raise FileNotFoundError(f"No active HEAD commit in {self.root}")
            cid = int(head["active_commit_id"])
            return LivingPointerManifest.load(
                self._commit_file(cid),
                expected_base_gguf_sha256=head["base_gguf_sha256"],
                base_gguf_path=base_gguf_path or self.gguf_path,
                expected_frame_sha256=head["frame_sha256"],
            )

    def checkout(
        self,
        commit_id: int,
        *,
        base_gguf_path: str | os.PathLike[str] | None = None,
    ) -> LivingPointerManifest:
        with self._exclusive_lock():
            index = self._read_json(self.index_path, {"commits": {}})
            entry = index.get("commits", {}).get(str(commit_id))
            if not entry:
                raise KeyError(f"Commit {commit_id} not found in index")
            manifest = LivingPointerManifest.load(
                self._commit_file(commit_id),
                expected_base_gguf_sha256=entry["base_gguf_sha256"],
                base_gguf_path=base_gguf_path or self.gguf_path,
                expected_frame_sha256=entry["frame_sha256"],
            )
            head = {
                "active_commit_id": commit_id,
                "frame_sha256": entry["frame_sha256"],
                "base_gguf_sha256": entry["base_gguf_sha256"],
                "updated_at_unix_ns": time.time_ns(),
                "rolled_back_from": self._current_head_id(),
            }
            self._write_json_atomic(self.head_path, head)
            return manifest
