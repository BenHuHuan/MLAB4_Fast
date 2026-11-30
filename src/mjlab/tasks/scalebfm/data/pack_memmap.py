"""Pack audited 50 Hz Tiangong 3 NPZ motions into a contiguous MuJoCo 4.0 FK Memmap Bank.

Replaces IsaacLab's package_motions.py: computes exact 14-body world positions, quaternions (wxyz),
linear velocities, and angular velocities directly in MuJoCo 4.0 using sdk_a_scene.xml so reference
kinematics match MLAB4_Fast physics to <1e-5 m with zero Sim2Sim mismatch.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from tqdm import tqdm

from mjlab.tasks.scalebfm.assets.tiangong3_bfm import (
  TIANGONG3_29DOF_BODY_NAMES,
  TIANGONG3_29DOF_JOINT_NAMES,
  TIANGONG3_29DOF_XML,
)

_WORKER_MODEL: mujoco.MjModel | None = None
_WORKER_DATA: mujoco.MjData | None = None
_WORKER_BODY_IDS: np.ndarray | None = None
_WORKER_JOINT_QPOS_ADR: np.ndarray | None = None
_WORKER_JOINT_DOF_ADR: np.ndarray | None = None


def _init_worker(xml_path: str) -> None:
  global \
    _WORKER_MODEL, \
    _WORKER_DATA, \
    _WORKER_BODY_IDS, \
    _WORKER_JOINT_QPOS_ADR, \
    _WORKER_JOINT_DOF_ADR
  _WORKER_MODEL = mujoco.MjModel.from_xml_path(xml_path)
  _WORKER_DATA = mujoco.MjData(_WORKER_MODEL)
  _WORKER_BODY_IDS = np.array(
    [_WORKER_MODEL.body(name).id for name in TIANGONG3_29DOF_BODY_NAMES], dtype=np.int32
  )
  _WORKER_JOINT_QPOS_ADR = np.array(
    [
      _WORKER_MODEL.jnt_qposadr[_WORKER_MODEL.joint(name).id]
      for name in TIANGONG3_29DOF_JOINT_NAMES
    ],
    dtype=np.int32,
  )
  _WORKER_JOINT_DOF_ADR = np.array(
    [
      _WORKER_MODEL.jnt_dofadr[_WORKER_MODEL.joint(name).id]
      for name in TIANGONG3_29DOF_JOINT_NAMES
    ],
    dtype=np.int32,
  )


def _compute_clip_fk(
  npz_path_str: str, target_fps: float = 50.0
) -> dict[str, Any] | None:
  assert _WORKER_MODEL is not None and _WORKER_DATA is not None
  assert (
    _WORKER_BODY_IDS is not None
    and _WORKER_JOINT_QPOS_ADR is not None
    and _WORKER_JOINT_DOF_ADR is not None
  )
  m, d = _WORKER_MODEL, _WORKER_DATA
  p = Path(npz_path_str)
  try:
    with np.load(p, allow_pickle=True) as z:
      fps = float(np.asarray(z["fps"]).ravel()[0]) if "fps" in z.files else target_fps
      if abs(fps - target_fps) > 1e-2:
        return None
      if (
        "root_pos_w" in z.files and "root_quat_w" in z.files and "joint_pos" in z.files
      ):
        root_pos = np.asarray(z["root_pos_w"], dtype=np.float64)
        root_quat = np.asarray(z["root_quat_w"], dtype=np.float64)  # wxyz
        jpos = np.asarray(z["joint_pos"], dtype=np.float64)
        if "joint_names" in z.files:
          src_names = [str(x) for x in z["joint_names"]]
          if tuple(src_names) != TIANGONG3_29DOF_JOINT_NAMES:
            idx = [src_names.index(jn) for jn in TIANGONG3_29DOF_JOINT_NAMES]
            jpos = jpos[:, idx]
      elif "qpos" in z.files:
        q_in = np.asarray(z["qpos"], dtype=np.float64)
        root_pos = q_in[:, 0:3]
        root_quat = q_in[:, 3:7]
        jpos = q_in[:, 7 : 7 + len(TIANGONG3_29DOF_JOINT_NAMES)]
      else:
        return None

    n = len(root_pos)
    if n < 3 or jpos.shape[1] != len(TIANGONG3_29DOF_JOINT_NAMES):
      return None
    if not (
      np.all(np.isfinite(root_pos))
      and np.all(np.isfinite(root_quat))
      and np.all(np.isfinite(jpos))
    ):
      return None

    # Normalize root_quat (wxyz) and ensure sign continuity
    qnorm = np.linalg.norm(root_quat, axis=-1, keepdims=True)
    root_quat = root_quat / np.clip(qnorm, 1e-8, None)
    for i in range(1, n):
      if np.dot(root_quat[i], root_quat[i - 1]) < 0.0:
        root_quat[i] = -root_quat[i]

    qpos_full = np.zeros((n, m.nq), dtype=np.float64)
    qpos_full[:, 0:3] = root_pos
    qpos_full[:, 3:7] = root_quat
    qpos_full[:, _WORKER_JOINT_QPOS_ADR] = jpos

    dt = 1.0 / target_fps
    qvel_full = np.zeros((n, m.nv), dtype=np.float64)
    for i in range(n):
      lo, hi = max(0, i - 1), min(n - 1, i + 1)
      mujoco.mj_differentiatePos(
        m, qvel_full[i], (hi - lo) * dt, qpos_full[lo], qpos_full[hi]
      )

    nb = len(_WORKER_BODY_IDS)
    body_pos_w = np.empty((n, nb, 3), dtype=np.float32)
    body_quat_w = np.empty((n, nb, 4), dtype=np.float32)
    body_lin_vel_w = np.empty((n, nb, 3), dtype=np.float32)
    body_ang_vel_w = np.empty((n, nb, 3), dtype=np.float32)
    cvel_buf = np.zeros(6, dtype=np.float64)

    for i in range(n):
      d.qpos[:] = qpos_full[i]
      d.qvel[:] = qvel_full[i]
      mujoco.mj_forward(m, d)
      body_pos_w[i] = d.xpos[_WORKER_BODY_IDS]
      body_quat_w[i] = d.xquat[_WORKER_BODY_IDS]
      for bi, bid in enumerate(_WORKER_BODY_IDS):
        # World-aligned 6D velocity at body frame origin [ang(3), lin(3)]
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, int(bid), cvel_buf, 0)
        body_ang_vel_w[i, bi] = cvel_buf[0:3]
        body_lin_vel_w[i, bi] = cvel_buf[3:6]

    return {
      "name": p.stem,
      "length": n,
      "joint_pos": jpos.astype(np.float32),
      "joint_vel": qvel_full[:, _WORKER_JOINT_DOF_ADR].astype(np.float32),
      "body_pos_w": body_pos_w,
      "body_quat_w": body_quat_w,
      "body_lin_vel_w": body_lin_vel_w,
      "body_ang_vel_w": body_ang_vel_w,
    }
  except Exception:
    return None


def pack_npz_list_to_memmap(
  npz_paths: list[Path],
  output_dir: Path,
  *,
  xml_path: Path = TIANGONG3_29DOF_XML,
  fps: float = 50.0,
  workers: int = 16,
) -> Path:
  output_dir = Path(output_dir)
  output_dir.mkdir(parents=True, exist_ok=True)
  nj = len(TIANGONG3_29DOF_JOINT_NAMES)
  nb = len(TIANGONG3_29DOF_BODY_NAMES)

  # Pass 1: count valid frames & collect clip metadata via parallel FK into chunked temp or streaming write
  # Stream-write directly into raw binary files to keep peak RAM tiny even for 102M frames!
  f_jp = (output_dir / "joint_pos.bin").open("wb")
  f_jv = (output_dir / "joint_vel.bin").open("wb")
  f_bp = (output_dir / "body_pos_w.bin").open("wb")
  f_bq = (output_dir / "body_quat_w.bin").open("wb")
  f_blv = (output_dir / "body_lin_vel_w.bin").open("wb")
  f_bav = (output_dir / "body_ang_vel_w.bin").open("wb")

  clip_names: list[str] = []
  offsets: list[int] = []
  lengths: list[int] = []
  cursor = 0
  skipped = 0

  try:
    with ProcessPoolExecutor(
      max_workers=max(1, workers), initializer=_init_worker, initargs=(str(xml_path),)
    ) as ex:
      # Submit in bounded windows so memory stays O(workers)
      window = max(64, workers * 8)
      pbar = tqdm(total=len(npz_paths), desc=f"Packing memmap -> {output_dir.name}")
      for start in range(0, len(npz_paths), window):
        chunk = npz_paths[start : start + window]
        futs = [ex.submit(_compute_clip_fk, str(p), fps) for p in chunk]
        for fut in as_completed(futs):
          res = fut.result()
          pbar.update(1)
          if res is None:
            skipped += 1
            continue
          f_jp.write(np.ascontiguousarray(res["joint_pos"], dtype=np.float32).tobytes())
          f_jv.write(np.ascontiguousarray(res["joint_vel"], dtype=np.float32).tobytes())
          f_bp.write(
            np.ascontiguousarray(res["body_pos_w"], dtype=np.float32).tobytes()
          )
          f_bq.write(
            np.ascontiguousarray(res["body_quat_w"], dtype=np.float32).tobytes()
          )
          f_blv.write(
            np.ascontiguousarray(res["body_lin_vel_w"], dtype=np.float32).tobytes()
          )
          f_bav.write(
            np.ascontiguousarray(res["body_ang_vel_w"], dtype=np.float32).tobytes()
          )
          clip_names.append(res["name"])
          offsets.append(cursor)
          lengths.append(int(res["length"]))
          cursor += int(res["length"])
      pbar.close()
  finally:
    for f in (f_jp, f_jv, f_bp, f_bq, f_blv, f_bav):
      f.close()

  meta = {
    "fps": fps,
    "num_frames": cursor,
    "num_motions": len(clip_names),
    "skipped": skipped,
    "num_joints": nj,
    "num_bodies": nb,
    "joint_names": list(TIANGONG3_29DOF_JOINT_NAMES),
    "body_names": list(TIANGONG3_29DOF_BODY_NAMES),
    "clip_names": clip_names,
    "offsets": offsets,
    "lengths": lengths,
  }
  (output_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
  print(
    f"[pack_memmap] Packed {len(clip_names)} clips ({cursor:,} frames, skipped={skipped}) -> {output_dir}"
  )
  return output_dir


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument(
    "--manifest", type=Path, required=True, help="Text/JSON list of audited NPZ paths"
  )
  ap.add_argument("--output-dir", type=Path, required=True)
  ap.add_argument("--xml", type=Path, default=TIANGONG3_29DOF_XML)
  ap.add_argument("--fps", type=float, default=50.0)
  ap.add_argument("--workers", type=int, default=16)
  args = ap.parse_args()

  if args.manifest.suffix == ".json":
    paths = [Path(p) for p in json.loads(args.manifest.read_text(encoding="utf-8"))]
  else:
    paths = [
      Path(line.strip())
      for line in args.manifest.read_text(encoding="utf-8").splitlines()
      if line.strip()
    ]
  pack_npz_list_to_memmap(
    paths, args.output_dir, xml_path=args.xml, fps=args.fps, workers=args.workers
  )


if __name__ == "__main__":
  main()
