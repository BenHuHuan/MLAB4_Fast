"""NUMA-, PCIe-, L3/CCD-, and P/E-core-aware server CPU topology & thread confinement.

Compared with UniLab's ``cpu_runtime.py`` + ``distributed/affinity.py``, this module:
1. Groups SMT sibling logical CPUs by physical core ``(package_id, core_id)``.
2. Detects NUMA node locality, L3/LLC cache domains (e.g. AMD Zen 5 multi-CCD), and
   heterogeneous clock tiers (P-core vs E-core frequency classification).
3. Resolves the active CUDA device's PCIe NUMA node (``/sys/bus/pci/devices/<bdf>/numa_node``)
   and performs stratified P/E + L3/CCD-aligned rank slicing so multi-GPU ranks neither cross
   socket interconnects nor thrash shared L3 CCDs.
4. Splits each rank's physical cores into **disjoint** ``driver_cpu_ids`` (pinned to the main
   CUDA/Warp submission thread + bounded OpenMP pool) and ``worker_cpu_ids``, further separating:
   - ``worker_compute_cpu_ids``: 1 primary non-SMT logical CPU per homogeneous P-core (preferring
     non-driver L3 CCDs) for barrier-synchronized C-MuJoCo ``Batch`` Sim2Sim pools;
   - ``worker_io_cpu_ids``: E-cores or non-driver-CCD worker cores for GIL-free checkpointing,
     ONNX export, and coalesced TensorBoard/W&B/JSON status writers.
"""

from __future__ import annotations

import atexit
import os
import struct
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, MutableMapping, Sequence

_SYS_CPU_ROOT = Path("/sys/devices/system/cpu")
_SYS_NODE_ROOT = Path("/sys/devices/system/node")
_SYS_PCI_ROOT = Path("/sys/bus/pci/devices")
_PROC_TASK_ROOT = Path("/proc/self/task")

# Cores below 85% of peak boost frequency are classified as E-cores on hybrid chips.
_HYBRID_FREQ_RATIO = 0.85

_LOCK = threading.Lock()
_ACTIVE_PLAN: CpuExecutionPlan | None = None
_REGISTERED_WORKER_TIDS: set[int] = set()
_INITIAL_ALLOWED_CPUS: tuple[int, ...] | None = None
_DMA_LATENCY_FD: int | None = None
_WARNED_POWERSAVE: bool = False


def _close_dma_latency_fd() -> None:
  global _DMA_LATENCY_FD
  fd = _DMA_LATENCY_FD
  _DMA_LATENCY_FD = None
  if fd is not None:
    try:
      os.close(fd)
    except OSError:
      pass


atexit.register(_close_dma_latency_fd)


@dataclass(frozen=True)
class CpuCoreGroup:
  """One physical CPU core and all of its allowed logical SMT siblings."""

  package_id: int
  core_id: int
  numa_node: int
  max_freq_khz: int
  cpu_ids: tuple[int, ...]
  llc_id: int = 0
  is_performance_core: bool = True


@dataclass(frozen=True)
class CpuTopology:
  """Discovered Linux CPU topology restricted to the current process affinity mask."""

  allowed_cpus: tuple[int, ...]
  physical_groups: tuple[CpuCoreGroup, ...]
  numa_nodes: tuple[int, ...]
  llc_ids: tuple[int, ...] = ()
  is_hybrid_frequency: bool = False

  @property
  def num_logical_cpus(self) -> int:
    return len(self.allowed_cpus)

  @property
  def num_physical_cpus(self) -> int:
    return len(self.physical_groups)

  @property
  def num_physical_cores(self) -> int:
    return len(self.physical_groups)

  @property
  def num_performance_cores(self) -> int:
    count = sum(1 for g in self.physical_groups if g.is_performance_core)
    return count if count > 0 else len(self.physical_groups)

  @property
  def num_efficiency_cores(self) -> int:
    return sum(1 for g in self.physical_groups if not g.is_performance_core)


@dataclass(frozen=True)
class CpuExecutionPlan:
  """Disjoint CPU allocation for one training rank."""

  rank: int
  local_rank: int
  world_size: int
  preferred_numa_node: int | None
  rank_cpu_ids: tuple[int, ...]
  driver_cpu_ids: tuple[int, ...]
  worker_cpu_ids: tuple[int, ...]
  driver_physical_cores: int
  worker_physical_cores: int
  torch_num_threads: int
  worker_compute_cpu_ids: tuple[int, ...] = ()
  worker_io_cpu_ids: tuple[int, ...] = ()
  worker_performance_cores: int = 0
  llc_domains: tuple[int, ...] = ()
  main_thread_cpu_id: int = 0
  driver_primary_cpu_ids: tuple[int, ...] = ()
  worker_reset_pool_cpu_ids: tuple[int, ...] = ()

  def to_dict(self) -> dict[str, object]:
    return {
      "rank": self.rank,
      "local_rank": self.local_rank,
      "world_size": self.world_size,
      "preferred_numa_node": self.preferred_numa_node,
      "llc_domains": list(self.llc_domains),
      "rank_logical_cpus": len(self.rank_cpu_ids),
      "driver_physical_cores": self.driver_physical_cores,
      "worker_physical_cores": self.worker_physical_cores,
      "worker_performance_cores": self.worker_performance_cores,
      "main_thread_cpu_id": self.main_thread_cpu_id,
      "driver_cpu_ids": list(self.driver_cpu_ids),
      "driver_primary_cpu_ids": list(self.driver_primary_cpu_ids),
      "worker_cpu_ids": list(self.worker_cpu_ids),
      "worker_compute_cpu_ids": list(self.worker_compute_cpu_ids),
      "worker_io_cpu_ids": list(self.worker_io_cpu_ids),
      "worker_reset_pool_cpu_ids": list(self.worker_reset_pool_cpu_ids),
      "disjoint_driver_and_worker": bool(
        set(self.driver_cpu_ids).isdisjoint(self.worker_cpu_ids)
      ),
      "torch_num_threads": self.torch_num_threads,
    }


def parse_cpulist(spec: str) -> tuple[int, ...]:
  """Parse Linux cpulist syntax such as ``'0-3,8,12-15'`` into sorted unique ints."""
  spec = spec.strip()
  if not spec:
    return ()
  out: set[int] = set()
  for token in spec.split(","):
    token = token.strip()
    if not token:
      continue
    if "-" in token:
      lo_s, hi_s = token.split("-", 1)
      lo, hi = int(lo_s), int(hi_s)
      if hi < lo:
        raise ValueError(f"Invalid CPU range {token!r}")
      out.update(range(lo, hi + 1))
    else:
      out.add(int(token))
  return tuple(sorted(out))


def _read_int(path: Path, default: int) -> int:
  try:
    return int(path.read_text(encoding="utf-8").strip())
  except OSError:
    return default
  except ValueError:
    return default


def _read_str(path: Path, default: str | None = None) -> str | None:
  try:
    val = path.read_text(encoding="utf-8").strip()
    return val if val else default
  except OSError:
    return default


def _detect_cuda_numa_node_sysfs(
  local_rank: int = 0,
  *,
  sys_pci_root: Path = _SYS_PCI_ROOT,
  env: MutableMapping[str, str] | None = None,
) -> int | None:
  """Detect GPU PCIe NUMA node strictly via Linux sysfs without importing torch."""
  env_map = os.environ if env is None else env
  cuda_vis = env_map.get("CUDA_VISIBLE_DEVICES")
  if cuda_vis is not None and cuda_vis.strip() == "":
    return None
  if not sys_pci_root.is_dir():
    return None

  nvidia_gpus: list[Path] = []
  try:
    for entry in sorted(sys_pci_root.iterdir()):
      vendor = _read_str(entry / "vendor")
      if vendor is None or vendor.lower() != "0x10de":
        continue
      pci_class = (_read_str(entry / "class") or "").lower()
      # 0x0300xx = VGA controller, 0x0302xx = 3D controller (datacenter GPUs)
      if pci_class.startswith(("0x0300", "0x0302")):
        nvidia_gpus.append(entry)
  except OSError:
    return None

  if not nvidia_gpus:
    return None

  target_idx = max(0, int(local_rank))
  if cuda_vis:
    tokens = [t.strip() for t in cuda_vis.split(",") if t.strip()]
    if tokens and target_idx < len(tokens) and tokens[target_idx].isdigit():
      target_idx = int(tokens[target_idx])
  if target_idx >= len(nvidia_gpus):
    target_idx = 0

  raw = _read_int(nvidia_gpus[target_idx] / "numa_node", -1)
  return raw if raw >= 0 else None


def probe_cpufreq_telemetry(
  cpu_id: int,
  *,
  sys_cpu_root: Path = _SYS_CPU_ROOT,
) -> dict[str, object]:
  """Read Linux cpufreq governor, EPP, and min/max/current frequency for ``cpu_id``."""
  cpufreq_dir = sys_cpu_root / f"cpu{int(cpu_id)}" / "cpufreq"
  return {
    "cpu_id": int(cpu_id),
    "scaling_governor": _read_str(cpufreq_dir / "scaling_governor"),
    "scaling_driver": _read_str(cpufreq_dir / "scaling_driver"),
    "energy_performance_preference": _read_str(
      cpufreq_dir / "energy_performance_preference"
    ),
    "cpuinfo_min_freq_khz": _read_int(cpufreq_dir / "cpuinfo_min_freq", 0),
    "cpuinfo_max_freq_khz": _read_int(cpufreq_dir / "cpuinfo_max_freq", 0),
    "scaling_cur_freq_khz": _read_int(cpufreq_dir / "scaling_cur_freq", 0),
  }


def try_lock_cpu_dma_latency(latency_us: int = 0) -> bool:
  """Best-effort hold on ``/dev/cpu_dma_latency`` to prevent deep C-states (no-op without perms)."""
  global _DMA_LATENCY_FD
  with _LOCK:
    if _DMA_LATENCY_FD is not None:
      return True
    try:
      fd = os.open("/dev/cpu_dma_latency", os.O_WRONLY)
    except OSError:
      return False
    try:
      os.write(fd, struct.pack("i", max(0, int(latency_us))))
    except OSError:
      try:
        os.close(fd)
      except OSError:
        pass
      return False
    _DMA_LATENCY_FD = fd
    return True


def _query_os_allowed_cpus() -> tuple[int, ...]:
  if hasattr(os, "sched_getaffinity"):
    try:
      cpus = sorted(os.sched_getaffinity(0))
      if cpus:
        return tuple(cpus)
    except OSError:
      pass
  count = os.cpu_count() or 1
  return tuple(range(count))


def _allowed_logical_cpus() -> tuple[int, ...]:
  if _INITIAL_ALLOWED_CPUS is not None:
    return _INITIAL_ALLOWED_CPUS
  return _query_os_allowed_cpus()


def _snapshot_initial_allowed_cpus() -> tuple[int, ...]:
  global _INITIAL_ALLOWED_CPUS
  with _LOCK:
    if _INITIAL_ALLOWED_CPUS is None:
      _INITIAL_ALLOWED_CPUS = _query_os_allowed_cpus()
    return _INITIAL_ALLOWED_CPUS


def _discover_cpu_to_numa(
  allowed: Iterable[int],
  node_root: Path = _SYS_NODE_ROOT,
) -> dict[int, int]:
  mapping: dict[int, int] = {}
  if node_root.is_dir():
    for entry in sorted(node_root.iterdir()):
      name = entry.name
      if not (name.startswith("node") and name[4:].isdigit()):
        continue
      nid = int(name[4:])
      cpulist_file = entry / "cpulist"
      if not cpulist_file.is_file():
        continue
      try:
        for cid in parse_cpulist(cpulist_file.read_text(encoding="utf-8")):
          mapping[cid] = nid
      except (OSError, ValueError):
        continue
  for cid in allowed:
    mapping.setdefault(cid, 0)
  return mapping


def _discover_cpu_llc_id(cpu_dir: Path, fallback_pkg_id: int) -> int:
  """Resolve Last-Level Cache (L3 / CCD) domain ID for ``cpu_dir``."""
  cache_root = cpu_dir / "cache"
  if not cache_root.is_dir():
    return fallback_pkg_id

  chosen_dir: Path | None = None
  idx3 = cache_root / "index3"
  if idx3.is_dir():
    chosen_dir = idx3
  else:
    best_level = -1
    for entry in sorted(cache_root.iterdir()):
      if not entry.is_dir() or not entry.name.startswith("index"):
        continue
      lvl = _read_int(entry / "level", -1)
      if lvl >= 2 and lvl >= best_level:
        best_level = lvl
        chosen_dir = entry

  if chosen_dir is None:
    return fallback_pkg_id

  explicit_id = _read_int(chosen_dir / "id", -1)
  if explicit_id >= 0:
    return (fallback_pkg_id << 16) | explicit_id if fallback_pkg_id > 0 else explicit_id

  shared_list = chosen_dir / "shared_cpu_list"
  if shared_list.is_file():
    try:
      shared = parse_cpulist(shared_list.read_text(encoding="utf-8"))
      if shared:
        return (fallback_pkg_id << 16) | shared[0]
    except (OSError, ValueError):
      pass
  return fallback_pkg_id


def discover_cpu_topology(
  allowed_cpus: Sequence[int] | None = None,
  *,
  sys_cpu_root: Path = _SYS_CPU_ROOT,
  sys_node_root: Path = _SYS_NODE_ROOT,
) -> CpuTopology:
  """Discover physical cores, SMT siblings, NUMA nodes, L3 CCDs, and P/E frequency tiers."""
  allowed = (
    tuple(sorted(set(int(x) for x in allowed_cpus)))
    if allowed_cpus is not None
    else _allowed_logical_cpus()
  )
  if not allowed:
    allowed = (0,)

  cpu_to_numa = _discover_cpu_to_numa(allowed, node_root=sys_node_root)
  grouped: dict[tuple[int, int], list[int]] = {}
  freqs: dict[tuple[int, int], int] = {}
  numas: dict[tuple[int, int], int] = {}
  llcs: dict[tuple[int, int], int] = {}

  for cid in allowed:
    cpu_dir = sys_cpu_root / f"cpu{cid}"
    topo_dir = cpu_dir / "topology"
    pkg_id = _read_int(topo_dir / "physical_package_id", 0)
    core_id = _read_int(topo_dir / "core_id", cid)
    key = (pkg_id, core_id)
    grouped.setdefault(key, []).append(cid)
    freq = _read_int(
      cpu_dir / "cpufreq" / "cpuinfo_max_freq",
      _read_int(cpu_dir / "cpufreq" / "scaling_max_freq", 0),
    )
    if freq > freqs.get(key, 0):
      freqs[key] = freq
    numas.setdefault(key, cpu_to_numa.get(cid, 0))
    llcs.setdefault(key, _discover_cpu_llc_id(cpu_dir, pkg_id))

  pos_freqs = [f for f in freqs.values() if f > 0]
  is_hybrid = False
  perf_threshold = 0
  if pos_freqs:
    peak_freq = max(pos_freqs)
    min_freq = min(pos_freqs)
    if min_freq < int(peak_freq * _HYBRID_FREQ_RATIO):
      is_hybrid = True
      perf_threshold = int(peak_freq * _HYBRID_FREQ_RATIO)

  groups = tuple(
    CpuCoreGroup(
      package_id=pkg_id,
      core_id=core_id,
      numa_node=numas[(pkg_id, core_id)],
      max_freq_khz=freqs.get((pkg_id, core_id), 0),
      cpu_ids=tuple(sorted(cids)),
      llc_id=llcs[(pkg_id, core_id)],
      is_performance_core=(not is_hybrid)
      or (freqs.get((pkg_id, core_id), 0) >= perf_threshold),
    )
    for (pkg_id, core_id), cids in sorted(
      grouped.items(),
      key=lambda kv: (numas[kv[0]], llcs[kv[0]], kv[0][0], kv[0][1], kv[1][0]),
    )
  )
  numa_nodes = tuple(sorted({g.numa_node for g in groups}))
  llc_ids = tuple(sorted({g.llc_id for g in groups}))
  return CpuTopology(
    allowed_cpus=allowed,
    physical_groups=groups,
    numa_nodes=numa_nodes,
    llc_ids=llc_ids,
    is_hybrid_frequency=is_hybrid,
  )


def detect_cuda_numa_node(
  device: str | int | object | None = None,
  *,
  sys_pci_root: Path = _SYS_PCI_ROOT,
) -> int | None:
  """Return the Linux NUMA node attached to ``device``'s PCIe root complex, or None."""
  if device is None:
    return None
  dev_str = str(device)
  if dev_str == "cpu" or dev_str.startswith("cpu:"):
    return None
  try:
    import torch

    if not torch.cuda.is_available():
      return None
    if isinstance(device, int):
      idx = device
    elif dev_str.startswith("cuda:"):
      idx = int(dev_str.split(":", 1)[1])
    elif dev_str == "cuda":
      idx = torch.cuda.current_device()
    else:
      idx = torch.device(dev_str).index or 0
    props = torch.cuda.get_device_properties(idx)
    domain = int(getattr(props, "pci_domain_id", 0))
    bus = int(getattr(props, "pci_bus_id", -1))
    dev_id = int(getattr(props, "pci_device_id", 0))
    if bus < 0:
      return None
    bdf = f"{domain:04x}:{bus:02x}:{dev_id:02x}.0"
    numa_path = sys_pci_root / bdf / "numa_node"
    if not numa_path.is_file():
      # Scan function suffixes if function != 0
      candidates = sorted(sys_pci_root.glob(f"{domain:04x}:{bus:02x}:{dev_id:02x}.*"))
      if not candidates:
        return None
      numa_path = candidates[0] / "numa_node"
    raw = _read_int(numa_path, -1)
    return raw if raw >= 0 else None
  except Exception:
    return None


def _slice_groups_stratified(
  groups: Sequence[CpuCoreGroup],
  num_slices: int,
  slice_idx: int,
) -> tuple[CpuCoreGroup, ...]:
  """Partition ``groups`` into ``num_slices`` disjoint CCD-aligned, P/E-balanced slices."""
  ordered = sorted(
    groups,
    key=lambda g: (g.numa_node, g.llc_id, g.package_id, g.core_id, g.cpu_ids[0]),
  )
  total = len(ordered)
  if num_slices <= 1 or total <= 1:
    return tuple(ordered)
  if total < num_slices:
    return (ordered[slice_idx % total],)

  p_cores = [g for g in ordered if g.is_performance_core]
  e_cores = [g for g in ordered if not g.is_performance_core]

  # When both P-cores and E-cores exist, give every rank an equal share of P-cores first
  # and fill each rank's exact target quota from E-cores so all ranks get fast driver cores.
  if p_cores and e_cores and len(p_cores) >= num_slices:
    buckets: list[list[CpuCoreGroup]] = [[] for _ in range(num_slices)]
    targets = [
      ((r + 1) * total) // num_slices - (r * total) // num_slices
      for r in range(num_slices)
    ]
    n_p = len(p_cores)
    for r in range(num_slices):
      p_lo = (r * n_p) // num_slices
      p_hi = ((r + 1) * n_p) // num_slices
      buckets[r].extend(p_cores[p_lo:p_hi])
    e_cursor = 0
    for r in range(num_slices):
      need = max(0, targets[r] - len(buckets[r]))
      buckets[r].extend(e_cores[e_cursor : e_cursor + need])
      e_cursor += need
    return tuple(buckets[slice_idx])

  lo = (slice_idx * total) // num_slices
  hi = ((slice_idx + 1) * total) // num_slices
  return tuple(ordered[lo:hi])


def _select_rank_groups(
  topology: CpuTopology,
  local_world_size: int,
  local_rank: int,
  preferred_numa_node: int | None,
) -> tuple[CpuCoreGroup, ...]:
  groups = list(topology.physical_groups)
  total = len(groups)
  if local_world_size <= 1 or total <= 1:
    return tuple(groups)
  if local_rank < 0 or local_rank >= local_world_size:
    raise ValueError(f"local_rank={local_rank} outside [0, {local_world_size})")

  # When NUMA nodes cleanly partition across ranks and preferred_numa_node is valid:
  if preferred_numa_node is not None and len(topology.numa_nodes) > 1:
    local_node_groups = [g for g in groups if g.numa_node == preferred_numa_node]
    ranks_per_node = max(1, local_world_size // len(topology.numa_nodes))
    if len(local_node_groups) >= ranks_per_node:
      sub_rank = local_rank % ranks_per_node
      chosen = _slice_groups_stratified(local_node_groups, ranks_per_node, sub_rank)
      if chosen:
        return chosen

  return _slice_groups_stratified(groups, local_world_size, local_rank)


def partition_server_cpus(
  *,
  world_size: int = 1,
  rank: int = 0,
  local_rank: int = 0,
  local_world_size: int | None = None,
  device: str | int | object | None = None,
  driver_physical_cores: int | None = None,
  topology: CpuTopology | None = None,
  preferred_numa_node: int | None = None,
) -> CpuExecutionPlan:
  """Partition server CPUs into disjoint per-rank driver, compute-worker, and I/O-worker sets.

  - ``driver_cpu_ids`` gets the fastest socket-local P-cores (2 by default on >=6-core ranks,
    1 on 2..5-core ranks) on a single L3 CCD so CUDA/Warp kernel submission never contends with
    background workers.
  - ``worker_compute_cpu_ids`` selects 1 primary logical thread per physical P-core (preferring
    non-driver L3 CCDs) for homogeneous C-MuJoCo ``Batch`` pools without SMT/E-core stragglers.
  - ``worker_io_cpu_ids`` prefers E-cores or non-driver L3 CCD worker cores for async checkpoint
    compression, ONNX export, and coalesced TensorBoard/W&B/status logging.
  """
  topo = topology or discover_cpu_topology()
  eff_local_world = (
    int(local_world_size)
    if local_world_size is not None
    else int(os.environ.get("LOCAL_WORLD_SIZE", str(world_size)))
  )
  eff_local_world = max(1, eff_local_world)
  numa = (
    preferred_numa_node
    if preferred_numa_node is not None
    else detect_cuda_numa_node(device)
  )
  if numa is None and len(topo.numa_nodes) == 1:
    numa = topo.numa_nodes[0]

  rank_groups = list(_select_rank_groups(topo, eff_local_world, local_rank, numa))
  n_phys = len(rank_groups)

  def _driver_priority(g: CpuCoreGroup) -> tuple[int, int, int, int, int, int]:
    numa_penalty = 0 if (numa is None or g.numa_node == numa) else 1
    ecore_penalty = 0 if g.is_performance_core else 1
    return (
      numa_penalty,
      ecore_penalty,
      -g.max_freq_khz,
      g.llc_id,
      g.package_id,
      g.core_id,
    )

  ordered = sorted(rank_groups, key=_driver_priority)

  if n_phys <= 1:
    drv_groups = ordered
    wrk_groups = ordered
  else:
    if driver_physical_cores is None:
      if n_phys >= 12:
        default_drv = 4
      elif n_phys >= 6:
        default_drv = 2
      else:
        default_drv = 1
    else:
      default_drv = max(1, int(driver_physical_cores))
    n_drv = min(default_drv, n_phys - 1)
    drv_groups = ordered[:n_drv]
    wrk_groups = ordered[n_drv:]

  drv_llcs = {g.llc_id for g in drv_groups}
  p_wrk = [g for g in wrk_groups if g.is_performance_core]
  e_wrk = [g for g in wrk_groups if not g.is_performance_core]

  # Homogeneous compute workers: P-cores only (fallback to wrk_groups if only E-cores remain),
  # 1 primary thread per physical core, non-driver L3 CCDs placed first.
  comp_candidates = p_wrk if p_wrk else list(wrk_groups)
  comp_ordered = sorted(
    comp_candidates,
    key=lambda g: (
      0 if g.llc_id not in drv_llcs else 1,
      -g.max_freq_khz,
      g.llc_id,
      g.package_id,
      g.core_id,
    ),
  )
  worker_compute_cpus = tuple(g.cpu_ids[0] for g in comp_ordered)

  # Background I/O workers: prefer E-cores on hybrid chips, else non-driver L3 CCD worker cores.
  non_drv_wrk = [g for g in wrk_groups if g.llc_id not in drv_llcs]
  if e_wrk:
    io_groups = e_wrk
  elif non_drv_wrk:
    io_groups = non_drv_wrk
  else:
    io_groups = wrk_groups
  worker_io_cpus = tuple(sorted(cid for g in io_groups for cid in g.cpu_ids))

  rank_cpus = tuple(sorted(cid for g in rank_groups for cid in g.cpu_ids))
  driver_cpus = tuple(sorted(cid for g in drv_groups for cid in g.cpu_ids))
  driver_primary_cpus = tuple(g.cpu_ids[0] for g in drv_groups)
  main_thread_cpu = (
    driver_primary_cpus[0]
    if driver_primary_cpus
    else (driver_cpus[0] if driver_cpus else 0)
  )
  worker_cpus = tuple(sorted(cid for g in wrk_groups for cid in g.cpu_ids))
  llc_domains = tuple(sorted({g.llc_id for g in rank_groups}))
  torch_threads = max(1, min(4, len(drv_groups)))

  # Async reset-pool producer cores: 1..2 primary P-cores on the same NUMA node as GPU
  # (preferring non-driver LLCs for cache isolation while keeping local-NUMA pinned DMA fast).
  reset_pool_candidates = sorted(
    comp_candidates,
    key=lambda g: (
      0 if (numa is None or g.numa_node == numa) else 1,
      0 if g.llc_id not in drv_llcs else 1,
      -g.max_freq_khz,
      g.llc_id,
      g.package_id,
      g.core_id,
    ),
  )
  n_reset_pool = min(2, len(reset_pool_candidates))
  worker_reset_pool_cpus = tuple(
    g.cpu_ids[0] for g in reset_pool_candidates[:n_reset_pool]
  )

  return CpuExecutionPlan(
    rank=int(rank),
    local_rank=int(local_rank),
    world_size=int(world_size),
    preferred_numa_node=numa,
    rank_cpu_ids=rank_cpus,
    driver_cpu_ids=driver_cpus,
    worker_cpu_ids=worker_cpus,
    driver_physical_cores=len(drv_groups),
    worker_physical_cores=len(wrk_groups),
    torch_num_threads=torch_threads,
    worker_compute_cpu_ids=worker_compute_cpus,
    worker_io_cpu_ids=worker_io_cpus,
    worker_performance_cores=len(p_wrk) if p_wrk else len(wrk_groups),
    llc_domains=llc_domains,
    main_thread_cpu_id=main_thread_cpu,
    driver_primary_cpu_ids=driver_primary_cpus,
    worker_reset_pool_cpu_ids=worker_reset_pool_cpus,
  )


def bootstrap_cpu_env_before_torch(
  *,
  driver_physical_cores: int | None = None,
  is_multi_gpu_launcher: bool = False,
  set_affinity: bool = True,
  topology: CpuTopology | None = None,
  env: MutableMapping[str, str] | None = None,
  sys_pci_root: Path = _SYS_PCI_ROOT,
) -> dict[str, object]:
  """Stdlib-only CPU/OpenMP bootstrap that MUST run before ``import torch`` / ``numpy``.

  - Sets ``OMP_PROC_BIND=close``, ``OMP_PLACES=cores``, bounded ``OMP_NUM_THREADS`` /
    ``MKL_NUM_THREADS`` (2..4 matching physical driver cores), ``OPENBLAS_NUM_THREADS=1``,
    ``NUMEXPR_NUM_THREADS=1``, and ``GOMP_SPINCOUNT=200000`` via ``setdefault`` so explicit
    user overrides remain respected.
  - When NOT a multi-GPU parent launcher (single-GPU or worker rank), binds the process to
    ALL ``driver_primary_cpu_ids`` (never a single core before ``libgomp`` init!) so
    ``libgomp`` assigns 1-to-1 primary P-cores to the main thread and each OpenMP worker.
  """
  env_map = os.environ if env is None else env
  env_map.setdefault("OMP_PROC_BIND", "close")
  env_map.setdefault("OMP_PLACES", "cores")
  env_map.setdefault("OPENBLAS_NUM_THREADS", "1")
  env_map.setdefault("NUMEXPR_NUM_THREADS", "1")
  env_map.setdefault("GOMP_SPINCOUNT", "200000")

  if is_multi_gpu_launcher:
    return {
      "is_multi_gpu_launcher": True,
      "applied_affinity": False,
      "driver_primary_cpu_ids": [],
      "omp_num_threads": env_map.get("OMP_NUM_THREADS"),
      "preferred_numa_node": None,
    }

  world_size = max(1, int(env_map.get("WORLD_SIZE", "1") or "1"))
  rank = max(0, int(env_map.get("RANK", "0") or "0"))
  local_rank = max(0, int(env_map.get("LOCAL_RANK", "0") or "0"))
  local_world_size = max(
    1, int(env_map.get("LOCAL_WORLD_SIZE", str(world_size)) or str(world_size))
  )
  numa = _detect_cuda_numa_node_sysfs(
    local_rank, sys_pci_root=sys_pci_root, env=env_map
  )

  topo = topology or discover_cpu_topology()
  plan = partition_server_cpus(
    world_size=world_size,
    rank=rank,
    local_rank=local_rank,
    local_world_size=local_world_size,
    device=None,
    preferred_numa_node=numa,
    driver_physical_cores=driver_physical_cores,
    topology=topo,
  )
  n_drv = max(1, min(4, len(plan.driver_primary_cpu_ids) or plan.torch_num_threads))
  env_map.setdefault("OMP_NUM_THREADS", str(n_drv))
  env_map.setdefault("MKL_NUM_THREADS", str(n_drv))

  applied_affinity = False
  if set_affinity and plan.driver_primary_cpu_ids and hasattr(os, "sched_setaffinity"):
    _snapshot_initial_allowed_cpus()
    try:
      os.sched_setaffinity(0, set(plan.driver_primary_cpu_ids))
      applied_affinity = True
    except OSError:
      applied_affinity = False

  return {
    "is_multi_gpu_launcher": False,
    "applied_affinity": applied_affinity,
    "driver_primary_cpu_ids": list(plan.driver_primary_cpu_ids),
    "main_thread_cpu_id": plan.main_thread_cpu_id,
    "omp_num_threads": env_map.get("OMP_NUM_THREADS"),
    "omp_proc_bind": env_map.get("OMP_PROC_BIND"),
    "omp_places": env_map.get("OMP_PLACES"),
    "gomp_spincount": env_map.get("GOMP_SPINCOUNT"),
    "preferred_numa_node": plan.preferred_numa_node,
  }


def register_worker_thread(tid: int | None = None) -> int:
  """Mark an OS thread TID as a background worker so driver confinement skips it."""
  native_id = threading.get_native_id() if tid is None else int(tid)
  with _LOCK:
    _REGISTERED_WORKER_TIDS.add(native_id)
  return native_id


def pin_current_thread(cpu_ids: Sequence[int], *, is_worker: bool = False) -> None:
  """Pin the calling OS thread (not the whole process) to ``cpu_ids``."""
  if not cpu_ids or not hasattr(os, "sched_setaffinity"):
    return
  tid = threading.get_native_id()
  if is_worker:
    register_worker_thread(tid)
  try:
    os.sched_setaffinity(tid, set(int(c) for c in cpu_ids))
  except OSError:
    pass


_RUNTIME_THREAD_PREFIXES = ("pt_autograd", "cuda", "nccl")


def _read_thread_comm(tid: int) -> str:
  """Return Linux thread name from ``/proc/self/task/<tid>/comm`` (empty on failure)."""
  return (_read_str(_PROC_TASK_ROOT / str(tid) / "comm", "") or "").lower()


def confine_process_threads(
  cpu_ids: Sequence[int],
  *,
  skip_tids: Iterable[int] = (),
  preserve_subset_affinities: bool = True,
  main_cpu_id: int | None = None,
  isolate_runtime_threads: bool = True,
) -> int:
  """Pin current process and all non-worker threads in ``/proc/self/task`` to ``cpu_ids``.

  When ``preserve_subset_affinities=True`` (default), secondary OpenMP worker bindings
  (e.g. ``libgomp``'s 1-to-1 ``OMP_PROC_BIND=close`` masks on non-primary cores) are
  preserved. However, threads that piled onto the single ``main_cpu_id`` core after
  ``libgomp`` narrowed the main thread (notably ``pt_autograd_*``, ``cuda*``, ``nccl*``,
  and lazily spawned Python/CUDA helpers) are spread across ``cpu_ids`` (with hot
  PyTorch/CUDA/NCCL runtime threads isolated onto ``cpu_ids - {main_cpu_id}`` when
  ``isolate_runtime_threads=True``) so Core 0 never becomes a single-core bottleneck.
  """
  if not cpu_ids or not hasattr(os, "sched_setaffinity"):
    return 0
  ordered_cpus = tuple(int(c) for c in cpu_ids)
  mask = set(ordered_cpus)
  skipped = set(int(t) for t in skip_tids)
  eff_main_cpu = (
    int(main_cpu_id)
    if (main_cpu_id is not None and int(main_cpu_id) in mask)
    else ordered_cpus[0]
  )
  secondary_mask = mask - {eff_main_cpu}
  main_tid = getattr(threading.main_thread(), "native_id", None)
  pinned = 0
  has_get = hasattr(os, "sched_getaffinity")
  if _PROC_TASK_ROOT.is_dir():
    for entry in _PROC_TASK_ROOT.iterdir():
      if not entry.name.isdigit():
        continue
      tid = int(entry.name)
      if tid in skipped:
        continue
      try:
        comm = _read_thread_comm(tid) if isolate_runtime_threads else ""
        is_hot_runtime = bool(
          isolate_runtime_threads
          and secondary_mask
          and comm.startswith(_RUNTIME_THREAD_PREFIXES)
        )
        if is_hot_runtime:
          os.sched_setaffinity(tid, secondary_mask)
          pinned += 1
          continue
        if preserve_subset_affinities and has_get:
          cur = os.sched_getaffinity(tid)
          # Never leave main thread or children stuck on a single core {eff_main_cpu}:
          # widening main_tid to the full driver mask ensures lazily spawned threads
          # (e.g. pt_autograd_0 created on the first .backward()) never inherit {0}.
          stuck_on_main_core = len(mask) > 1 and cur == {eff_main_cpu}
          if (
            cur
            and cur.issubset(mask)
            and len(cur) < len(mask)
            and not stuck_on_main_core
          ):
            continue
        target = (
          secondary_mask
          if (
            isolate_runtime_threads
            and len(secondary_mask) >= 2
            and main_tid is not None
            and tid != main_tid
            and has_get
            and os.sched_getaffinity(tid) == {eff_main_cpu}
          )
          else mask
        )
        os.sched_setaffinity(tid, target)
        pinned += 1
      except OSError:
        continue
  else:
    try:
      skip_cur = False
      if preserve_subset_affinities and has_get:
        cur = os.sched_getaffinity(0)
        stuck_on_main_core = len(mask) > 1 and cur == {eff_main_cpu}
        if (
          cur and cur.issubset(mask) and len(cur) < len(mask) and not stuck_on_main_core
        ):
          skip_cur = True
      if not skip_cur:
        os.sched_setaffinity(0, mask)
        pinned = 1
    except OSError:
      pass
  return pinned


def apply_cpu_execution_plan(
  plan: CpuExecutionPlan,
  *,
  configure_torch_threads: bool = True,
  primary_driver_only: bool = False,
  lock_dma_latency: bool = True,
  warn_powersave: bool = True,
) -> dict[str, object]:
  """Apply ``plan`` to the current training rank without touching RNG or GPU state."""
  global _ACTIVE_PLAN, _WARNED_POWERSAVE
  with _LOCK:
    _ACTIVE_PLAN = plan
    worker_tids = set(_REGISTERED_WORKER_TIDS)

  target_cpus = (
    plan.driver_primary_cpu_ids
    if (primary_driver_only and plan.driver_primary_cpu_ids)
    else plan.driver_cpu_ids
  )
  _snapshot_initial_allowed_cpus()
  pinned_threads = confine_process_threads(
    target_cpus,
    skip_tids=worker_tids,
    preserve_subset_affinities=True,
    main_cpu_id=plan.main_thread_cpu_id,
    isolate_runtime_threads=True,
  )
  interop_threads: int | None = None
  if configure_torch_threads:
    import torch

    if torch.get_num_threads() != plan.torch_num_threads:
      torch.set_num_threads(plan.torch_num_threads)
    try:
      if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    except RuntimeError:
      pass
    try:
      interop_threads = int(torch.get_num_interop_threads())
    except Exception:
      interop_threads = None

  dma_locked = try_lock_cpu_dma_latency(0) if lock_dma_latency else False
  cpufreq = probe_cpufreq_telemetry(plan.main_thread_cpu_id)
  if (
    warn_powersave
    and not _WARNED_POWERSAVE
    and cpufreq.get("scaling_governor") == "powersave"
  ):
    _WARNED_POWERSAVE = True
    warnings.warn(
      f"[MLAB4_Fast CPU] CPU {plan.main_thread_cpu_id} is using scaling_governor='powersave' "
      f"(driver={cpufreq.get('scaling_driver')}, EPP={cpufreq.get('energy_performance_preference')}, "
      f"cur={cpufreq.get('scaling_cur_freq_khz')} kHz / max={cpufreq.get('cpuinfo_max_freq_khz')} kHz). "
      "Non-root mitigations active (primary-core pinning + OMP_PROC_BIND=close + GOMP_SPINCOUNT=200000); "
      "for maximum turbo stability run: sudo cpupower frequency-set -g performance",
      RuntimeWarning,
      stacklevel=2,
    )

  info = plan.to_dict()
  info["pinned_existing_threads"] = pinned_threads
  info["primary_driver_only"] = bool(primary_driver_only)
  info["torch_num_interop_threads"] = interop_threads
  info["omp_proc_bind"] = os.environ.get("OMP_PROC_BIND")
  info["omp_places"] = os.environ.get("OMP_PLACES")
  info["omp_num_threads"] = os.environ.get("OMP_NUM_THREADS")
  info["gomp_spincount"] = os.environ.get("GOMP_SPINCOUNT")
  info["dma_latency_locked"] = dma_locked
  info["cpufreq"] = cpufreq
  return info


def get_active_cpu_plan() -> CpuExecutionPlan | None:
  """Return the active ``CpuExecutionPlan`` if configured in this process."""
  with _LOCK:
    return _ACTIVE_PLAN


def get_worker_cpu_ids() -> tuple[int, ...]:
  """Return reserved background worker logical CPUs (or all allowed CPUs if unpartitioned)."""
  plan = get_active_cpu_plan()
  if plan is not None and plan.worker_cpu_ids:
    return plan.worker_cpu_ids
  return _allowed_logical_cpus()


def get_performance_cpu_ids(
  cpu_ids: Sequence[int] | None = None,
  *,
  one_per_core: bool = True,
  topology: CpuTopology | None = None,
) -> tuple[int, ...]:
  """Filter ``cpu_ids`` down to high-frequency P-cores (optionally 1 logical thread per core)."""
  topo = topology or discover_cpu_topology()
  allowed_set = (
    set(int(c) for c in cpu_ids) if cpu_ids is not None else set(topo.allowed_cpus)
  )
  if not allowed_set:
    return ()
  pos_freqs = [g.max_freq_khz for g in topo.physical_groups if g.max_freq_khz > 0]
  threshold = 0
  if pos_freqs:
    peak = max(pos_freqs)
    if min(pos_freqs) < int(peak * _HYBRID_FREQ_RATIO):
      threshold = int(peak * _HYBRID_FREQ_RATIO)

  out: list[int] = []
  for g in topo.physical_groups:
    if threshold > 0 and g.max_freq_khz > 0 and g.max_freq_khz < threshold:
      continue
    if not g.is_performance_core and threshold == 0:
      continue
    present = [cid for cid in g.cpu_ids if cid in allowed_set]
    if not present:
      continue
    if one_per_core:
      out.append(present[0])
    else:
      out.extend(present)
  if not out:
    # Fallback if subset contains only E-cores: still deduplicate SMT siblings if one_per_core
    for g in topo.physical_groups:
      present = [cid for cid in g.cpu_ids if cid in allowed_set]
      if present:
        if one_per_core:
          out.append(present[0])
        else:
          out.extend(present)
  return tuple(out)


def get_worker_compute_cpu_ids() -> tuple[int, ...]:
  """Return 1 primary logical CPU per physical P-core for homogeneous compute worker pools."""
  plan = get_active_cpu_plan()
  if plan is not None and plan.worker_compute_cpu_ids:
    return plan.worker_compute_cpu_ids
  return get_performance_cpu_ids(get_worker_cpu_ids(), one_per_core=True)


def get_batch_eval_cpu_ids() -> tuple[int, ...]:
  """Return homogeneous primary P-core logical CPUs for C-MuJoCo ``Batch`` Sim2Sim workers."""
  return get_worker_compute_cpu_ids()


def get_worker_io_cpu_ids() -> tuple[int, ...]:
  """Return background I/O logical CPUs (preferring E-cores or non-driver L3 CCDs)."""
  plan = get_active_cpu_plan()
  if plan is not None and plan.worker_io_cpu_ids:
    return plan.worker_io_cpu_ids
  topo = discover_cpu_topology()
  e_groups = [g for g in topo.physical_groups if not g.is_performance_core]
  if e_groups:
    return tuple(sorted(cid for g in e_groups for cid in g.cpu_ids))
  return get_worker_cpu_ids()


def get_worker_reset_pool_cpu_ids() -> tuple[int, ...]:
  """Return 1..2 same-NUMA primary P-cores reserved for the async CPU reset-state producer."""
  plan = get_active_cpu_plan()
  if plan is not None and plan.worker_reset_pool_cpu_ids:
    return plan.worker_reset_pool_cpu_ids
  compute = get_worker_compute_cpu_ids()
  return compute[:2] if compute else get_worker_cpu_ids()[:2]


def get_optimal_batch_sim_threads(
  nsim: int | None = None,
  *,
  max_cap: int = 32,
) -> int:
  """Size C-MuJoCo ``Batch`` thread pools to homogeneous physical P-cores (zero SMT/E-core skew)."""
  compute_cpus = get_worker_compute_cpu_ids()
  count = max(1, min(int(max_cap), len(compute_cpus)))
  if nsim is not None:
    count = max(1, min(count, int(nsim)))
  return count


def get_cold_path_worker_count(max_cap: int = 16) -> int:
  """Determine optimal thread count for GIL-releasing cold-path I/O, SHA-256, and MuJoCo forward."""
  env_override = os.environ.get("MJLAB_CPU_IO_WORKERS")
  if env_override is not None:
    try:
      return max(1, int(env_override))
    except ValueError:
      pass
  plan = get_active_cpu_plan()
  if plan is not None:
    perf_cores = plan.worker_performance_cores or plan.worker_physical_cores
    return max(1, min(max_cap, perf_cores, len(plan.worker_cpu_ids)))
  topo = discover_cpu_topology()
  return max(1, min(max_cap, topo.num_performance_cores))


def make_worker_thread_pool(
  max_workers: int | None = None,
  *,
  cpu_ids: Sequence[int] | None = None,
) -> ThreadPoolExecutor:
  """Create a ``ThreadPoolExecutor`` whose OS threads pin themselves to ``worker_cpu_ids``."""
  workers = max_workers if max_workers is not None else get_cold_path_worker_count()
  workers = max(1, int(workers))
  if cpu_ids is not None:
    worker_cpus = tuple(int(c) for c in cpu_ids)
  else:
    plan = get_active_cpu_plan()
    worker_cpus = plan.worker_cpu_ids if plan is not None else ()

  def _init_worker() -> None:
    if worker_cpus:
      pin_current_thread(worker_cpus, is_worker=True)

  return ThreadPoolExecutor(
    max_workers=workers,
    thread_name_prefix="sm_cpu_worker",
    initializer=_init_worker if worker_cpus else None,
  )
