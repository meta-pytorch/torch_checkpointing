# Distributed Checkpointing and Resharding

This guide covers the distributed side of `torch_checkpointing`: how ranks
identify themselves, how they coordinate at save time, how sharding metadata is
collected and shared between save and load, and how a checkpoint saved
under one device mesh / placement can be loaded under a different one
(resharding).

See [./key_concepts.md](./key_concepts.md) for the core building blocks
(the `CheckpointManager`, the payload / `into=` model) and
[./tutorials.md](./tutorials.md) for a complete training loop.

> **Two tracks.** The common case at the top uses the high-level
> `CheckpointManager` — you declare a resharder per item and the manager wires
> the sharding-metadata pipeline on both save and load for you. The numbered
> reference sections below document the mechanisms it wires: rank identity,
> barriers, the metadata pipeline, and the resharding internals. They double as
> the guide for driving the low-level savers and loaders directly, and for
> writing a custom `Resharder`. See [Extensibility](./extensibility.md) for the
> full set of extension points.

> **Status: advanced / less battle-tested.** Single-rank and simple data-parallel
> saves and loads are the well-trodden path. The multi-rank metadata aggregation
> and DTensor resharding paths described below are newer and exercised by fewer
> workloads. Treat them as advanced features: validate end-to-end on your own
> configuration before relying on them, and expect rougher edges than the
> single-rank flow.

---

## The common case: save distributed, reshard on load

Most users come here for one task: *I saved a checkpoint on one set of ranks (or one device mesh) and want to load it onto a different one.* With the high-level `CheckpointManager` that is one declaration and two calls — you **declare a resharder per item** in the config, and the manager auto-wires the sharding-metadata pipeline on **both save and load**. Rank identity is auto-detected from the process group (see §1), and you pass plain `{name: value}` dicts. It runs under `torchrun` and assumes your model state is made of `DTensor`s, handled by the built-in `DefaultResharder`.

**1. Declare which items to reshard** — bind an `ItemSpec` with a `DefaultResharder` to each item, once, in the config:

```python
from torch_checkpointing import CheckpointManager, ItemSpec
from torch_checkpointing.default_resharder import DefaultResharder

manager = CheckpointManager(CheckpointManager.Config(
    items={"model": ItemSpec(resharder=DefaultResharder())},
))
```

`Config.items` maps each key to its `ItemSpec`; use the `Config.with_async_save()` / `Config.with_sync_save()` presets to pick the async or sync pipeline. (For a multi-rank save to shared storage the manager coordinates the ranks with a barrier so all shards are present before the checkpoint is published — see §2.)

**2. Save on the original ranks** — the manager records the source sharding layout next to the shards (resharding on load depends on it):

```python
write_future = manager.save(path, {"model": model.state_dict()})
write_future.result()  # block only where you need the bytes durable
```

**3. Load on the new ranks / mesh** — pass the live model, built under the *new* layout, as the `into=` target; the resharder redistributes each stored shard onto the rank that now owns it:

```python
manager.load(path, into={"model": model.state_dict()})  # `model` is already built under the new layout
```

That is the whole contract: **declare a resharder on each item and the manager does the rest.** It records the source sharding metadata on save and wires the target metadata on load — the two-sided coordination automatically, on both ends. There is nothing to omit and no fast-path footgun to trip: the manager wires both sides for you, so a checkpoint with a declared resharder always reshards when the layout differs and always takes a plain direct read when it doesn't.

The reference sections below document the mechanisms the manager wires — rank identity, save-time coordination, the metadata pipeline, the resharding internals, and writing a resharder for non-DTensor state. Read them to understand what happens under the hood, or as the guide for driving the low-level savers and loaders directly.

---

## 1. Rank identity: `RankInfo`

`CheckpointManager` auto-detects rank identity from the default process group, so
most users never construct one of these. This section documents what it detects
(and what you would pass explicitly when driving the low-level savers directly or
running a multi-role topology).

Every distributed component is parameterized by a `RankInfo`
(`torch_checkpointing/types.py`), a plain dataclass:

```python
@dataclass
class RankInfo:
    global_rank: int
    global_world_size: int
    role_rank: int
    role_world_size: int
```

There are two distinct notions of rank:

- **Global rank / world size** — the rank's position across the entire job.
  Metadata aggregation and DTensor resharding key off the *global* rank.
- **Role rank / world size** — the rank's position within its role. Barrier
  coordination and metadata-file writing use the *role* rank (for example, only
  `role_rank == 0` writes the `metadata.pkl` file and hosts the barrier's
  TCPStore server).

In a homogeneous single-role job the two coincide. They diverge when a job runs
multiple roles (for example, trainer ranks alongside separate policy-model
ranks) and each role checkpoints independently.

### Auto-detection from the default process group

You rarely construct `RankInfo` by hand. The saver factories in
`torch_checkpointing/builder.py` fall back to `_get_default_rank_info()`, which
reads the default PyTorch process group:

```python
def _get_default_rank_info() -> RankInfo:
    if dist.is_initialized():
        return RankInfo(
            global_world_size=dist.get_world_size(),
            global_rank=dist.get_rank(),
            role_rank=dist.get_rank(),
            role_world_size=dist.get_world_size(),
        )
    else:
        return RankInfo(
            global_world_size=1,
            global_rank=0,
            role_rank=0,
            role_world_size=1,
        )
```

So if `torch.distributed` is initialized, both `make_sync_checkpoint_saver` and
`make_async_checkpoint_saver` pick up global rank and world size automatically,
and set role rank/world size equal to the global values. If it is not
initialized, you get the single-rank fallback. Pass an explicit `rank_info=` to
either factory when your role topology differs from the global one.

---

## 2. Cross-rank coordination: barriers

At save time, all ranks write their shards independently, then coordinate before
the checkpoint is renamed into its final location. That coordination is a
**barrier**, defined in `torch_checkpointing/barriers.py`.

### `BarrierConfig` and `TCPStoreBarrierConfig`

`BarrierConfig` is an abstract dataclass; concrete configs create concrete
barriers:

```python
@dataclass
class BarrierConfig(abc.ABC):
    timeout_barrier_init_sec: int

    @abc.abstractmethod
    def create_barrier(self, rank_info: RankInfo) -> "Barrier": ...


@dataclass
class TCPStoreBarrierConfig(BarrierConfig):
    use_checkpoint_barrier_tcpstore_libuv: bool
    tcpstore_port: int
    master_address: str

    def create_barrier(self, rank_info: RankInfo) -> "TCPStoreBarrier":
        return TCPStoreBarrier(config=self, rank_info=rank_info)
```

`TCPStoreBarrier` uses a PyTorch `TCPStore` for synchronization. The rank with
`role_rank == 0` is the master and eagerly starts the store server; other ranks
connect on first use. Each `execute_barrier(timeout_secs)` call sets the rank's
current sequence number in the store and waits (via
`torch.distributed.elastic.utils.store.barrier`) for all `role_world_size` ranks
to reach the same sequence number, then increments the sequence counter. Because
it uses a dedicated `TCPStore` rather than the collective process group,
checkpoint coordination stays independent of ongoing collective communication.

### `DefaultStoreBarrierConfig` — the default

`DefaultStoreBarrier` needs no endpoint of its own: it opens a *client* handle to
the store `init_process_group` already stood up, so there is no second port to
pick, agree on across ranks and keep free. Its keys live under
`key_prefix/generation`, so they cannot collide with the process group's own keys
in that store, nor with those of a barrier built earlier (keys are never deleted,
and a rebuilt barrier's sequence numbers restart at zero).

Two consequences worth knowing:

- **A role of one rank never touches the store.** There is nobody to meet, so the
  barrier passes immediately, writes no keys and needs no process group at all —
  which is what lets single-process training hold one without calling
  `init_process_group`. Only `role_world_size > 1` needs the store; asking for a
  barrier across several ranks with no process group to share one is an error.
- **The store's address is captured when the config is serialized.** The barrier is
  built in the write subprocess, which never called `init_process_group` and so
  cannot look the store up; `DefaultStoreBarrierConfig.__getstate__` records the
  coordinates on the way out instead.

### Where the barrier fits in a save

The barrier is configured on `CheckpointWriterConfig`
(`torch_checkpointing/checkpoint_writer.py`):

```python
@dataclass
class CheckpointWriterConfig:
    checkpoint_write_barrier_timeout_sec: int = 600
    barrier_config: BarrierConfig | None = field(
        default_factory=DefaultStoreBarrierConfig
    )
    file_write_max_threads: int = 1
    temp_dir_prefix: str = DEFAULT_TEMP_DIR_PREFIX  # "tmp_"
    write_to_temp_dir: bool = True
    replace_existing: bool = False
```

`DefaultStoreBarrierConfig` is the default because it costs nothing to hold: it
coordinates on the store the process group already has, and a role of one rank
skips the store entirely (see §2 above) while still putting the writer on the
commit path below. Opting out means `barrier_config=None`, which gives up the
commit too.

By default, inside `CheckpointWriter.write()` the ordering is:

1. Run `pre_write_callback` with the final destination; raising aborts the write.
2. On `role_rank == 0`, remove a temporary directory left by an interrupted
   save of the same path, then wait for every rank at the staging barrier so
   none writes into it before it is cleared.
3. Write all shard files (and, on `role_rank == 0`, the metadata file) into the
   temporary directory.
4. Run `pre_finalize_callback` (see below).
5. Wait for every rank at the write barrier, so every shard is written.
6. On `role_rank == 0`, atomically rename the temporary directory to the final
   path.
7. Run `finalize_callback`.

Both barriers use `checkpoint_write_barrier_timeout_sec`. After a barrier times
out, build a new writer rather than reusing it: ranks that did and did not pass
the barrier no longer agree on the barrier sequence.

The temporary-directory-then-rename dance is what makes a checkpoint atomic:
readers never observe a half-written directory, on storage that renames a
directory in one step (see
[Choosing storage for checkpoints](storage.md#choosing-storage-for-checkpoints)).

Rank 0's cleanup in step 2 deletes the leftover directory file by file, so its
time grows with the number of files in it, while the other ranks wait at the
staging barrier.

### Replacing an existing checkpoint

By default, step 6 refuses a final path that already holds a checkpoint and
raises `FileExistsError`. Set `replace_existing=True` (it requires
`write_to_temp_dir=True`) to replace it instead. Role rank 0 then:

1. deletes the existing checkpoint's `metadata.pkl`, so a partly deleted
   checkpoint never looks complete;
2. deletes the rest of the existing checkpoint;
3. renames the temporary directory onto the final path.

The old checkpoint is deleted only after every rank has written the new one, at
the write barrier. A crash during the delete leaves a final path without
`metadata.pkl`, which readers skip as incomplete and the next save of the path
replaces; until then, neither checkpoint can be loaded from that path. The delete
takes one call per object, so on remote storage that window grows with the
number of files.

A file or a symlink at the final path raises `NotADirectoryError`; a symlink is
never followed into the directory it points at. Any rename error other than
`FileExistsError` propagates without touching the final path.

```python
config = SyncCheckpointSaverConfig(
    writer_config=CheckpointWriterConfig(replace_existing=True),
)
```

### Disabling the temporary directory

`write_to_temp_dir` decides whether files are staged in a temporary directory and renamed in step 6. It defaults to
`True`; set it to `False` and every rank writes directly to the final path. Steps
2 and 6 are then skipped: the write barrier in step 5, if a barrier is
configured, is the only one before `finalize_callback`. Nothing is renamed, so a reader can see the checkpoint
before every rank has finished writing.

This is for a backend where renaming a directory is NOT an atomic operation.
For example, AWS S3 does not support this: a directory rename requires copying
every file to its new home and then deleting the old ones, which is slow,
expensive, and non-atomic.

Choose this option if your `finalize_callback` implements some external
mechanism for guaranteeing atomicity -- for example writing to a registry or
adding a marker file.

```python
config = SyncCheckpointSaverConfig(
    writer_config=CheckpointWriterConfig(write_to_temp_dir=False),
)
```

### Disabling the barrier

Set `barrier_config=None`, which also requires `write_to_temp_dir=False`: there
is no rank to rename the temporary directory into place, so staging into one
would strand the checkpoint there. The writer then skips both synchronization
and the rename, writing directly to the final path — so a reader, or a job that
dies mid-write, can find a checkpoint with only some of its files. Choose this
only when nothing reads the path until the write is known to be complete; for a
multi-rank save to shared storage, the barrier is what guarantees every shard is
present before the checkpoint is published.

**NOTE:** This option requires also setting `write_to_temp_dir=False`: without
a barrier there is no safe way to know when to rename the temporary directory.
Setting `barrier_config=None` and `write_to_temp_dir=True` issues a warning and
force-sets `write_to_temp_dir` to `False`; this will become a hard error in a
future version.

```python
from torch_checkpointing.config import SyncCheckpointSaverConfig
from torch_checkpointing.checkpoint_writer import CheckpointWriterConfig

# No barrier and no commit: files land at the final path as they are written
config = SyncCheckpointSaverConfig(
    writer_config=CheckpointWriterConfig(
        barrier_config=None, write_to_temp_dir=False
    ),
)
```

To enable TCPStore-based coordination, supply a `TCPStoreBarrierConfig`:

```python
from torch_checkpointing.barriers import TCPStoreBarrierConfig

config = SyncCheckpointSaverConfig(
    writer_config=CheckpointWriterConfig(
        barrier_config=TCPStoreBarrierConfig(
            timeout_barrier_init_sec=300,
            use_checkpoint_barrier_tcpstore_libuv=True,
            tcpstore_port=29500,
            master_address="<rank-0 host>",
        ),
    ),
)
```

---

## 3. Write callbacks

All three hooks accept `Callable[[CallbackArgs], None]`. `CallbackArgs` is defined
in `torch_checkpointing.checkpoint_writer` and contains `path`, the writer's
`storage`, and its `event_logger`.

- **`pre_write_callback`** runs on every writing rank before writing any files.
  It receives the final destination path; raising aborts that rank's write.
  Configure this hook on `CheckpointWriterArgs`.
- **`pre_finalize_callback`** runs on every writing rank after all files are
  written but before the write barrier. Its path is the temporary directory when
  `write_to_temp_dir=True`, otherwise the final directory.
- **`finalize_callback`** runs on every writing rank after its barrier and
  rename step, with the final path. Only rank 0 performs the rename.

The two finalize hooks can also be passed to either saver factory:

```python
from torch_checkpointing.builder import make_async_checkpoint_saver
from torch_checkpointing.checkpoint_writer import CallbackArgs


def validate_checkpoint(args: CallbackArgs) -> None:
    validate_files(args.path)


def report_checkpoint(args: CallbackArgs) -> None:
    logger.info(f"Checkpoint done: {args.path}")


saver = make_async_checkpoint_saver(
    pre_finalize_callback=validate_checkpoint,
    finalize_callback=report_checkpoint,
)
```

For asynchronous saves the callbacks execute in the checkpoint subprocess, so
use picklable module-level functions, callable objects, or `functools.partial`.
The writer constructs `CallbackArgs` there; storage clients do not need to be
captured in the callback or pickled from the trainer.

---

## 4. Sharding metadata: `MetadataManager`

To reshard a checkpoint on load, the loader needs to know how the *source*
checkpoint was sharded. That description is **sharding metadata**, produced and
aggregated by a `MetadataManager` (`torch_checkpointing/metadata_manager.py`).

`CheckpointManager` constructs and wires a `MetadataManager` on both save and
load whenever any item declares a resharder — you do not build one yourself. This
section describes the pipeline the manager runs (and what you would wire by hand
if driving the low-level savers and loaders directly).

### The abstract interface

```python
class MetadataManager(ABC):
    def extract_object_metadata(self, checkpoint_info: CheckpointInfo) -> LocalMetadata: ...
    def compute_distributed_metadata(self, checkpoint_info: CheckpointInfo) -> None: ...
    def has_computed_metadata(self) -> bool: ...
    def computed_metadata_matches(self, checkpoint_info: CheckpointInfo) -> bool: ...
    def get_computed_metadata(self) -> CheckpointMetadata: ...
    def get_serialized_computed_metadata(self) -> bytes: ...
    def invalidate_computed_metadata(self) -> None: ...
    def close(self) -> None: ...
```

(All methods are abstract; `LocalMetadata` is
`dict[str, dict[NestedPath, ShardingMetadata]]`.) Only
`compute_distributed_metadata` communicates; every other method is local.

- `extract_object_metadata` walks the checkpoint items and, for each item that
  has a resharder attached, calls that resharder's `extract_sharding_metadata`
  to get per-path `ShardingMetadata`. Items without a resharder are skipped
  entirely. It is purely local — no collectives, no caching — and it is all a
  load needs: the loader calls it on every load to get this rank's *target*
  metadata.
- `compute_distributed_metadata` runs the save-side pipeline — local
  extraction, cross-rank aggregation, and construction of the global view that
  is written as the checkpoint's metadata file — and caches the result. It
  issues collectives, so every rank must call it. It does not assume the
  structure is unchanged since its previous call: it keeps the cache only if
  every rank's metadata and layouts still match it, and otherwise recomputes.
- `has_computed_metadata`, `get_computed_metadata` and
  `get_serialized_computed_metadata` read that cache on one rank. The getters
  raise if nothing is cached, and never check the cache against the current
  state.
- `computed_metadata_matches` is that check, for this rank only: whether the
  items' local metadata and the layouts of resharded items still match the
  cache.
- `invalidate_computed_metadata` drops the cache. Call it on every rank after
  changing the structure or sharding of a resharded item (see below).
- `close` releases any resources the manager holds.

### `DefaultMetadataManager`

`DefaultMetadataManager` is the batteries-included implementation:

```python
def __init__(
    self,
    rank_info: RankInfo,
    process_group: ProcessGroup | None = None,
):
```

- `process_group=None` uses the default process group for its collectives.
- `compute_distributed_metadata` decides whether its cache still holds with one
  all-reduce of a flag; only when some rank's metadata or layouts changed does it
  run the aggregation below.
- `get_serialized_computed_metadata` pickles the global view on first use and
  returns the same bytes until the next recomputation or invalidation.

What `compute_distributed_metadata` computes:

1. **Extract** local `ShardingMetadata` per item/path via
   `extract_object_metadata`.
2. **Aggregate** across ranks. For a single rank (`global_world_size == 1`, or
   when `torch.distributed` is not initialized) it builds the global view
   directly. For multi-rank it *compacts* metadata (for sharding types that
   report `equivalent_ranks`, only the representative rank — the minimum of the
   equivalent set — sends its entry, shrinking the collective payload at scale),
   `all_gather`s the pickled per-rank metadata, and merges entries that share
   the same `ShardingMetadata` into `GlobalObjectMetadata` groups.
3. **Validate** implicitly: the resulting `DistributedMetadata.__post_init__`
   checks that every rank appears in each item's layout info and that no two
   ranks map to the same file path.

`get_computed_metadata` returns the result, a `CheckpointMetadata`
(`torch_checkpointing/distributed_metadata.py`) that bundles both views:

```python
@dataclass
class CheckpointMetadata:
    distributed_metadata: DistributedMetadata
    local_metadata: dict[str, dict[NestedPath, ShardingMetadata]]
```

`DistributedMetadata.metadata` maps each item key to a
`DistributedItemMetadata`, which stores `nested_path_to_metadata`
(path → list of `GlobalObjectMetadata`, each carrying the `ShardingMetadata` and
the tuple of `ranks` that share it) plus `rank_to_layout_info` for locating each
rank's file. `DistributedItemMetadata.get_file_path(rank, checkpoint_path,
item_key)` is what the resharder uses to find a source rank's shard file.

### Sharing a manager between saver and loader

One `MetadataManager` instance can serve both a `CheckpointLoader` and a saver.
Loading never touches the manager's cache: every load extracts fresh local
target metadata from the objects it is given, and issues no collectives. A save
calls `compute_distributed_metadata` only when the manager has nothing cached,
so the first save is the only one with collectives; every save writes the cached
metadata. So a load can be followed by a save of a different set of items, and a
second load onto a different layout reshards correctly:

```python
from torch_checkpointing.builder import make_async_checkpoint_saver
from torch_checkpointing.checkpoint_loader import CheckpointLoader
from torch_checkpointing.checkpoint_reader import CheckpointReader
from torch_checkpointing.metadata_manager import DefaultMetadataManager

metadata_manager = DefaultMetadataManager(rank_info=rank_info)

reader = CheckpointReader(rank_info=rank_info, storage_config=storage_config)
loader = CheckpointLoader(reader=reader, metadata_manager=metadata_manager)
loader.load(path, checkpoint)
loader.close()

saver = make_async_checkpoint_saver(checkpoint_metadata_manager=metadata_manager)
saver.save(new_path, checkpoint)  # computes, caches and serializes metadata
```

### When the structure changes

If the structure or sharding of a resharded item changes after the first save —
for example optimizer state that only exists after the first `step()`, or state
added mid-run — call `invalidate_computed_metadata()` on every rank before the
next save, which then recomputes the metadata.

Without it, `SyncCheckpointSaver` raises: every save calls
`computed_metadata_matches`, which re-extracts this rank's metadata, a cost that
is small next to a blocking write. `AsyncCheckpointSaver` does not check, because the extraction would run
on the training thread at every save; it writes metadata for the old structure,
which a resharding load will misread. `AsyncCheckpointSaver.save(...,
validate_state_dict=True)` does check and raise, but it is a debugging aid, too
expensive for production. `CheckpointManager` does not expose its metadata
manager, so after such a change, construct a new `CheckpointManager`.

---

## 5. Resharding: loading under a different mesh/placement

Resharding is loading a checkpoint whose shards were laid out for one device mesh
/ placement into tensors laid out for a *different* one — for example changing
the tensor-parallel degree, or moving from pure data parallelism to a 2-D mesh.

With `CheckpointManager` you opt in by declaring a resharder on the item's
`ItemSpec` (§"common case"); the manager then wires both halves of the mechanism
this section describes — the resharder on each item, and a `MetadataManager` on
save and load. What follows is what that wiring drives under the hood (and what
you assemble by hand when driving the low-level loader directly).

> **The direct-read fast path.** Resharding only engages when there is a
> resharder *and* target sharding metadata. Without both, `CheckpointReader.read`
> takes a direct-read fast path: each rank reads back exactly the file its layout
> points at, with no metadata loading and no shard remapping — correct precisely
> when the load-time layout matches the save-time layout. Through
> `CheckpointManager` this is an internal optimization, not something to
> configure: because the manager wires a resharder-declared item on both ends, it
> reshards when the layout differs and takes the direct read when it doesn't. The
> two ingredients below — (a) a resharder per item and (b) a `MetadataManager` on
> the loader — are exactly what the manager supplies; you assemble them yourself
> only when driving the low-level loader directly.

### 5a. Attach a resharder per item

Through `CheckpointManager` a resharder is declared on the item's `ItemSpec`
(see [./key_concepts.md](./key_concepts.md)); the low-level path carries it on the
`CheckpointItem`. During `extract_object_metadata`, only items whose `resharder is
not None` contribute sharding metadata:

```python
for item_key, checkpoint_item in checkpoint_info.checkpoint_items.items():
    if checkpoint_item.resharder is None:
        continue
    nested_path_to_metadata = checkpoint_item.resharder.extract_sharding_metadata(
        item_key, checkpoint_item.value
    )
```

For DTensor state dicts the built-in `DefaultResharder`
(`torch_checkpointing/default_resharder.py`) handles this.

### 5b. Wire a metadata manager into the loader

`CheckpointManager` does this step for you when an item declares a resharder. The
mechanism below is what it wires — and what you wire by hand when driving
`CheckpointLoader` directly.

`CheckpointLoader` takes an optional `MetadataManager`:

```python
class CheckpointLoader:
    def __init__(
        self,
        reader: CheckpointReader,
        metadata_manager: MetadataManager | None = None,
    ) -> None:
        self._reader = reader
        self._metadata_manager = metadata_manager
```

If `metadata_manager is None`, the `CheckpointReadInfo` carries no target
metadata. Even if items happen to have resharders, `Resharder.should_reshard`
then sees `target_metadata=None` and returns `False`, so every item falls back
to the direct-read path. Only when a manager is present does the loader extract
the *target* sharding metadata (via `extract_object_metadata`, on every load,
with no collectives), pass it through to the reader, and let the resharders run.
(Independently, if *no* item has a resharder — or every resharder sets
`skip_resharding=True` — the reader short-circuits to direct reads without even
loading the source metadata file.)

```python
from torch_checkpointing.checkpoint_loader import CheckpointLoader
from torch_checkpointing.metadata_manager import DefaultMetadataManager

metadata_manager = DefaultMetadataManager(rank_info=rank_info)
loader = CheckpointLoader(reader=reader, metadata_manager=metadata_manager)
loader.load(path, checkpoint)  # resharding runs for items with a resharder
loader.close()
```

### 5c. The built-in `DefaultResharder`

`DefaultResharder` uses DTensor's native placement APIs to compute shard geometry
and remap data. Its `extract_sharding_metadata` walks the item and produces a
`DTensorShardingMetadata` (from `torch_checkpointing/dtensor_metadata.py`) for
every `DTensor` it finds:

```python
result: dict[NestedPath, ShardingMetadata] = {}

def _collect(path: CheckpointPath, obj: Any, _: Any) -> None:
    if isinstance(obj, DTensor):
        result[path.nested_path] = DTensorShardingMetadata.from_dtensor(obj)
```

Every other tensor gets an `UnannotatedTensorShardingMetadata` (see "Plain
tensors" below).

`DTensorShardingMetadata` records `global_shape`, `dtype`, `stride`, a
`mesh_spec` (a `DeviceMeshSpec` with device type, mesh shape, the flattened
global rank IDs, and optional dim names), and a tuple of `placements`
(`ShardSpec(dim=...)`, `StridedShardSpec(dim=..., split_factor=...)`, or
`ReplicateSpec()`). Its `equivalent_ranks` returns the mesh's flattened rank IDs
(`mesh_spec.mesh_data`), which is what enables the metadata compaction described
above.

Planning describes each rank's local tensor as its chunks of the global tensor:
rectangles whose indices are consecutive along every dim, in the global tensor and
in the local tensor, each a `TensorChunk` with a global offset, a local offset and
a size. With `ShardSpec` and `ReplicateSpec` placements, every rank's local tensor
is one chunk, unless it is empty. A `StridedShardSpec` can leave a rank holding several chunks that are not adjacent
in the global tensor. For example, a tensor of shape `(8, 2)` with placements
`(StridedShardSpec(dim=0, split_factor=2), ReplicateSpec())` on a 2 x 2 mesh gives
rank 0 global rows 0, 1 and 4, 5, at local rows 0, 1 and 2, 3: two chunks.
`(StridedShardSpec(dim=0, split_factor=2), ShardSpec(dim=0))`, as FSDP combined
with tensor parallelism uses, gives each rank one chunk. As in
`CheckpointableTensorResharder`, chunks are used as the placements give them and
not merged, even where adjacent ones form one rectangle (a `StridedShardSpec` on a
mesh dim of size 1, say); that costs a few extra `LoadPlan`s for the same data.

Its `generate_load_plans` intersects every chunk of each source rank with every
chunk of the current rank's target, and emits one `LoadPlan` per overlap, with
offsets in each side's local tensor. Source ranks holding the same chunks
(replicas) are planned once. It reads no data:

```python
def generate_load_plans(
    self,
    item_key: str,
    target: Any,
    target_metadata: dict[NestedPath, ShardingMetadata],
    source_metadata: DistributedItemMetadata,
) -> ReshardingInfo:
```

The returned `ReshardingInfo` binds each planned path to the local tensor its
plans write into (`nested_path_to_target_tensors`; a `DTensor`'s local shard), and lists the
`NestedPath`s that could not be resharded (for example a target path whose source
metadata is missing, or source metadata it cannot interpret). The reader then
hands the plans of every resharded item to its load executor, which reads the
source files and copies the planned chunks (§7).

#### Plain tensors

A tensor that is neither a `DTensor` nor a `CheckpointableTensor` is recorded,
by both built-in resharders, as `UnannotatedTensorShardingMetadata`: its
`global_shape` and `dtype`. The rank that records it holds the whole tensor, and
only the ranks that record it hold it, so its `equivalent_ranks` is `None` and
each holder sends its own metadata: a tensor that only some ranks save is
recorded on those ranks only. `DefaultResharder` also accepts a
`CheckpointableTensor` if one zero-offset chunk covers the entire local and
global tensor. It raises for other annotations rather than dropping the path;
use `CheckpointableTensorResharder` for those tensors. Unannotated records do
not encode a device; to relocate a direct torch-file read, supply `map_location`.

On load, for each plain tensor or plain-tensor path being loaded:

- If the ranks that saved the path disagree about its shape, dtype, or kind (some
  saved a plain tensor, others a sharded one), the load raises a `ValueError`
  naming the path and the ranks, before any file is read.
- If this rank saved the same whole tensor, the item can be read directly.
- Otherwise the path is planned, and read only from a rank that saved it. A
  plain target can be filled from saved `DTensor` (or annotated) shards, and a
  `DTensor` (or annotated) target from a saved plain tensor; such changes of
  kind are always planned, never read directly.

Checkpoints written before this metadata existed recorded each plain tensor as a
`DTensorShardingMetadata` replicated over a 1-D mesh of every rank.
`DefaultResharder` treats such a record as a plain tensor when the shape, dtype
and world size match, so those checkpoints still load directly on the same
topology, non-tensor values included. Such records name every rank as a holder,
even ranks that did not save the tensor; they are read as recorded. The legacy
format does not distinguish these records from a real `DTensor` replicated on
an unnamed world mesh. Loading that `DTensor` into a plain target is therefore
ambiguous if the record matches the direct-read rule above. Rank-sensitive
resharding assumes the reader's configured rank agrees with the running rank
(rank zero for a non-distributed process).

### 5d. The built-in `CheckpointableTensorResharder`

> **Experimental.** For state made of `DTensor`s, `DefaultResharder` is still
> preferred.

`CheckpointableTensorResharder` (`torch_checkpointing/checkpointable_tensor_resharder.py`)
records every tensor it reshards as `CheckpointableTensorShardingMetadata`: the
global shape, and for each shard of the rank's local tensor, its global offset,
its local offset and its size. It accepts these kinds of tensors:

- Tensors implementing the `CheckpointableTensor` protocol
  (`torch_checkpointing/checkpointable.py`), whose `global_shape`,
  `global_offsets`, `local_offsets` and `local_sizes` attributes describe their
  shards. A local tensor may hold several shards, and padding between them.
- `DTensor`s, whose shards it derives from their placements. A `_StridedShard`
  placement that leaves a rank holding blocks that are not adjacent globally
  yields one shard per block.

Any other tensor is recorded as `UnannotatedTensorShardingMetadata` and loaded
as a whole tensor from the ranks that saved it, as described under "Plain
tensors" in §5c. A plain target saved as `DTensorShardingMetadata` alone does
not make its item reshard.

A Hugging Face export saved with it can be consolidated: consolidation reads
each shard from where it sits in the tensor its rank wrote, including shards with
padding between them or that do not span every column.

On load, each target shard is filled from the saved shards that overlap it, and
each part is read from the lowest source rank that saved it, so replicated or
overlapping saved shards are read once. A path whose target shards the saved
shards do not fully cover is reported as non-reshardable. The metadata describes
one rank, so `should_reshard` compares each target with what *this* rank saved,
not with any rank's metadata. The plans it emits are plain copies that
`DefaultLoadPlanExecutor` executes.

The saved shards need not have been recorded by this resharder. A tensor saved
as `DTensorShardingMetadata`, as `DefaultResharder` saves a `DTensor`, is read
as the shards each rank that saved it holds, derived from its placements. One
replicated along every mesh dimension is read whole from the lowest rank that
saved it, without deriving any rank's shards.

### The direct-read fast path vs. `should_reshard`

Even with a resharder and a metadata manager wired up, resharding only *runs*
where it is actually needed. `Resharder.should_reshard(source_metadata,
target_metadata)` decides per item: the default returns `False` when either side
is missing metadata, and otherwise returns `True` only if some path's target
sharding does not match any source rank group. Separately,
`Resharder.skip_resharding` (default `False`) lets a resharder short-circuit
metadata loading entirely — use it for job-retry scenarios where the mesh is
provably identical between save and load, to avoid the metadata-loading overhead.

---

## 6. Writing a custom `Resharder`

To support a sharding scheme beyond DTensor, subclass `Resharder`
(`torch_checkpointing/resharding.py`). A resharder decides *what* to load: it
plans which chunks of which saved tensors fill each target tensor, and never
reads checkpoint data itself. The load executor (§7) does the reading, the same
way for every resharder. Two methods are abstract; three are optional overrides.

### Required: `extract_sharding_metadata`

```python
@abc.abstractmethod
def extract_sharding_metadata(
    self,
    item_key: str,
    item_value: Any,
) -> dict[NestedPath, ShardingMetadata]:
    ...
```

Walk `item_value` and return a `ShardingMetadata` for each sharded object,
keyed by its `NestedPath` within the item. Return an empty dict if the item
holds no sharded objects. Your `ShardingMetadata` subclass must implement
`to_dict` / `from_dict` (it auto-registers by type name for polymorphic
deserialization) and the `equivalent_ranks` property. The metadata manager
groups ranks by the hash and equality of their metadata, so equal metadata must
mean the same layout. `ShardingMetadata` provides value `__eq__` and `__hash__`
through `_pack()` (the serialized form), and a frozen dataclass replaces them
with its generated ones. If you write your own, never memoize the hash in the
instance (e.g. with `functools.cached_property`): metadata is pickled to other
ranks, whose string hashes differ.

### Required: `generate_load_plans`

```python
@abc.abstractmethod
def generate_load_plans(
    self,
    item_key: str,
    target: Any,
    target_metadata: dict[NestedPath, ShardingMetadata],
    source_metadata: DistributedItemMetadata,
) -> ReshardingInfo:
    ...
```

Return a `ReshardingInfo` with:

- `nested_path_to_load_plans` — for each target path, the ordered sequence of
  frozen `LoadPlan`s that fill it. A plan copies the chunk at
  `src_offsets`/`src_sizes` in source `src_rank`'s file into the chunk at
  `offsets`/`sizes` of the target. The default executor derives the source
  tensor's FQN from the target's `NestedPath`; the plan itself contains no path.
  Built-in resharders return tuples; custom resharders may also return lists.
- `nested_path_to_target_tensors` — the tensor each planned path writes into, normally all of
  `resolve_targets`. Every planned path needs one (construction rejects a plan
  without one); paths without plans may have one and are not written.
- `non_reshardable_paths` — the paths you could not plan.

Do not read checkpoint data or modify `target` here. The built-in resharders
and default executor do not remap source names. A future remapping API could
bind each target path to ordered batches of plans, each with its own source
name, without putting names in `LoadPlan`.

### Optional: `resolve_targets`

```python
def resolve_targets(
    self,
    item_key: str,
    target: Any,
) -> dict[NestedPath, torch.Tensor]:
```

Return the local tensor that each tensor leaf of `target` loads into. The default
returns every tensor leaf, with each `DTensor` replaced by its local shard.
Override it when your annotation system wraps local tensors in its own type. The
returned tensors must follow these rules:

- **Share storage with the live target.** Return the tensor itself or a view of
  it, never a copy: no `clone()`, no `contiguous()`, no `reshape` that copies.
  Views need not be contiguous: narrowed, transposed, and strided views are fine.
- **Plan in the returned tensor's coordinates.** `LoadPlan.offsets` and `sizes`
  index the returned tensor's own shape, not the shape of the tensor it views.
  Writing through a transposed view does not need `transpose_dims`.
- **Stay put until the load finishes.** Do not resize, replace, or write the
  targets between planning and the end of the load.

### Optional: `should_reshard`

```python
def should_reshard(
    self,
    source_metadata: DistributedItemMetadata | None,
    target_metadata: dict[NestedPath, ShardingMetadata] | None,
) -> bool:
```

Override to customize when resharding is triggered — for example to allow certain
layout differences, compare only mesh topology, or add performance heuristics.
The default returns `False` if either side is missing metadata, and otherwise
returns `True` when some path's target sharding does not match any source rank
group.

### Optional: `skip_resharding`

```python
@property
def skip_resharding(self) -> bool:
    return False
```

Override to return `True` to skip metadata loading and resharding checks
altogether (identical save/load configuration on retry).

---

## 7. Customizing how plans are read: `LoadPlanExecutor`

A load executor decides *how* planned data is read: which files are open at once,
in what order, and how the planned chunks reach their targets. It is separate
from the resharders, which decide *what* to read, so one executor serves every
annotation system. Replace it to prefetch, or to schedule and combine reads
across items, without touching any resharder.

The reader owns one executor, which loads every resharded item. It first plans
all of them, then makes a single call:

```python
class LoadPlanExecutor(abc.ABC):
    @abc.abstractmethod
    def execute(
        self,
        items: Mapping[str, ReshardingInfo],
        context: LoadExecutionContext,
    ) -> None:
        ...
```

`items` maps each item key to its bound plans, in load order. `context` carries
the checkpoint directory, the storage backend, and each item's source metadata;
`context.source_metadata[item_key].get_layout_info(src_rank, item_key)` locates
the file a plan reads. An executor must:

- Return only when no work it started can still write a target: CPU targets
  filled, accelerator copies queued on the caller's current stream.
- Raise on failure. Targets may then be partly written.
- Treat `items` as read-only. Different items may share storage, so it may write
  two items concurrently only if their targets are disjoint.

Items that are read directly, without resharding, never reach the executor, and
the reader does not call it at all when nothing reshards on this rank. Ranks can
therefore differ in whether they call `execute`, so an executor must not rely on
every rank calling it, for example to run collectives.

### The built-in `DefaultLoadPlanExecutor`

`DefaultLoadPlanExecutor` (`torch_checkpointing/default_load_plan_executor.py`)
loads items one at a time, in order, reading each item's source files
concurrently. It reads only the bytes each plan needs where the file format
allows it, and otherwise reads whole files, one at a time to bound memory:

```python
DefaultLoadPlanExecutor(
    read_strategy=ReshardingReadStrategy.AUTO,  # or OFFSET, FULL_FILE
    file_read_workers=None,  # files read concurrently; None splits a per-host default
)
```

It runs plain copies only: `transpose_dims` must be empty or the identity (a
permutation raises `NotImplementedError`), source and target chunks must have
the same shape, and targets must be local strided tensors. It checks every plan
of every item before it reads any file.

### Wiring an executor in

Through `CheckpointManager`, set it on the load configuration:

```python
from torch_checkpointing import CheckpointManager, ItemSpec
from torch_checkpointing.config import CheckpointLoaderConfig
from torch_checkpointing.default_load_plan_executor import DefaultLoadPlanExecutor
from torch_checkpointing.default_resharder import DefaultResharder

manager = CheckpointManager(CheckpointManager.Config(
    items={"model": ItemSpec(resharder=DefaultResharder())},
    load=CheckpointLoaderConfig(
        load_plan_executor=DefaultLoadPlanExecutor(file_read_workers=4),
    ),
))
```

When driving the reader directly, pass it as
`CheckpointReader(..., load_plan_executor=...)`. Either way the default is a
`DefaultLoadPlanExecutor()`.

---

## Summary

| Concern | Class / knob | File |
| --- | --- | --- |
| High-level entry point | `CheckpointManager`, `ItemSpec(resharder=...)` | `checkpoint_manager.py` |
| Rank identity | `RankInfo`, `_get_default_rank_info()` | `types.py`, `builder.py` |
| Cross-rank coordination | `BarrierConfig`, `DefaultStoreBarrierConfig` (the default), `TCPStoreBarrierConfig` | `barriers.py` |
| Disable coordination *and* the atomic commit | `CheckpointWriterConfig(barrier_config=None)` | `checkpoint_writer.py` |
| Keep coordination, drop the temp dir | `CheckpointWriterConfig(write_to_temp_dir=False)` | `checkpoint_writer.py` |
| Write hooks | `pre_write_callback`, `pre_finalize_callback`, `finalize_callback` | `builder.py`, `checkpoint_writer.py` |
| Metadata pipeline | `MetadataManager`, `DefaultMetadataManager` | `metadata_manager.py` |
| Metadata payload | `CheckpointMetadata`, `DistributedMetadata`, `DistributedItemMetadata` | `distributed_metadata.py` |
| Resharding (planning) interface | `Resharder`, `LoadPlan`, `ReshardingInfo` | `resharding.py` |
| Built-in DTensor resharder | `DefaultResharder`, `DTensorShardingMetadata` | `default_resharder.py`, `dtensor_metadata.py` |
| Load execution interface | `LoadPlanExecutor`, `LoadExecutionContext` | `load_plan_executor.py` |
| Built-in executor | `DefaultLoadPlanExecutor`, `ReshardingReadStrategy` | `default_load_plan_executor.py` |
| Executor wiring | `CheckpointLoaderConfig(load_plan_executor=...)`, `CheckpointReader(load_plan_executor=...)` | `config.py`, `checkpoint_reader.py` |
| Loader wiring | `CheckpointLoader(reader, metadata_manager)` | `checkpoint_loader.py` |

Through `CheckpointManager` resharding is a single declaration: give an item's
`ItemSpec` a resharder and the manager wires the source metadata on save and the
target metadata on load — both ends, automatically. Under the hood (and when
driving the low-level savers and loaders directly) that means a resharder on each
item plus a metadata manager on save and load; with either absent the loader
takes the direct-read fast path, which is correct exactly when the layout is
unchanged.
