import bisect
import csv
import logging
import math
import os
import random
import time
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Set, Union

import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.fs as pafs
import shutil
import torch
from torch.utils.data import IterableDataset, get_worker_info

from ...tokenizers import TOKENIZER_TYPE
from ..logging_utils import log_rank_0
from ..parallel import ProcessGroupManager


@dataclass
class train_config:
    def __init__(self, d=None):
        if d is not None:
            for key, value in d.items():
                setattr(self, key, value)

    def set(self, key, value):
        setattr(self, key, value)

    def __repr__(self):
        kws = [f"{key}={value!r}" for key, value in self.__dict__.items()]
        return "{}({})".format(type(self).__name__, ", ".join(kws))


def get_ibm_dataloaders(args, tokenizer) -> None:
    assert len(args.datasets) == 1
    cfg = train_config(args.datasets[0].class_args)

    cfg.set("batch_size", args.training_parameters.micro_batch_size)
    cfg.set("seq_len", cfg.sequence_length)
    cfg.set("checkpoint_interval", args.save_args.save_interval)
    cfg.set("gradient_accumulation_steps", args.training_parameters.gradient_accumulation_steps)

    train_dataloader = build_experimental_data_loader(cfg, tokenizer)
    val_dataloaders = []
    test_dataloaders = []

    return train_dataloader, val_dataloaders, test_dataloaders


def _get_latest(targdir, qualifier=lambda x: True):
    """Fetch the latest file or folder written to target directory, subject to name passing the qualifier fn.
    If directory is empty or nonexistent or no items qualify, return None."""
    if os.path.exists(targdir) and len(os.listdir(targdir)) > 0:
        latest = max(
            [os.path.join(targdir, x) for x in os.listdir(targdir) if qualifier(os.path.join(targdir, x))],
            key=lambda path: int(path.split("/")[-1].split("-")[1]),
            default=0,
        )
        if latest == 0:
            return None
        return latest
    return None


def _shard_partition(itemlist: List[Any], rank: int, worldsize: int) -> List[Any]:
    """
    Partition itemlist into worldsize chunks, grab chunk corresponding to rank and return.
    """
    return itemlist[(rank * len(itemlist)) // worldsize : ((rank + 1) * len(itemlist)) // worldsize]


def _shard_inclusive(itemlist: List[Any], rank: int, worldsize: int) -> List[Any]:
    """
    In cases where len(itemlist) % worldsize != 0, allow for fractional ownership of items,
    and return the span including all owned items, fractional or otherwise.
    """
    start = math.floor(len(itemlist) * rank / worldsize)
    end = math.ceil(len(itemlist) * (rank + 1) / worldsize)
    return itemlist[start:end]


class _StatefulDataset(IterableDataset):
    """
    Stub for stateful datasets, extends data.IterableDataset with state_dict methods.
    All subclasses should specify the params to be considered stateful or reshardable in the
    self.state_params and self.reshard_params lists.
    """

    def __init__(
        self,
        datapath: str,
        rank: int,
        worldsize: int,
    ):
        assert rank >= 0, f"Rank {rank} must be a positive integer"
        assert worldsize > rank, f"Worldsize {worldsize} must be greater than rank {rank}"
        assert datapath is None or (
            os.path.isdir(datapath) and len(os.listdir(datapath)) > 0
        ), f"Data path {datapath} must be a non-empty folder or None"
        self.state_params: List[str] = []
        self.reshard_params: List[str] = []

        # Default fields
        self.datapath = datapath
        self.rank = rank
        self.worldsize = worldsize
        self.local_worldsize = -1

        # Setup / loading flags
        self.load_worldsize = worldsize
        self.is_setup = False

    def setup(self):
        """
        This method should contain all setup depending on datapath or rank.
        It is called after init, but immediately before any other operation.
        Certain operations higher up in the pipeline may change rank or datapath
        after init (for example, wrapping in a subdataset sampler layer, or copying
        to worker processes), so all rank- and datapth- dependent ops are deferred to
        this function.
        Currently, this function simply adjusts rank/worldsize to account for
        multiprocess dataloaders.
        """
        if not self.is_setup:
            self.is_setup = True
            # Perform adjustment only if not already adjusted (i.e. via _WrapperDataset)
            if self.local_worldsize == -1:
                info = get_worker_info()
                # print(f"info={info}")
                if info is None or info.num_workers == 1:
                    # No multi-worker rank adjustment needed
                    self.local_worldsize = 1
                else:
                    self.local_worldsize = info.num_workers
                    self.worldsize = self.worldsize * self.local_worldsize
                    self.rank = self.local_worldsize * self.rank + info.id

    def statename(self, x: str):
        # Note that this naming convention implicitly disallows repeated layers in the dataset pipeline
        return self.__class__.__name__ + "." + x

    def state_dict(self):
        """
        Retrieve all state and reshard flags (each worker/process saves its own state dict shard).
        On the off chance that you're saving a checkpoint with zero steps, run setup first.
        """
        self.setup()
        return {self.statename(flag): getattr(self, flag) for flag in self.state_params + self.reshard_params}

    def _reshard(self, sharded_list):
        """
        Sharded_list is a list of lists, where each "shard" sublist must have the same length.
        These shards should tightly span only the partition of data owned by this worker.
        (i.e. if global_list is the list of all entries, sharded_list = _shard_inclusive(global_list) ).
        Determine fractional ownership of shards, and get the flattened partition owned by this worker.
        """
        # How many shards did _shard_inclusive() drop to the left of sharded_list?
        shard_offset = math.floor(self.load_worldsize * self.rank / self.worldsize)
        # How long are the list shards?
        shard_len = len(sharded_list[0])
        for i, shard in enumerate(sharded_list):
            assert len(shard) == shard_len, f"Shard {i} with length {len(shard)} does not match expected {shard_len}"
        # How many list items did _shard_inclusive() drop to the left of the flattened sharded_list?
        item_offset = shard_len * shard_offset
        # How many list items are there in total?
        n_items = self.load_worldsize * shard_len
        # The indices of the flattened sharded_list that this worker owns
        my_items = range(
            int(n_items * self.rank / self.worldsize) - item_offset,
            int(n_items * (self.rank + 1) / self.worldsize) - item_offset,
        )
        # Pull out owned items
        return [sharded_list[i // shard_len][i % shard_len] for i in my_items]

    def load_state_dict(self, state_dicts, sharded_input=False):
        """
        Input state_dicts is a list of state_dicts. If sharded_input=False, this is expected to be the
        global list of states across all checkpoint shard files. If sharded_input=True, this expects
        _shard_inclusive(global_state_list). Handling reduced inputs allows for much more efficient loading.
        Workflow:
        1. Run setup to prepare dataset
        2. if sharded_inputs is false, shard the inputs.
        3. If worldsize matches checkpoint, pull state and reshard params from the given checkpoint
            shard (state_dicts is a singleton list).
        4. If worldsize does not match checkpoint, toss state params and assemble reshard params from
            across given state_dicts. In this case state_dicts may be singleton (for fractional ownership)
            or multi-element (for multiple/partitioned ownership).
        5. Return reduced input for use by downstream loading functions
        """
        self.setup()
        if not sharded_input:
            self.load_worldsize = len(state_dicts)
            state_dicts = _shard_inclusive(state_dicts, self.rank, self.worldsize)
        if self.load_worldsize == self.worldsize:
            [
                setattr(self, flag, state_dicts[0][self.statename(flag)])
                for flag in self.state_params + self.reshard_params
            ]
        else:
            for flag in self.reshard_params:
                reshard = self._reshard([sd[self.statename(flag)] for sd in state_dicts])
                setattr(self, flag, reshard)
        return state_dicts

    def load_from_path(self, path: str):
        """
        Count shard files in the specified checkpoint folder and determine overlap with current
        rank and worldsize partition. Load only matching shardfile(s) and pass to load_state_dict.
        This is more efficient than sharding the full loaded state.
        """
        assert os.path.exists(path), "Specified checkpoint does not exist"
        assert not os.path.isfile(path), "Checkpoint should be a folder of shard states"
        fileshards = [x for x in os.listdir(path) if "loader" in x]
        fileshards = sorted(fileshards, key=lambda x: int(x.split("_")[2][:-4]))
        assert len(fileshards) > 0, "Checkpoint directory must contain checkpoint files with 'loader' in the name"
        self.load_worldsize = len(fileshards)
        # Grab only the shard files holding data we currently own
        my_fileshards = _shard_inclusive(fileshards, self.rank, self.worldsize)
        states = [torch.load(os.path.join(path, x), weights_only=False) for x in my_fileshards]
        self.load_state_dict(states, True)

    def save_to_path(self, path: str):
        """
        Grab recursive shard states and save all shard states to the specified checkpoint folder
        """
        os.makedirs(path, exist_ok=True)
        state = self.state_dict()
        torch.save(state, os.path.join(path, f"loader_state_{self.rank}.pth"))


class _WrapperDataset(_StatefulDataset):
    """
    Stub for nested wrappers of _StatefulDatasets. Extends state fns with recursion.
    Requires a single instantiated sub-dataset (which may be replicated during setup fn).
    """

    def __init__(
        self,
        dataset: _StatefulDataset,
    ):
        self.dataset = dataset
        # Inherit default flags from sub-dataset
        super().__init__(self.dataset.datapath, self.dataset.rank, self.dataset.worldsize)

    def setup(self):
        """
        Datapath/rank/worldsize percolate upwards recursively during initialization, so
        now we project any desired changes downward, also recursively.
        We also project local_worldsize downward to prevent subsequent layers from
        further inflating the rank/worldsize - we only need to account for multiprocessing once!
        Any code overriding this function should still include this functionality.
        """
        if not self.is_setup:
            super().setup()
            self.dataset.datapath = self.datapath
            self.dataset.rank = self.rank
            self.dataset.worldsize = self.worldsize
            self.dataset.local_worldsize = self.local_worldsize
            self.dataset.setup()

    def load_state_dict(self, state_dicts, sharded_input=False):
        """
        Sets all specified flags at the current level, then recurses into wrapped dataset.
        """
        self.setup()
        sharded_dicts = super().load_state_dict(state_dicts, sharded_input)
        self.dataset.load_worldsize = self.load_worldsize
        self.dataset.load_state_dict(sharded_dicts, True)
        return sharded_dicts

    def state_dict(self):
        """
        Fetches state dict recursively from wrapped layers, then adds specified flags.
        Overlapping flags are overwritten with a warning.
        """
        self.setup()
        out = self.dataset.state_dict()
        state = super().state_dict()
        for flag in self.state_params + self.reshard_params:
            if flag in out:
                logging.warning(
                    f"Loader {self.rank}: flag {flag} already present in state_dict with value {out[flag]}. "
                    + f"Overwriting with value {state[flag]}"
                )
        out.update(state)
        return out


class _ShardFileHandler:
    """
    Stub for shard file readers of different formats.
    Must implement open, length, indexing, and slicing functions.
    """

    def is_legal(self, filepath: str):
        """
        Given a file path, determine if it qualifies for this handler.
        Ideally does not involve opening the file.
        """
        return os.path.isfile(filepath)

    def open(self, path: str):
        """
        Open the file, to be indexed via self.get() method.
        Avoid reading entire multi-Gb files when possible!
        """
        raise NotImplementedError

    def length(self, path: str):
        """
        Calculate the number of documents in the given file.
        Avoid reading entire multi-Gb files when possible!
        """
        raise NotImplementedError

    def get(self, reader, index: int, drop_tokens: Set):
        """
        Given the output of self.open() and an index, return the document at that index.
        Then, remove the first and/or last items if they appear in drop_tokens.
        Try to avoid reading entire documents at a time in case of long documents,
        but this is less important than avoiding reading entire files as above.
        Output must support len() method.
        """
        raise NotImplementedError

    def slice(self, doc, index: int, n_pull: int) -> List:
        """
        Given a long document, retrieve n_pull consecutive items starting from index.
        Again, try to be memory-efficient when doing so, but efficiency in self.get()
        and self.open() is far more important.
        Must return a python list.
        """
        raise NotImplementedError


class ArrowHandler(_ShardFileHandler):
    """
    Reader for indexable, pre-tokenized PyArrow shard files.
    Pyarrow shard files are expected to hold multiple RecordBatches,
    where each RecordBatch has a field consisting of a single token list
    (i.e. each document is a single sequence under an e.g."token" field,
    and the file is a list of such sequences).

    A preferred format as we can load document chunks without having to ever pull
    the entire document or shard file, allowing for graceful handling of large documents.
    Non-standard data format, though.
    """

    def __init__(self, col_name: str = "tokens"):
        self.col_name = col_name

    def is_legal(self, filepath: str):
        return "arrow" in os.path.splitext(filepath)[1]

    def open(self, path: str):
        return pa.ipc.open_file(pa.memory_map(path))

    def length(self, path: str):
        return self.open(path).num_record_batches

    def get(self, reader: pa.RecordBatchFileReader, index: int, drop_tokens: Set):
        doc = reader.get_batch(index)[self.col_name]
        if len(doc) > 0 and doc[0].as_py() in drop_tokens:
            doc = doc.slice(1, len(doc) - 1)
        if len(doc) > 0 and doc[-1].as_py() in drop_tokens:
            doc = doc.slice(0, len(doc) - 1)
        return doc

    def slice(self, doc: pa.UInt32Array, index: int, n_pull: int) -> List:
        return doc.slice(index, n_pull).to_pylist()


class ParquetHandler(_ShardFileHandler):
    """
    Reader for indexable parquet shard files, common in HF datasets.
    Here we assume reasonably small shard files (<5Gb) and documents (<100k tokens),
    as we rely on parquet/pandas for efficient file reading, and tokenize entire documents
    before getting/slicing. However, this is a standard and widely-used data format.
    """

    def __init__(self, tokenizer: TOKENIZER_TYPE, col_name: str = "text"):
        self.tokenizer = tokenizer
        self.col_name = col_name

    def is_legal(self, filepath: str):
        return "parquet" in os.path.splitext(filepath)[1]

    def open(self, path: str):
        colnames = pq.read_metadata(path).schema.names
        legal_fields = ["text", "content", "contents"]
        overlap = set(legal_fields).intersection(set(colnames))
        assert len(overlap) == 1, f"{len(overlap)} shared column names detected, need 1 ({overlap})"
        name = overlap.pop()
        return pq.read_pandas(path, columns=[name], partitioning=None)[name]

    def length(self, path: str):
        return pq.read_metadata(path).num_rows

    def get(self, reader, index: int, drop_tokens: Set):
        doc = self.tokenizer.encode(str(reader[index])[:128_000])
        if len(doc) > 0 and doc[0] in drop_tokens:
            doc = doc[1:]
        if len(doc) > 0 and doc[-1] in drop_tokens:  # Recheck len for edge case where doc=[eos]
            doc = doc[:-1]
        return doc

    def slice(self, doc: List, index: int, n_pull: int) -> List:
        return doc[index : index + n_pull]


# ── COS transient-error resilience (added by scripts/patch_cos_retry.py) ───────────────────────────────────
_COS_TRANSIENT = ("SERVICE_UNAVAILABLE", "SlowDown", "Throttl", "InternalError", "Timeout", "timed out",
                  "Connection", "ConnectionError", "503", "500", "RequestTimeout", "temporarily", "reset by peer")


def _cos_is_transient(e):
    s = str(e)
    return any(t.lower() in s.lower() for t in _COS_TRANSIENT)


def _cos_retry(fn, *, label=""):
    """Retry a COS/S3 network op through transient errors (503 SERVICE_UNAVAILABLE, SlowDown, timeouts, resets)
    with exponential backoff + jitter, so one transient object-store blip does not kill a multi-day run.
    Non-transient errors (NoSuchKey, AccessDenied, ...) are re-raised immediately. Tunable via env:
    LME_COS_RETRY_ATTEMPTS (8), LME_COS_RETRY_BASE_S (1.0), LME_COS_RETRY_CAP_S (60)."""
    import os as _os
    import time as _time
    import random as _random
    attempts = int(_os.environ.get("LME_COS_RETRY_ATTEMPTS", "8"))
    base = float(_os.environ.get("LME_COS_RETRY_BASE_S", "1.0"))
    cap = float(_os.environ.get("LME_COS_RETRY_CAP_S", "60"))
    for i in range(1, attempts + 1):
        try:
            return fn()
        except (OSError, IOError) as e:
            if i >= attempts or not _cos_is_transient(e):
                raise
            delay = min(cap, base * (2 ** (i - 1))) * (0.5 + _random.random())
            print(f"[cos-retry] {label}: attempt {i}/{attempts} failed ({type(e).__name__}: {e}); "
                  f"retrying in {delay:.1f}s", flush=True)
            _time.sleep(delay)


class COSParquetHandler(ParquetHandler):
    """
    COS-streaming ParquetHandler: fetches each shard from object storage on open(), caches it on
    node-local disk, and evicts old shards (LRU, `keep` deep). Enumeration/sizes/doc-counts come from a
    precomputed meta/counts.csv + zero-byte placeholder tree (scripts/cos_build_manifest.py), so setup()
    downloads nothing; only the shards a worker actually reads are pulled, then deleted -> the PVC never
    holds the full dataset. Config is threaded via the FSDPDataset class_args (cfg.cos_*).

    Mapping:  local placeholder  <local_root>/<rel>  <->  COS object  s3://<bucket>/<cos_root>/<rel>
    """

    def __init__(self, tokenizer, col_name="contents", *, bucket, cos_root, local_root, cache_dir, keep=2):
        super().__init__(tokenizer, col_name)
        self.bucket = bucket
        self.cos_root = cos_root.strip("/")
        self.local_root = local_root.rstrip("/")
        self.cache_dir = os.path.join(cache_dir, str(os.getpid()))
        self.keep = max(1, int(keep))
        self._fs = None
        self._lru = []
        os.makedirs(self.cache_dir, exist_ok=True)

    def _s3(self):
        if self._fs is None:
            ep = os.environ["AWS_ENDPOINT_URL"].replace("https://", "").replace("http://", "")
            self._fs = pafs.S3FileSystem(
                endpoint_override=ep,
                access_key=os.environ["AWS_ACCESS_KEY_ID"],
                secret_key=os.environ["AWS_SECRET_ACCESS_KEY"],
                region=os.environ.get("AWS_REGION", "us-east"),
                scheme="https",
                retry_strategy=pafs.AwsStandardS3RetryStrategy(
                    max_attempts=int(os.environ.get("LME_COS_S3_MAX_ATTEMPTS", "10"))),
            )
        return self._fs

    def _cos_key(self, path):
        rel = os.path.relpath(path, self.local_root)
        return rel, f"{self.cos_root}/{rel}"

    def _fetch(self, path):
        rel, key = self._cos_key(path)
        local = os.path.join(self.cache_dir, str(os.getpid()), rel)
        if not (os.path.exists(local) and os.path.getsize(local) > 0):
            os.makedirs(os.path.dirname(local), exist_ok=True)
            tmp = local + "." + str(os.getpid()) + ".tmp"
            def _dl():
                with self._s3().open_input_file(f"{self.bucket}/{key}") as s, open(tmp, "wb") as d:
                    shutil.copyfileobj(s, d, 16 * 1024 * 1024)
            try:
                _cos_retry(_dl, label=f"fetch {key}")
            except Exception:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                raise
            os.replace(tmp, local)
        if local in self._lru:
            self._lru.remove(local)
        self._lru.append(local)
        while len(self._lru) > self.keep:
            old = self._lru.pop(0)
            try:
                os.remove(old)
            except OSError:
                pass
        return local

    def open(self, path):
        return super().open(self._fetch(path))

    def length(self, path):
        _, key = self._cos_key(path)
        return _cos_retry(
            lambda: pq.read_metadata(self._s3().open_input_file(f"{self.bucket}/{key}")).num_rows,
            label=f"length {key}")


class PreprocessDataset(_WrapperDataset):
    """
    Wrapper for a _StatefulDataset that applies a specified preprocessing
    or augmentation function to dataset outputs.
    ...
    Args
    ----
    dataset : _StatefulDataset
        Fully instantiated dataset
    aug_fn : function (any -> any)
        The augmentation function to apply to each dataset item.
    """

    def __init__(
        self,
        dataset: _StatefulDataset,
        aug_fn: Callable,
    ):
        super().__init__(dataset)
        self.aug_fn = aug_fn

    def __iter__(self):
        dataset = iter(self.dataset)
        while True:
            out = next(dataset)
            yield self.aug_fn(out)


class CheckpointDataset(_WrapperDataset):
    """
    Wrapper for a _StatefulDataset that implements auto-checkpoint saving every n steps.
    Useful for setting n_workers > 0, so that workers do not rely on the master process
    for state saving (inter-process communication unsupported in PyTorch datasets).
    ...
    Args
    ----
    dataset : _StatefulDataset
        Fully instantiated dataset
    load_path : str
        Absolute path to checkpoint load directory. If a checkpoint exists, loads it.
    interval : int
        Saves a new checkpoint every interval.
    steps_per_batch : optional[int]
        Number of steps required to fill a single batch. Increments interval only
        when a full batch is formed. Defaults to 1.
    save_path : optional[str]
        Absolute path to checkpoint save directory. Defaults to load_path.
    """

    def __init__(
        self,
        dataset: _StatefulDataset,
        load_path: str,
        interval: int,
        steps_per_batch: int = 1,
        save_path: str = "",
    ):
        super().__init__(dataset)
        self.interval = interval
        self.spb = steps_per_batch
        if len(save_path) == 0:
            save_path = load_path
        self.load_path = load_path
        self.path = save_path
        self.step = 0
        self.ministep = 0

    def setup(self):
        if not self.is_setup:
            super().setup()
            self.load_from_path(self.load_path)

    def __iter__(self):
        self.setup()
        dataset = iter(self.dataset)
        while True:
            yield next(dataset)
            self.ministep += 1
            if self.ministep == self.spb:
                self.ministep = 0
                self.step += 1
                if self.step % self.interval == 0:
                    newpath = os.path.join(self.path, "step-" + str(self.step))
                    self.save_to_path(newpath)

    def _validate_ckp_path(self, path: str, verbose: bool = False):
        """
        Interpret path to appropriate checkpoint.
        If found, return modified path.
        If not found, return empty string.
        """
        # Does path exists, and if it exists, is it non-empty?
        if not os.path.exists(path) or len(os.listdir(path)) == 0:
            if verbose:
                log_rank_0(
                    logging.INFO, f"  Dataset: No valid checkpoint detected at {path}, dataset starting from scratch."
                )
            return ""
        # Check latest path
        latest = _get_latest(path, lambda x: x.find("/step-") > 0)
        if latest is None:
            if verbose:
                log_rank_0(
                    logging.INFO, f"  Dataset: No valid checkpoint detected at {path}, dataset starting from scratch."
                )
            return ""
        if verbose:
            log_rank_0(logging.INFO, f"Checkpoint detected at {latest}")
        # If item is not a folder, exit early
        if os.path.isfile(latest):
            if verbose:
                log_rank_0(
                    logging.INFO,
                    f"  Dataset: Detected checkpoint {latest} is a single file with no dataset info. Dataset starting from scratch.",
                )
            return ""
        # If item is a folder, check that it contains shard files
        if len([x for x in os.listdir(latest) if "loader" in x]) == 0:
            if verbose:
                log_rank_0(
                    logging.INFO,
                    f"  Dataset: Detected checkpoint {latest} exists but contains no dataset checkpoints."
                    + " Dataset starting from scratch.",
                )
            return ""
        # If item is a folder, get the step count
        self.step = int(latest.split("-")[-1])
        return latest

    def save_to_path(self, path: str):
        log_rank_0(logging.INFO, f"Saving dataset to {path}")
        start = time.time()
        super().save_to_path(path)
        log_rank_0(logging.INFO, f"Dataset successfully saved to {path}! Save time: {time.time() - start}")

    def load_from_path(self, path: str):
        # print(f"****************Inside load_from_path {path}")
        save_path = self._validate_ckp_path(self.path, False)
        if len(save_path) > 0:
            log_rank_0(
                logging.INFO,
                f"  ****************Dataset: Detected a checkpoint in the save directory {save_path}. Restoring from this checkpoint.",
            )
            path = save_path
        else:
            load_path = self._validate_ckp_path(path, True)
            if len(load_path) == 0:
                return
            else:
                path = load_path
        # If item is a folder, get the step count
        self.step = int(path.split("-")[-1])
        # Proceed
        start = time.time()
        self.dataset.load_from_path(path)
        log_rank_0(logging.INFO, f"****************Dataset checkpoint loaded! Load time: {time.time() - start}")


class PreloadBufferDataset(_WrapperDataset):
    """
    Wrapper for a StatefulDataset that implements data shuffling via a single in/out buffer.
    Fills buffer two at a time, up to desired size, then switches to one at a time to maintain size.
    Passes randomly sampled outputs one by one.
    Ensures local mixing of data without relying on sliding windows or shuffling of large buffers.
    Any two consecutive inputs will be separated by window_size steps in expectation.
    Rescaling-enabled: buffers that shrink will re-grow to window_size,
    buffers that expand will shrink back down to window_size.
    ...
    Args
    ----
    dataset : _StatefulDataset
        Fully instantiated dataset
    window_size : int
        Max size of input/output buffer
    """

    def __init__(self, dataset: _StatefulDataset, window_size: int):
        super().__init__(dataset)
        assert window_size > 1, f"Window size {window_size} must be greater than 1 for shuffling to occur"
        self.window_size = window_size
        self.g_state = None
        self.generator = torch.Generator().manual_seed(self.rank)
        self.buffer: List[List[Any]] = []
        self.buffer_size = 0
        self.state_params = ["g_state"]
        self.reshard_params = ["buffer"]

    def __iter__(self):
        dataset = iter(self.dataset)
        while True:
            # Pad out buffer if needed
            self._pad_buffer()

            # If buffer is undersized, add a datapoint
            if self.buffer_size < self.window_size:
                self.buffer[self.buffer_size] = next(dataset)
                self.buffer_size += 1

            # Swap out randomly sampled value from buffer.
            # If buffer is small, add new item.
            # If buffer is large, pop last item into that slot.
            i = torch.randint(self.buffer_size, (1,), generator=self.generator).item()
            out = self.buffer[i]
            if self.buffer_size > self.window_size:
                self.buffer[i] = self.buffer[self.buffer_size - 1]
                self.buffer_size -= 1
            else:
                self.buffer[i] = next(dataset)
            yield out

    def _pad_buffer(self):
        if self.buffer_size < self.window_size:
            self.buffer += [
                [],
            ] * (self.window_size - self.buffer_size)

    def state_dict(self):
        # Write generator state manually
        self.g_state = self.generator.get_state()
        # Prune buffer so it can be resharded in future
        self.buffer = self.buffer[: self.buffer_size]
        out = super().state_dict()
        return out

    def load_state_dict(self, state_dicts, sharded_input=False):
        sharded_dicts = super().load_state_dict(state_dicts, sharded_input)
        # Manually set generator state if it exists
        if self.g_state is not None:
            self.generator.set_state(self.g_state)
        # Manually set buffer size
        self.buffer_size = len(self.buffer)
        return sharded_dicts


class BufferDataset(_WrapperDataset):
    """
    Wrapper for a _StatefulDataset that takes in sequences of varying lengths, and packs/pads them
    into sequences of desired length. Input sequences are packed greedily until the buffer would
    otherwise overrun, then remaining values are filled depending on initialization flags.
    Also injects BOS/EOS into the packed output sequence if desired, and if BOS/EOS tokens are
    not already in those positions. Implements rescaling by simply dropping (buffer) state.
    ...
    Args
    ----
    dataset : _StatefulDataset
        Fully instantiated dataset
    seq_len : int
        The desired sequence length
    pack_hard : bool
        Split input sequences to fill output buffer, or use pad tokens to fill remaining space?
    bos_token : any | None
        Token to prepend to every output sequence. If None, no token is added. Type should match data type.
    eos_token : any | None
        Token to append to every output sequence. If None, no token is added. Type should match data type.
    pad_token : any | None
        Token used to fill out output sequence. Type should match data type.
    """

    def __init__(
        self,
        dataset: _StatefulDataset,
        seq_len: int,
        pack_hard: bool,
        bos_token=None,
        eos_token=None,
        pad_token=None,
    ):
        super().__init__(dataset)
        self.len = seq_len

        # Buffer args
        self.buffer: List[str] = []
        self.bos = bos_token
        self.eos = eos_token
        self.pad = pad_token
        self.pack_hard = pack_hard
        if not pack_hard:
            assert pad_token is not None, "Error: if using pads, you must supply a pad_token"

        self.state_params = ["buffer"]

    def _get_buffer(self, iterable, length, buffer):
        # Pull data until buffer is about to overrun, return exactly proper length
        new = []
        while len(buffer) + len(new) < length:
            buffer += new
            new = next(iterable)

        # Add bos if needed
        if self.bos is not None and (len(buffer) == 0 or buffer[0] != self.bos):
            buffer = [self.bos] + buffer

        # Handle buffer splitting
        if len(buffer) >= length:
            # If buffer is too long, force split
            out = buffer[:length]
            buffer = buffer[length:]
            if self.eos is not None and out[-1] != self.eos:
                buffer = [out[-1]] + buffer
                out[-1] = self.eos
            buffer = buffer + new
        else:
            if self.pack_hard:
                # Pack in as much of new sequence as will fit
                buffer = buffer + new
                out = buffer[:length]
                buffer = buffer[length:]
                if self.eos is not None and out[-1] != self.eos:
                    buffer = [out[-1]] + buffer
                    out[-1] = self.eos
            else:
                # Fill out with pads as needed
                if self.eos is not None and buffer[-1] != self.eos:
                    buffer.append(self.eos)
                if self.pad is not None:
                    out = buffer + [self.pad] * (length - len(buffer))
                else:
                    out = buffer
                buffer = new
        return out, buffer

    # Fill buffer line by line, delimiters and packing/splitting as appropriate
    def __iter__(self):
        dataset = iter(self.dataset)
        while True:
            out, buffer = self._get_buffer(dataset, self.len, self.buffer)
            self.buffer = buffer
            yield out


class StreamingDocDataset(_StatefulDataset):
    """
    The base distributed dataset for loading sequences/documents from pyarrow shards.
    Pyarrow shard files are expected to hold multiple recordBatches, where each recordBatch has a "tokens"
    field consisting of a single token list. (i.e. each document is a single sequence under a "token" field,
    and the file is a list of such sequences)
    Relies on a compiled metadata file to fetch shardfile lengths, assumes file already exists in the parent directory,
    and is in proper csv format (first row "dataset/filename,documents,tokens", subsequent rows these values).

    For a single dataset directory, splits shard files into x=worldsize fragments and grabs a 1/n contiguous
    span of shard fragments (contiguous to limit file reads from cloud/disk).
    Logs the number of documents owned from each shardfile, and relies on ZCG random bijection to
    map contiguous range of indices to shuffled, noncontiguous set of documents from each shard file.
    Shuffles the file list deterministically to hop from file to file.

    At runtime, iterates through documents in each shuffled shard file, pulling each shard on demand.
    Shards are thus pulled no more than once per epoch.
    Returns documents in chunks up to size max_chunksize, and handles delimiter token placement between documents.

    StreamingDocDataset grabs files from a flat directory representing a single dataset.
    For percentage-based sampling of multiple subdatasets, see SamplingDataset.
    ...
    Args
    ----
    datapath : str
        Absolute path to the dataset directory. Expects directory containing pyarrow shardfiles.
        Parent directory should contain 'meta' folder with metadata csv file inside.
    rank : int
        Current worker index
    worldsize : int
        Total number of workers
    filehandler : _ShardFileHandler
        The file handler to use for opening/reading shard files under the given datapath
    delimiter_token : Any
        Token used to indicate sequence/document breaks. Type should match data type. Required for downstream
        sampling logic (can be removed later via PreProcessDataset if needed).
    bos_token : Any | None
        Optional token used to indicate sequence/document start. Type should match data type.
    strip_tokens : set[Any]
        Token values that should be removed if detected at beginning or end of document
        (i.e. any eos/bos tokens already present in the data). Type should match data type.
    seed : int
        The random seed for deterministic shuffling/sharding
    min_length : int
        Sequences below this length are skipped
    max_chunksize : int
        Maximum sequence length to return. Break long docs into chunks of this size or shorter.
    verbose : bool
        Track setup progress?
    """

    def __init__(
        self,
        datapath: str,
        rank: int,
        worldsize: int,
        filehandler: _ShardFileHandler,
        delimiter_token: Any,
        bos_token: Optional[Any] = None,
        strip_tokens: Optional[Set[Any]] = set(),
        seed: int = 42,
        min_length: int = 1,
        max_chunksize: int = 1024,
        verbose: bool = False,
    ):
        super().__init__(datapath, rank, worldsize)
        self.seed = seed
        self.datapath = datapath
        self.filehandler = filehandler
        self.min_length = min_length
        assert max_chunksize > 0, f"Max chunksize must be a nonzero positive integer"
        self.chunksize = max_chunksize
        self.eos = delimiter_token
        self.bos = bos_token
        self.drop = strip_tokens
        self.verbose = verbose
        self.docset: List[Any] = []  # map of doc indices to (shardid, min docid, max docid)

        # Position
        self.docset_index = 0
        self.chunk_index = -1

        # Stats
        self.epochs_seen = -1
        self.tokens_seen = 0
        self.docs_seen = 0
        self.percent_seen = 0

        self.state_params = [
            "dataset",
            "docset_index",
            "chunk_index",
            "epochs_seen",
            "tokens_seen",
            "docs_seen",
            "percent_seen",
            "lcg_state",
        ]

        # Setup flags
        self.is_setup = False
        self._len = 0
        self.dataset = ""
        self.lcg_state = 0
        # print(f"Initialized StreamingDocDataset with rank {rank} self.rank {self.rank}")

    def setup(self):
        """
        All rank-dependent setup, which must occur after init
        (rank assignment, data partitioning, shuffling)
        """
        if not self.is_setup:
            super().setup()
            datapath = self.datapath
            pathsplit = (datapath, "")
            # May take an extra round to account for any trailing slashes
            while len(pathsplit[1]) == 0:
                pathsplit = os.path.split(pathsplit[0])
            pardir, dataset = pathsplit
            self.dataset = dataset

            # Assemble document set owned by this worker:
            # listdir, assemble shardfraglist (ind -> shard, frag)
            if os.environ.get("LME_COS_STREAM", "") == "1":
                # COS streaming: shard names come from meta/counts.csv (no os.walk / placeholder
                # tree). sizes + doc_counts below already read from the same CSV, so setup touches
                # no shard file; only the shards a worker reads are later pulled by COSParquetHandler.
                _meta = os.path.join(pardir, "meta")
                _cf = [x for x in os.listdir(_meta) if "counts" in x and "csv" in x] if os.path.exists(_meta) else []
                assert _cf, f"LME_COS_STREAM=1 requires {_meta}/counts*.csv"
                shards = []
                with open(os.path.join(_meta, _cf[0])) as _f:
                    for _row in csv.DictReader(_f):
                        _fp = _row["dataset/filename"]
                        _p = _fp.rfind("/" + dataset + "/")
                        if _p >= 0:
                            shards.append(_fp[_p + len(dataset) + 2 :])
                shards = sorted(set(shards))
            else:
                shards = [
                    os.path.join(root, name)[len(datapath) + 1 :]
                    for root, dirs, files in os.walk(datapath, topdown=False)
                    for name in files
                    if self.filehandler.is_legal(os.path.join(root, name))
                ]
                shards.sort()  # Ensure consistent sharding across machines
            # print(shards)

            # Find metadata file
            countfiles = []
            if os.path.exists(os.path.join(pardir, "meta")):
                countfiles = [x for x in os.listdir(os.path.join(pardir, "meta")) if "counts" in x and "csv" in x]
            if len(countfiles) > 0:
                # Count file exists, use it
                countpath = os.path.join(pardir, "meta", countfiles[0])
            else:
                countpath = ""

            # Use shard file sizes to perform partitioning
            # Create shardlist of form shardid -> [start%, end%]
            sizes = {}
            if len(countfiles) > 0:
                with open(countpath, "r") as csvfile:
                    reader = csv.DictReader(csvfile)
                    if "size" in reader.fieldnames:
                        for row in reader:
                            fullpath = row["dataset/filename"]
                            prefix = fullpath.rfind("/" + dataset + "/")
                            if prefix >= 0:
                                key = fullpath[prefix + len(dataset) + 2 :]
                                sizes[key] = int(row["size"])
            if len(sizes) > 0:
                shard_sizes = [sizes[shard] for shard in shards]
            else:
                shard_sizes = [os.path.getsize(os.path.join(datapath, shard)) for shard in shards]
            shard_sizes = [s / sum(shard_sizes) for s in shard_sizes]
            start = self.rank / self.worldsize
            end = (self.rank + 1) / self.worldsize
            shardset = {}
            tally = 0
            for i in range(len(shards)):
                if tally <= end and tally + shard_sizes[i] >= start:
                    shardset[shards[i]] = [
                        min(max((start - tally) / shard_sizes[i], 0), 1),
                        min(max((end - tally) / shard_sizes[i], 0), 1),
                    ]
                tally += shard_sizes[i]

            # Assemble length of each owned shard file
            doc_counts = {}
            if len(countfiles) > 0:
                # Count file exists, use it
                with open(countpath, "r") as csvfile:
                    reader = csv.DictReader(csvfile)
                    for row in reader:
                        fullpath = row["dataset/filename"]
                        prefix = fullpath.rfind("/" + dataset + "/")
                        if prefix >= 0:
                            key = fullpath[prefix + len(dataset) + 2 :]
                            doc_counts[key] = int(row["documents"])
            else:
                # Count file does not exist, touch every owned file for length
                # unique_shardfiles = set(shard for shard, frag in shardfrags)
                doc_counts = {shard: self.filehandler.length(os.path.join(datapath, shard)) for shard in shardset}

            # Assemble doc list for each file shard
            # Create docset of form [shardid, min docid, max docid]
            doccount = 0
            for shard in shardset:
                ndocs = doc_counts[shard]
                doc_start = round(ndocs * shardset[shard][0])
                doc_end = round(ndocs * shardset[shard][1]) - 1  # inclusive upper bound
                if doc_end >= doc_start:
                    self.docset.append([shard, doc_start, doc_end])
                    doccount += doc_end - doc_start + 1
            self._len = doccount

            if self.verbose:
                logging.info(f"    Worker {self.rank} ingested {len(self.docset)} shards from {dataset}")

            # Shuffle shard files - guaranteed inconsistent across workers
            seed = self.seed + self.rank
            random.seed(seed)
            random.shuffle(self.docset)
            # Setup doc shuffle - same guarantee
            self.lcg_state = seed

    def _get_docid(self, i):
        """
        Given a global doc index over the set of docs owned by this worker,
        return the corresponding data/shard/local index
        """
        cur = 0
        assert i <= self._len, f"You have requested an illegal doc index {i}, docset length is {self._len}"
        for shardid, min_d, max_d in self.docset:
            docrange = max_d - min_d + 1
            cur += docrange
            if cur > i:
                return shardid, docrange, min_d

    def _get_reader(self, path, newpath, reader):
        """
        If new filepath does not match the current one,
        open a new reader on that filepath (pull file on demand)
        """
        if newpath != path:
            del reader
            if self.verbose:
                logging.info(f"Worker {self.rank} opening new file {newpath}")
            reader = self.filehandler.open(newpath)
            path = newpath
        return path, reader

    def _construct_chunk(self, j, doc, n_chunks):
        """
        Grab a chunk of the desired size from the pyarrow document,
        avoiding unnecessary overhead in case of large docs
        """
        start_index = j * self.chunksize
        n_pull = self.chunksize
        if self.bos is not None:
            if j == 0:
                n_pull -= 1
            else:
                start_index -= 1
        chunk = self.filehandler.slice(doc, start_index, n_pull)
        self.tokens_seen += len(chunk)
        # Add bos/eos tokens if needed
        if self.bos is not None and j == 0:
            chunk = [self.bos] + chunk
        if j == n_chunks - 1:
            chunk = chunk + [self.eos]
        return chunk

    def _random_map_docid(self, size):
        """
        Given size of document pool, use saved state (prior index) to generate the next index via LCG.
        Implements within-shard document shuffling without materializing any large doc lists.
        """
        m = 2 ** math.ceil(math.log2(size))  # Round up to nearest power of 2
        a = 5  # A,C values known to work well with powers of 2 (Knuth, 1997, 3.2.1.3)
        c = (self.rank + self.seed) * 2 + 1
        state = self.lcg_state
        while True:
            state = (a * state + c) % m
            if state < size:
                return state

    def __iter__(self):
        if not self.is_setup:
            self.setup()
        docset_offset = self.docset_index
        lcg_offset = self.lcg_state
        residual_chunks = self.chunk_index + 1  # pick up AFTER where the ckp left off
        ndocs = self._len
        path = ""
        reader = None
        while True:
            # Iterate through docs, starting at desired offset
            for i in range(ndocs):
                doc_index = (docset_offset + i) % ndocs

                # Update stats
                if doc_index == 0:
                    self.epochs_seen += 1
                self.docset_index = doc_index
                # Map doc id to shard, id in file
                shardid, docrange, mindoc = self._get_docid(doc_index)

                # Read doc
                newpath = os.path.join(self.datapath, shardid)
                path, reader = self._get_reader(path, newpath, reader)
                # Map id in range of owned docs to new (consistently) shuffled id
                doclcg = self._random_map_docid(docrange)
                docid = doclcg + mindoc
                doc = self.filehandler.get(reader, docid, self.drop)
                if len(doc) == 0:
                    continue
                doclen = len(doc) + 1 if self.bos is None else len(doc) + 2
                if doclen >= self.min_length:
                    n_chunks = math.ceil(doclen / self.chunksize)
                    for j in range(n_chunks):
                        if i == 0 and j < residual_chunks:
                            pass
                        else:
                            self.chunk_index = j
                            # Document complete, update stats
                            if j == n_chunks - 1:
                                self.docs_seen += 1
                                self.percent_seen = self.docs_seen * 100 / (self._len + 1e-9)
                            yield self._construct_chunk(j, doc, n_chunks)

                # Advance RNG state
                self.lcg_state = doclcg

            # Load any chunks initially skipped in first doc
            self.docset_index = docset_offset
            self.lcg_state = lcg_offset
            shardid, docrange, mindoc = self._get_docid(docset_offset)
            docid = self._random_map_docid(docrange) + mindoc
            newpath = os.path.join(self.datapath, shardid)
            path, reader = self._get_reader(path, newpath, reader)
            doc = self.filehandler.get(reader, docid, self.drop)
            if len(doc) == 0:
                continue
            doclen = len(doc) + 1 if self.bos is None else len(doc) + 2
            if doclen >= self.min_length:
                n_chunks = math.ceil(doclen / self.chunksize)
                for j in range(residual_chunks):
                    self.chunk_index = j
                    yield self._construct_chunk(j, doc, n_chunks)

    def load_state_dict(self, state_dicts, sharded_input=False):
        self.setup()
        assert (
            self.load_worldsize == self.worldsize
        ), f"StreamingDocDataset does not support rescaling (ckp size: {self.load_worldsize}, world size: {self.worldsize}). Please use a ScalableShardDataset."
        d = self.dataset
        out = super().load_state_dict(state_dicts, sharded_input)
        assert d == self.dataset, f"Dataset mismatch: checkpoint contains {self.dataset}, expected {d}"
        return out


class ScalableShardDataset(_WrapperDataset):
    """
    A _WrapperDataset implementing rescalability: loading from checkpoint into a different
    number of gpus will nonetheless keep avoiding all data previously seen in the current epoch.
    This is accomplished by maintaining a large number of small StreamingDocDatasets, cloned from the
    original dataset arg with adjusted ranks, which track state individually and reshard over n_gpus.
    ...
    Args
    ----
    dataset : StreamingDocDataset
        Fully instantiated dataset. Cloned into logical workers during setup fn.
    delimiter_token : any
        Token used to indicate sequence/document breaks. Type should match data type.
    n_logical_shards : int
        Number of logical shards. Must be a multiple of world size.
    verbose : bool
        Track setup progress?
    """

    def __init__(
        self,
        dataset: StreamingDocDataset,
        delimiter_token: Any,
        n_logical_shards: int = 2048,
        verbose: bool = False,
    ):
        super().__init__(dataset)
        assert (
            n_logical_shards % self.worldsize == 0
        ), f"World size {self.worldsize} must divide n_logical_shards {n_logical_shards} evenly"
        assert n_logical_shards > 0, f"n_logical_shards {n_logical_shards} must be a positive integer"

        self.total_shards = n_logical_shards
        self.delimiter = delimiter_token
        self.verbose = verbose

        # Fields to be populated during setup / subdataset setup
        self.data: List[StreamingDocDataset] = []
        self.logicals_owned: List[int] = []
        self.n_logicals = 0
        self.n_docs_remaining: List[int] = []
        self.generator = None

        # Position "state", used only for maintaining order when n_workers is unchanged
        # For scaling up or down, logical position is meaningless, and reset
        self.current_reader = None
        self.logical_shard_states = None
        self.g_state = None

        self.state_params = ["current_reader", "g_state"]
        self.reshard_params = ["n_docs_remaining", "logical_shard_states"]

    def setup(self):
        if not self.is_setup:
            _StatefulDataset.setup(self)
            n_logical_shards = self.total_shards
            logicals = list(range(n_logical_shards))
            self.logicals_owned = _shard_partition(logicals, self.rank, self.worldsize)
            self.n_logicals = n_logical_shards // self.worldsize
            assert (
                len(self.logicals_owned) == self.n_logicals
            ), "(world size * num workers) does not divide logical shards evenly"

            # Build logical shards
            for i in range(self.n_logicals):
                self.data.append(deepcopy(self.dataset))
                self.data[-1].worldsize = n_logical_shards
                self.data[-1].load_worldsize = n_logical_shards
                self.data[-1].rank = self.logicals_owned[i]
                # print(f"self.data[-1].rank={self.data[-1].rank} {self.rank} assembled logical shard {self.logicals_owned[i]}, {i+1} of {self.n_logicals}")
                self.data[-1].local_worldsize = 1
                self.data[-1].datapath = self.datapath
                self.data[-1].verbose = self.rank == 0
                if self.verbose:
                    logging.info(
                        f"Worker {self.rank} assembled logical shard {self.logicals_owned[i]}, {i+1} of {self.n_logicals}"
                    )
            [d.setup() for d in self.data]
            self.n_docs_remaining = [d._len for d in self.data]

            self.generator = torch.Generator().manual_seed(self.rank)

    def __iter__(self):
        self.setup()
        # Grab one doc at a time in random order
        data = [iter(d) for d in self.data]
        while True:
            # Sample logical shard (or load from ckp)
            if self.current_reader is not None:
                ind = self.current_reader
            else:
                ind = torch.multinomial(
                    torch.tensor(self.n_docs_remaining, dtype=torch.float),
                    1,
                    generator=self.generator,
                ).item()
            self.current_reader = ind
            # Read doc
            out = next(data[ind])
            while out[-1] != self.delimiter:
                yield out
                out = next(data[ind])
            # Update state to show we've finished the doc
            self.current_reader = None
            self.n_docs_remaining[ind] -= 1
            if sum(self.n_docs_remaining) == 0:
                self.n_docs_remaining = [d._len for d in self.data]
                self.generator.manual_seed(self.rank)
            # Return final piece of doc
            yield out

    def state_dict(self):
        self.setup()
        # Write generator state manually
        self.g_state = self.generator.get_state()
        # Recursive fetch
        self.logical_shard_states = [d.state_dict() for d in self.data]
        return _StatefulDataset.state_dict(self)

    def load_state_dict(self, state_dicts, sharded_input=False):
        self.setup()
        sharded_dicts = _StatefulDataset.load_state_dict(self, state_dicts, sharded_input)
        # Manually set generator state if it exists
        if self.g_state is not None:
            self.generator.set_state(self.g_state)
        # Recursive set
        for i in range(self.n_logicals):
            self.data[i].load_state_dict([self.logical_shard_states[i]], True)
        return sharded_dicts


class SamplingDataset(_WrapperDataset):
    """
    A _WrapperDataset implementing percentage-based sampling: weights can be floats, and the
    number of tokens seen from each subdataset will match those weights as closely as possible.
    This is accomplished by maintaining a _StatefulDataset for each subdataset, and tracking
    the number of tokens emitted by each. Whichever loader is furthest from its target will be
    the next to pass a document.
    ...
    Args
    ----
    datapath : str
        Absolute path to the dataset directory. Expects directory to contain subfolders,
        which in turn contain shard files.
    dataset : ScalableShardDataset | StreamingDocDataset
        Fully instantiated dataset. Cloned across desired subdatasets during setup.
    delimiter_token : Any
        Token used to indicate sequence/document breaks. Type should match data type.
    datasets : list[str] | None
        A list of subdatasets to draw from. If None, draws from all subfolders of datapath.
    weights : list(float) | None
        Weights describing what percent of emitted tokens should come from each subdataset.
        Need not sum to 1. If None, tokens are drawn evenly.
    """

    def get_datasets_weights(self, datasets, weights):
        datapath = self.datapath
        countfiles = []
        if os.path.exists(os.path.join(datapath, "meta")):
            countfiles = [x for x in os.listdir(os.path.join(datapath, "meta")) if "counts" in x and "csv" in x]
        if len(countfiles) > 0:
            # Count file exists, use it
            countpath = os.path.join(datapath, "meta", countfiles[0])
        else:
            countpath = ""

        log_rank_0(logging.INFO, f"countpath={countpath}")
        if datasets is None:
            # if countpath == "": datasets=[]
            # else:
            datasets = [
                f for f in os.listdir(datapath) if not os.path.isfile(os.path.join(datapath, f)) and "meta" not in f
            ]
        if weights is None:
            if countpath == "":
                self.datasets = datasets
                self.weights = [1] * len(self.datasets)
            else:
                tokens = {}
                with open(countpath, "r") as csvfile:
                    reader = csv.DictReader(csvfile)
                    for row in reader:
                        for dataset in datasets:
                            fullpath = row["dataset/filename"]
                            prefix = fullpath.rfind("/" + dataset + "/")
                            # print(f"Looking for {dataset} in {fullpath}")
                            if prefix >= 0:
                                tokens[dataset] = tokens.get(dataset, 0) + int(row["tokens"])
                                break
                self.datasets = tokens.keys()
                self.weights = tokens.values()
        else:
            self.datasets = datasets
            self.weights = weights
        # self.datasets = ','.join(str(value) for value in tokens.keys())
        # self.weights = ','.join(str(value) for value in tokens.values())
        log_rank_0(logging.INFO, f"datasets={self.datasets}")
        assert len(self.datasets) > 0, "You must specify at least one dataset"
        assert len(self.weights) == len(
            self.datasets
        ), f"Number of weights {len(self.weights)} must match number of datasets {len(self.datasets)}"
        for w in self.weights:
            assert w > 0, f"Sampling rate {w} must be positive"
        self.weights = [w / sum(self.weights) for w in self.weights]
        log_rank_0(logging.INFO, f"weights={self.weights}")

    def __init__(
        self,
        datapath: str,
        dataset: Union[ScalableShardDataset, StreamingDocDataset],
        delimiter_token: Any,
        datasets=None,
        weights=None,
        weights_shm=None,
    ):
        super().__init__(dataset)
        self.datapath = datapath
        self.delimiter = delimiter_token

        self.get_datasets_weights(datasets, weights)
        # Optional shared-memory live weights for the ZPD+LP auto-curriculum (see get_zpd_lp_ibm_dataloaders).
        # When provided, __iter__ reads the current sampling weights from this (shared, controller-written)
        # buffer instead of the frozen self.weights list, so the curriculum propagates into every forked
        # DataLoader worker. When None, behavior is byte-identical to the static-weight path.
        self.weights_shm = weights_shm
        if self.weights_shm is not None:
            assert len(self.weights_shm) == len(
                self.datasets
            ), f"weights_shm length {len(self.weights_shm)} must match number of datasets {len(self.datasets)}"
        self.tokens_seen = [0] * len(self.datasets)
        self.current_iterator = -1
        self.state_params = ["tokens_seen", "current_iterator"]

    def _live_weights(self):
        # Current target mixture: shared-memory curriculum weights if present, else the static priors.
        if self.weights_shm is not None:
            return self.weights_shm.tolist()
        return self.weights

    def setup(self):
        if not self.is_setup:
            _StatefulDataset.setup(self)
            # Build subdataset iterators
            self.data = []
            for i, d in enumerate(self.datasets):
                self.data.append(deepcopy(self.dataset))
                self.data[-1].datapath = os.path.join(self.datapath, d)
                self.data[-1].rank = self.rank
                self.data[-1].worldsize = self.worldsize
                self.data[-1].local_worldsize = self.local_worldsize
                log_rank_0(
                    logging.INFO,
                    f"Worker {self.rank} assembled subdataset iterator for {d}, {i+1} of {len(self.datasets)}",
                )
            [d.setup() for d in self.data]

    def __iter__(self):
        self.setup()
        # Grab one doc at a time in random order
        data = [iter(d) for d in self.data]
        while True:
            if self.current_iterator != -1:
                # Finish current document
                out = next(data[self.current_iterator])
                self.tokens_seen[self.current_iterator] += len(out)
                if out[-1] == self.delimiter:
                    self.current_iterator = -1
                yield out
            else:
                # Choose new subdataset to draw from
                # (whichever is currently most underrepresented compared to target rate)
                weights = self._live_weights()
                offset = [
                    weights[i] - self.tokens_seen[i] / (sum(self.tokens_seen) + 1e-9)
                    for i in range(len(self.datasets))
                ]
                offset_argmax = max((diff, i) for i, diff in enumerate(offset))[1]
                self.current_iterator = offset_argmax

    def state_dict(self):
        self.setup()
        # Manually add state of all subloaders to self state
        out = {self.statename("sample_iterator_states"): [d.state_dict() for d in self.data]}
        out.update(_StatefulDataset.state_dict(self))
        return out

    def load_state_dict(self, state_dicts, sharded_input=False):
        self.setup()
        # Load stats
        sharded_dicts = _StatefulDataset.load_state_dict(self, state_dicts, sharded_input)
        # Load sub-iterator states
        for i, subdata in enumerate(self.data):
            # Grab just that sub-iterator across all ranks
            subdata.load_worldsize = self.load_worldsize
            subdata.load_state_dict(
                [sd[self.statename("sample_iterator_states")][i] for sd in sharded_dicts],
                True,
            )
        return sharded_dicts


_handler_map = {
    "arrow": ArrowHandler,
    "hf_parquet": ParquetHandler,
}


def _build_filehandler(cfg, tokenizer: TOKENIZER_TYPE):
    """Construct the per-shard file handler (COS-streaming / parquet / arrow) from cfg. Shared by the
    training loader and the ZPD+LP per-arm probe-stream builder so the two stay in lockstep."""
    assert cfg.file_type in _handler_map, f"File type {cfg.file_type} is not recognized ({list(_handler_map.keys())})"
    if cfg.file_type == "hf_parquet":
        assert tokenizer is not None, "You must provide a tokenizer path for hf_parquet raw text file shards."
        if getattr(cfg, "cos_stream", False):
            return COSParquetHandler(
                tokenizer,
                cfg.col_name,
                bucket=cfg.cos_bucket,
                cos_root=cfg.cos_root,
                local_root=cfg.dataset_path,
                cache_dir=cfg.cos_cache_dir,
                keep=getattr(cfg, "cos_keep", 2),
            )
        return ParquetHandler(tokenizer, cfg.col_name)
    return _handler_map[cfg.file_type](cfg.col_name)


def build_experimental_data_loader(cfg, tokenizer: TOKENIZER_TYPE, weights_shm=None):
    """
    Pytorch dataloader for stateful, distributed, and rescalable causal language model (CLM) training.
    Assumes underlying data is sequences of integer values.
    ...
    Args
    ----
    cfg : dataclass
        Training config containing seq len, dataset, dataset weight, datapath, etc. arguments
    tokenizer : TOKENIZER_TYPE
        If performing tokenization dynamically, the tokenizer to use.
    weights_shm : torch.Tensor | None
        Optional shared-memory live sampling weights for the ZPD+LP curriculum (one entry per sub-dataset,
        in the order parse_data_args returns). When given, SamplingDataset reads its target mixture from this
        buffer each doc-selection; when None the static cfg.weights path is used (unchanged behavior).
    """

    datasets, weights = parse_data_args(cfg.datasets, cfg.weights)

    def causal_lm(data_seq, prompt_len=0):
        return torch.LongTensor(data_seq)

    # Base streaming dataset. Returns doc chunks in sequence.
    # Implements dataset sampling and rescalability.
    droplist = [int(x.strip()) for x in cfg.drop_tokens.split(",") if len(x.strip()) > 0]
    droplist = droplist + [cfg.bos_token, cfg.eos_token]
    filehandler = _build_filehandler(cfg, tokenizer)

    # Base reader layer
    data = StreamingDocDataset(
        cfg.dataset_path,
        ProcessGroupManager.get_data_parallel_rank(),
        ProcessGroupManager.get_data_parallel_world_size(),
        filehandler,
        cfg.eos_token,
        bos_token=None if cfg.bos_token == -1 else cfg.bos_token,
        strip_tokens=set(droplist),
        min_length=3,
        seed=42,
    )
    # Add rescaling/resharding
    data = ScalableShardDataset(
        data,
        cfg.eos_token,
        n_logical_shards=cfg.logical_shards,
    )
    # Add multi-dataset handling
    data = SamplingDataset(
        cfg.dataset_path,
        data,
        cfg.eos_token,
        datasets=datasets,
        weights=weights,
        weights_shm=weights_shm,
    )
    # Wrap above dataset in packing logic to form constant-length lines.
    data = BufferDataset(
        data,
        cfg.seq_len + 1,
        pack_hard=True,
    )
    # Shuffle outputs in length 10k buffer. Consecutive lines appear 10k steps apart on average.
    data = PreloadBufferDataset(data, 10000)
    # Split line into input and target for the CLM task.
    data = PreprocessDataset(data, causal_lm)
    # Enable auto-saving
    if cfg.enable_checkpoint and not cfg.checkpoint_model_weights_only:
        data = CheckpointDataset(
            data,
            cfg.checkpoint_folder,
            cfg.checkpoint_interval,
            cfg.batch_size * cfg.gradient_accumulation_steps / max(1, cfg.num_workers),  # cfg.batch_size,
        )

    return iter(torch.utils.data.DataLoader(data, num_workers=cfg.num_workers, batch_size=cfg.batch_size))


def parse_data_args(datas, weights):
    # Convert csv inputs into corresponding lists of values
    def splitstrip(x):
        if isinstance(x, str):
            return [item.strip() for item in x.split(",")]
        elif isinstance(x, (list, tuple)):
            return list(x)
        elif isinstance(x, (int, float, complex)):
            return [x]
        else:
            raise ValueError(f"arg input {x} cannot be parsed.")

    if datas is not None:
        datas = splitstrip(datas)
    if weights is not None:
        weights = [float(x) for x in splitstrip(weights)]
    return datas, weights


def _build_zpd_lp_probe_batches(cfg, tokenizer, arm_names, micro_batch_size, probe_steps):
    """Cache `probe_steps` probe batches of shape [micro_batch_size, seq_len+1] per arm, drawn once from a
    fresh per-arm stream built with the SAME tokenization/packing as training (faithful probe). v1 choice:
    cached-from-train-stream (slight head overlap with training, accepted — see docs §8.17.1)."""
    probe_batches_per_arm = []
    for arm in arm_names:
        arm_cfg = deepcopy(cfg)
        arm_cfg.set("datasets", [arm])  # single-arm stream
        arm_cfg.set("weights", [1.0])
        arm_cfg.set("num_workers", 0)  # one-time pull; no need to fork workers
        arm_cfg.set("enable_checkpoint", False)  # probe streams must NOT write dataloader checkpoints
        arm_loader = build_experimental_data_loader(arm_cfg, tokenizer)
        arm_batches = []
        for _ in range(probe_steps):
            batch = next(arm_loader)
            # DataLoader yields a [micro_batch_size, seq_len+1] tensor (causal_lm -> LongTensor; default collate stacks)
            t = batch if isinstance(batch, torch.Tensor) else torch.as_tensor(batch)
            arm_batches.append(t.to(torch.long))
        probe_batches_per_arm.append(arm_batches)
        log_rank_0(
            logging.INFO,
            f"ZPD+LP probe: cached {probe_steps} x {tuple(arm_batches[0].shape)} batches for arm '{arm}'",
        )
    return probe_batches_per_arm


class TieredSamplingDataset(_WrapperDataset):
    """ZPD+LP option (B): deficit-sampling over corpus x length-tier arms, with read-time tiering.

    Like SamplingDataset (whichever arm is furthest below its target token share is served next), but a
    document's tier is only known after it is pulled and its tokens counted. So this holds one per-corpus base
    stream (deepcopied from the wrapped ScalableShardDataset, one per corpus subfolder -- exactly as
    SamplingDataset forks per sub-dataset) plus per-(corpus, tier) look-ahead buffers of whole docs. On each
    step it deficit-picks arm (corpus c, tier t) from the live shm weights; if buffer[c][t] is empty it pulls
    whole docs from corpus c (reassembling chunks until the eos delimiter -> token length is free), routing each
    into its tier buffer by bisect on the per-corpus token-length cutoffs, up to max_lookahead; on starvation it
    falls back to the nearest non-empty tier of the same corpus. Whole docs (ending in eos) are yielded straight
    to the downstream BufferDataset, which packs/splits them exactly as for the untiered stream.

    State: tokens_seen (per arm) + each per-corpus base dataset's state (recursive, like SamplingDataset). Tier
    buffers are intentionally NOT checkpointed -- precedent: BufferDataset drops its buffer on reshard; the
    per-corpus ScalableShardDataset checkpoints its own doc position so no TRAINING data is re-seen, only a few
    buffered docs are re-routed after a resume.
    """

    def __init__(
        self,
        datapath,
        dataset,
        delimiter_token,
        corpus_names,
        cutoffs,
        num_tiers,
        weights,
        weights_shm=None,
        max_lookahead=64,
        buffer_cap=512,
    ):
        super().__init__(dataset)
        self.datapath = datapath
        self.delimiter = delimiter_token
        self.corpus_names = list(corpus_names)
        self.num_tiers = int(num_tiers)
        self.cutoffs = {c: [int(x) for x in cutoffs[c]] for c in self.corpus_names}
        self.cutoffs_list = [self.cutoffs[c] for c in self.corpus_names]
        self.num_arms = len(self.corpus_names) * self.num_tiers
        _s = float(sum(weights))
        self.weights = [float(w) / _s for w in weights]
        assert len(self.weights) == self.num_arms, f"weights {len(self.weights)} != arms {self.num_arms}"
        self.weights_shm = weights_shm
        if self.weights_shm is not None:
            assert len(self.weights_shm) == self.num_arms, (
                f"weights_shm length {len(self.weights_shm)} must match number of arms {self.num_arms}"
            )
        self.tokens_seen = [0] * self.num_arms
        self.max_lookahead = int(max_lookahead)
        self.buffer_cap = int(buffer_cap)
        self._dropped = 0
        self._starve_fallback = 0
        self.corpus_data = []
        self.state_params = ["tokens_seen"]

    def _live_weights(self):
        if self.weights_shm is not None:
            return self.weights_shm.tolist()
        return self.weights

    def setup(self):
        if not self.is_setup:
            _StatefulDataset.setup(self)
            self.corpus_data = []
            for i, c in enumerate(self.corpus_names):
                self.corpus_data.append(deepcopy(self.dataset))
                self.corpus_data[-1].datapath = os.path.join(self.datapath, c)
                self.corpus_data[-1].rank = self.rank
                self.corpus_data[-1].worldsize = self.worldsize
                self.corpus_data[-1].local_worldsize = self.local_worldsize
                log_rank_0(
                    logging.INFO,
                    f"Worker {self.rank} assembled tiered corpus base for {c}, {i+1} of {len(self.corpus_names)}",
                )
            [d.setup() for d in self.corpus_data]

    def _tier_of(self, c_idx, n):
        return min(bisect.bisect_left(self.cutoffs_list[c_idx], n), self.num_tiers - 1)

    def __iter__(self):
        self.setup()
        iters = [iter(d) for d in self.corpus_data]
        delimiter = self.delimiter
        num_tiers = self.num_tiers
        ncorp = len(self.corpus_data)
        # buffers[c][t] = list of whole-doc token lists (each ends in the eos delimiter)
        buffers = [[[] for _ in range(num_tiers)] for _ in range(ncorp)]

        def pull_doc(c_idx):
            full = []
            while True:
                ch = next(iters[c_idx])  # ScalableShardDataset loops epochs forever -> no StopIteration
                full.extend(ch)
                if len(ch) > 0 and ch[-1] == delimiter:
                    return full

        while True:
            weights = self._live_weights()
            denom = sum(self.tokens_seen) + 1e-9
            offs = [weights[a] - self.tokens_seen[a] / denom for a in range(self.num_arms)]
            a = max((diff, i) for i, diff in enumerate(offs))[1]
            c, t = divmod(a, num_tiers)

            pulls = 0
            while len(buffers[c][t]) == 0 and pulls < self.max_lookahead:
                doc = pull_doc(c)
                tt = self._tier_of(c, len(doc))
                if len(buffers[c][tt]) < self.buffer_cap:
                    buffers[c][tt].append(doc)
                else:
                    self._dropped += 1
                    if self._dropped % 100000 == 1:
                        log_rank_0(
                            logging.INFO,
                            f"ZPD+LP tiered: buffer_cap={self.buffer_cap} hit; dropped #{self._dropped} "
                            f"(corpus_idx={c} tier={tt}) -- bounds memory, doc re-drawn later",
                        )
                pulls += 1

            if len(buffers[c][t]) == 0:
                # Starvation: serve the nearest non-empty tier of the same corpus (docs gathered during lookahead).
                cand = [tt for tt in range(num_tiers) if buffers[c][tt]]
                if not cand:
                    doc = pull_doc(c)
                    tt = self._tier_of(c, len(doc))
                    buffers[c][tt].append(doc)
                    cand = [tt]
                t = min(cand, key=lambda tt: (abs(tt - t), tt))
                a = c * num_tiers + t
                self._starve_fallback += 1
                if self._starve_fallback % 1000 == 1:
                    log_rank_0(
                        logging.INFO,
                        f"ZPD+LP tiered: starvation fallback #{self._starve_fallback} "
                        f"(corpus_idx={c} wanted tier -> served {t})",
                    )

            doc = buffers[c][t].pop(0)
            self.tokens_seen[a] += len(doc)
            yield doc

    def state_dict(self):
        self.setup()
        out = {self.statename("tiered_corpus_states"): [d.state_dict() for d in self.corpus_data]}
        out.update(_StatefulDataset.state_dict(self))
        return out

    def load_state_dict(self, state_dicts, sharded_input=False):
        self.setup()
        sharded_dicts = _StatefulDataset.load_state_dict(self, state_dicts, sharded_input)
        for i, subdata in enumerate(self.corpus_data):
            subdata.load_worldsize = self.load_worldsize
            subdata.load_state_dict(
                [sd[self.statename("tiered_corpus_states")][i] for sd in sharded_dicts],
                True,
            )
        return sharded_dicts


def build_tiered_experimental_data_loader(cfg, tokenizer: TOKENIZER_TYPE, cutoffs, num_tiers, weights_shm=None):
    """Like build_experimental_data_loader but routes docs into corpus x length-tier arms via
    TieredSamplingDataset (ZPD+LP option B). Separate function so the default loader stays byte-identical."""
    datasets, weights = parse_data_args(cfg.datasets, cfg.weights)

    def causal_lm(data_seq, prompt_len=0):
        return torch.LongTensor(data_seq)

    droplist = [int(x.strip()) for x in cfg.drop_tokens.split(",") if len(x.strip()) > 0]
    droplist = droplist + [cfg.bos_token, cfg.eos_token]
    filehandler = _build_filehandler(cfg, tokenizer)

    data = StreamingDocDataset(
        cfg.dataset_path,
        ProcessGroupManager.get_data_parallel_rank(),
        ProcessGroupManager.get_data_parallel_world_size(),
        filehandler,
        cfg.eos_token,
        bos_token=None if cfg.bos_token == -1 else cfg.bos_token,
        strip_tokens=set(droplist),
        min_length=3,
        seed=42,
    )
    data = ScalableShardDataset(
        data,
        cfg.eos_token,
        n_logical_shards=cfg.logical_shards,
    )
    # Equal-split corpus priors across tiers to seed the static weights (controller adapts from here).
    cw = weights if weights is not None else [1.0] * len(datasets)
    _s = float(sum(cw))
    cw = [w / _s for w in cw]
    arm_w = []
    for w in cw:
        arm_w.extend([w / num_tiers] * num_tiers)
    _a = float(sum(arm_w))
    arm_w = [w / _a for w in arm_w]

    data = TieredSamplingDataset(
        cfg.dataset_path,
        data,
        cfg.eos_token,
        corpus_names=datasets,
        cutoffs=cutoffs,
        num_tiers=num_tiers,
        weights=arm_w,
        weights_shm=weights_shm,
        buffer_cap=int(os.environ.get('LME_TIER_BUFFER_CAP', '512')),
    )
    data = BufferDataset(
        data,
        cfg.seq_len + 1,
        pack_hard=True,
    )
    _preload = int(os.environ.get('LME_PRELOAD_BUFFER', '10000'))  # tunable to fit num_workers>0 on COS
    data = PreloadBufferDataset(data, _preload)
    data = PreprocessDataset(data, causal_lm)
    if cfg.enable_checkpoint and not cfg.checkpoint_model_weights_only:
        data = CheckpointDataset(
            data,
            cfg.checkpoint_folder,
            cfg.checkpoint_interval,
            cfg.batch_size * cfg.gradient_accumulation_steps / max(1, cfg.num_workers),
        )
    return iter(torch.utils.data.DataLoader(data, num_workers=cfg.num_workers, batch_size=cfg.batch_size))


def _corpus_chunk_source(cfg, tokenizer, corpus, rank=None, worldsize=None, n_logical_shards=None):
    """Fresh single-corpus chunk stream (StreamingDocDataset->ScalableShardDataset->SamplingDataset[corpus]),
    built identically to the training base, used for cutoff sampling and per-(corpus,tier) probe building.
    Pass rank=0, worldsize=1 to make the sample identical on every DP rank (needed so tier cutoffs -- and hence
    arm definitions -- match cluster-wide without cross-rank comms)."""
    droplist = [int(x.strip()) for x in cfg.drop_tokens.split(",") if len(x.strip()) > 0]
    droplist = droplist + [cfg.bos_token, cfg.eos_token]
    filehandler = _build_filehandler(cfg, tokenizer)
    r = ProcessGroupManager.get_data_parallel_rank() if rank is None else rank
    w = ProcessGroupManager.get_data_parallel_world_size() if worldsize is None else worldsize
    data = StreamingDocDataset(
        cfg.dataset_path,
        r,
        w,
        filehandler,
        cfg.eos_token,
        bos_token=None if cfg.bos_token == -1 else cfg.bos_token,
        strip_tokens=set(droplist),
        min_length=3,
        seed=42,
    )
    nls = cfg.logical_shards if n_logical_shards is None else n_logical_shards
    data = ScalableShardDataset(data, cfg.eos_token, n_logical_shards=nls)
    data = SamplingDataset(cfg.dataset_path, data, cfg.eos_token, datasets=[corpus], weights=[1.0])
    return data


def _iter_whole_docs(chunk_iter, delimiter):
    """Reassemble a chunk stream into whole-doc token lists (each ending in the eos delimiter)."""
    full = []
    for ch in chunk_iter:
        full.extend(ch)
        if len(ch) > 0 and ch[-1] == delimiter:
            yield full
            full = []


def _compute_corpus_length_cutoffs(cfg, tokenizer, corpora, num_tiers, max_docs=3000):
    """Per-corpus token-length tier cutoffs (the num_tiers-ile boundaries) from a one-time bounded sample drawn
    with the SAME tokenizer/handler as training. Forced to rank 0 / worldsize 1 so every DP rank computes
    identical cutoffs. Returns {corpus: [cut_1, ..., cut_{num_tiers-1}]} in token units."""
    import numpy as np

    pcts = [100.0 * k / num_tiers for k in range(1, num_tiers)]
    out = {}
    for c in corpora:
        # n_logical_shards=1 -> StreamingDocDataset walks docs in file order (sequential shard opens),
        # avoiding the random-logical-shard-per-doc COS parquet thrash that worldsize=1 otherwise triggers.
        src = _corpus_chunk_source(cfg, tokenizer, c, rank=0, worldsize=1, n_logical_shards=1)
        lens = []
        for full in _iter_whole_docs(iter(src), cfg.eos_token):
            lens.append(len(full))
            if len(lens) >= max_docs:
                break
        if len(lens) < max(8, num_tiers):
            out[c] = list(range(1, num_tiers))  # degenerate: never route all to one tier
        else:
            arr = np.asarray(lens, dtype=np.int64)
            out[c] = [int(x) for x in np.percentile(arr, pcts)]
        log_rank_0(
            logging.INFO,
            f"ZPD+LP tier cutoffs[{c}]: sampled {len(lens)} docs, cutoffs(tokens)={out[c]}",
        )
    return out


def _build_zpd_lp_tiered_probe_batches(cfg, tokenizer, corpora, cutoffs, num_tiers, micro_batch_size, probe_steps):
    """Per-(corpus, tier) cached probe batches [micro_batch_size, seq_len+1]: pull whole docs from a single-corpus
    stream, route each by its tier, and pack each tier's docs (hard-pack, eos already in place) into fixed-length
    sequences. Returned in the arm_names order [c::t0, c::t1, ...] the controller expects."""
    need = int(cfg.seq_len) + 1
    delimiter = cfg.eos_token
    target = probe_steps * micro_batch_size
    arm_batches_by_name = {}
    for c in corpora:
        cuts = [int(x) for x in cutoffs[c]]
        tier_seqs = [[] for _ in range(num_tiers)]
        tier_buf = [[] for _ in range(num_tiers)]
        gen = _iter_whole_docs(iter(_corpus_chunk_source(cfg, tokenizer, c)), delimiter)
        cap = target * num_tiers * 200 + 10000  # defensive: bound docs pulled if a tier is scarce
        pulled = 0
        while not all(len(tier_seqs[t]) >= target for t in range(num_tiers)) and pulled < cap:
            full = next(gen)
            pulled += 1
            t = min(bisect.bisect_left(cuts, len(full)), num_tiers - 1)
            tier_buf[t].extend(full)
            while len(tier_buf[t]) >= need:
                tier_seqs[t].append(tier_buf[t][:need])
                tier_buf[t] = tier_buf[t][need:]
        # Fill any short tier so every arm has probe_steps full batches (borrow nearest non-empty tier).
        for t in range(num_tiers):
            if len(tier_seqs[t]) < target:
                donors = sorted(
                    (tt for tt in range(num_tiers) if tier_seqs[tt]),
                    key=lambda tt: (abs(tt - t), tt),
                )
                pool = tier_seqs[t][:] or (tier_seqs[donors[0]][:] if donors else [])
                k = 0
                while len(tier_seqs[t]) < target and pool:
                    tier_seqs[t].append(pool[k % len(pool)])
                    k += 1
                log_rank_0(
                    logging.WARNING,
                    f"ZPD+LP tiered probe: arm '{c}::t{t}' short ({len(tier_seqs[t])}/{target} after pull={pulled}); "
                    f"padded by cycling available sequences.",
                )
        for t in range(num_tiers):
            name = f"{c}::t{t}"
            batches = [
                torch.tensor(tier_seqs[t][b * micro_batch_size : (b + 1) * micro_batch_size], dtype=torch.long)
                for b in range(probe_steps)
            ]
            arm_batches_by_name[name] = batches
            log_rank_0(
                logging.INFO,
                f"ZPD+LP tiered probe: cached {probe_steps} x {tuple(batches[0].shape)} batches for arm '{name}'",
            )
    arm_names = [f"{c}::t{t}" for c in corpora for t in range(num_tiers)]
    return [arm_batches_by_name[n] for n in arm_names]


_ROUTER_TOKEN_RE = None
_ROUTER_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have", "has",
        "had", "not", "but", "what", "all", "when", "can", "there", "use", "an", "each", "which",
        "she", "how", "their", "will", "other", "about", "out", "many", "then", "them", "these",
        "some", "her", "would", "make", "like", "him", "into", "time", "look", "two", "more",
        "write", "see", "number", "way", "could", "people", "than", "first", "been", "call", "who",
        "its", "now", "find", "long", "down", "day", "did", "get", "come", "made", "may", "part",
        "over", "new", "also", "after", "work", "know", "your", "just", "most", "very", "our", "you",
        "they", "his", "one", "only", "such", "where", "well", "should", "even", "much", "any",
        "through", "back", "years", "before", "must", "being", "same", "another", "between", "both",
        "under", "while", "those", "does", "still", "own", "here", "last", "might", "great", "since",
    }
)


def _extract_hashed_router_features(text: str, n_features: int = 32768, max_tokens: int = 160):
    """Bit-exact match of `FastHashedClusterRouter` unigram+bigram CRC32 feature extractor (~8 us/doc on CPU)."""
    import re
    import zlib
    import numpy as np

    global _ROUTER_TOKEN_RE
    if _ROUTER_TOKEN_RE is None:
        _ROUTER_TOKEN_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{1,24}|\d{1,4}")

    toks = [t.lower() for t in _ROUTER_TOKEN_RE.findall(text[:1400])[:max_tokens]]
    if not toks:
        return np.zeros((1,), dtype=np.int32), np.ones((1,), dtype=np.float32)

    mask = n_features - 1
    counts = {}
    prev_h = None
    for tok in toks:
        if tok in _ROUTER_STOPWORDS:
            continue
        h = zlib.crc32(tok.encode("utf-8")) & 0xFFFFFFFF
        b1 = h & mask
        counts[b1] = counts.get(b1, 0) + 1
        if prev_h is not None:
            b2 = ((prev_h * 16777619) ^ h) & mask
            counts[b2] = counts.get(b2, 0) + 1
        prev_h = h

    if not counts:
        h0 = zlib.crc32(toks[0].encode("utf-8")) & mask
        return np.asarray([h0], dtype=np.int32), np.ones((1,), dtype=np.float32)

    idxs = np.fromiter(counts.keys(), dtype=np.int32, count=len(counts))
    raw_c = np.fromiter(counts.values(), dtype=np.float32, count=len(counts))
    vals = 1.0 + np.log(raw_c)
    norm = float(np.linalg.norm(vals))
    if norm > 1e-8:
        vals /= norm
    return idxs, vals


def _build_fast_token_byte_table(tokenizer) -> Optional[List[bytes]]:
    """Build fork-safe pure-Python `token_id -> raw UTF-8 bytes` lookup table (~3 us/doc decode, 0 Rust locks)."""
    if tokenizer is None:
        return None
    if hasattr(tokenizer, "_cid_to_bytes") and hasattr(tokenizer, "_vocab_size"):
        v_sz = int(tokenizer._vocab_size)
        cid_map = tokenizer._cid_to_bytes
        return [cid_map.get(i, b"") for i in range(v_sz)]
    try:
        from ...tokenizers.compact4k import _extract_token_raw_bytes

        raw_table, _ = _extract_token_raw_bytes(tokenizer)
        return raw_table
    except Exception:
        return None


def _decode_doc_prefix_fast(
    doc: Sequence[int],
    token_byte_table: Optional[List[bytes]],
    tokenizer=None,
    delimiter: Optional[int] = None,
    max_tokens: int = 192,
) -> str:
    body = doc[:-1] if (delimiter is not None and len(doc) > 0 and doc[-1] == delimiter) else doc
    prefix_ids = body[:max_tokens]
    if token_byte_table is not None:
        t_len = len(token_byte_table)
        return b"".join(token_byte_table[int(i)] for i in prefix_ids if 0 <= int(i) < t_len).decode(
            "utf-8", errors="ignore"
        )
    if tokenizer is not None:
        return tokenizer.decode(list(prefix_ids), skip_special_tokens=True)
    return " ".join(str(int(i)) for i in prefix_ids)


def _route_doc_with_head(text: str, w, b, n_features: int) -> int:
    import numpy as np

    if b.shape[0] <= 1:
        return 0
    f_i, f_v = _extract_hashed_router_features(text, n_features=n_features)
    logits = (f_v @ w[f_i]) + b
    return int(np.argmax(logits))


def _dedup_corpus_names(corpora: Sequence[str]) -> List[str]:
    raw = [os.path.basename(str(c).rstrip("/")) or f"corpus{i}" for i, c in enumerate(corpora)]
    seen = {}
    out = []
    for name in raw:
        cnt = seen.get(name, 0)
        seen[name] = cnt + 1
        out.append(name if cnt == 0 else f"{name}_{cnt}")
    return out


def _load_cos_cluster_index(index_dir: str, corpora: Sequence[str], corpus_priors: Sequence[float]):
    """Load `cluster64_router_and_centroids.npz` + optional `cluster64_proxy_meta.json` for COS `strata`."""
    import json
    import numpy as np
    from .megatron.zpd_lp_dataset import infer_macro_task_group

    npz_path = os.path.join(index_dir, "cluster64_router_and_centroids.npz")
    if not os.path.exists(npz_path):
        raise FileNotFoundError(
            f"Missing semantic cluster router archive '{npz_path}'. "
            "Build it first via `experiments/auto-curriculum/scripts/build_64cluster_index.py`."
        )

    arrs = np.load(npz_path, allow_pickle=False)
    if "w_nemo" in arrs and "group_names" not in arrs:
        heads_map = {
            "nemotron_c64": (np.ascontiguousarray(arrs["w_nemo"], dtype=np.float32), np.ascontiguousarray(arrs["b_nemo"], dtype=np.float32)),
            "mathcode_c64": (np.ascontiguousarray(arrs["w_mc"], dtype=np.float32), np.ascontiguousarray(arrs["b_mc"], dtype=np.float32)),
        }
        n_features = int(arrs["w_nemo"].shape[0])
    else:
        n_features = int(arrs["n_features"][0])
        g_names = [str(x) for x in arrs["group_names"].tolist()]
        heads_map = {
            g: (np.ascontiguousarray(arrs[f"w_{i}"], dtype=np.float32), np.ascontiguousarray(arrs[f"b_{i}"], dtype=np.float32))
            for i, g in enumerate(g_names)
        }

    meta_path = os.path.join(index_dir, "cluster64_proxy_meta.json")
    meta_by_shard = {}
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            raw_meta = json.load(f)
        for row in raw_meta.get("clusters", []):
            meta_by_shard.setdefault(str(row["shard_name"]), []).append(row)
        for s_k in meta_by_shard:
            meta_by_shard[s_k].sort(key=lambda r: int(r["local_cluster_id"]))

    deduped = _dedup_corpus_names(corpora)
    default_head_key = next(iter(heads_map.keys()))

    router_heads = []
    arm_names_by_corpus = []
    arm_names = []
    base_priors = []
    quality_mults = []
    ref_npb_list = []
    macro_groups = []

    for c_raw, c_dedup, c_prior in zip(corpora, deduped, corpus_priors):
        c_base = os.path.basename(str(c_raw).rstrip("/"))
        head_key = None
        for cand in (c_dedup, str(c_raw), c_base):
            if cand in heads_map:
                head_key = cand
                break
        if head_key is None:
            # Heuristic fallback for 2-group (`nemotron_c64` / `mathcode_c64`) archives
            low_c = c_base.lower()
            if "mathcode_c64" in heads_map and any(t in low_c for t in ("math", "code", "stack")):
                head_key = "mathcode_c64"
            else:
                head_key = default_head_key

        w_mat, b_vec = heads_map[head_key]
        k_c = int(b_vec.shape[0])
        router_heads.append((w_mat, b_vec))

        s_rows = None
        for cand in (c_dedup, str(c_raw), c_base, head_key):
            if cand in meta_by_shard and len(meta_by_shard[cand]) == k_c:
                s_rows = meta_by_shard[cand]
                break

        if s_rows is not None:
            shares = [max(1.0e-6, float(r.get("within_shard_token_share", 1.0 / k_c))) for r in s_rows]
            sh_sum = sum(shares) or 1.0
            shares = [s / sh_sum for s in shares]
            c_arms = []
            for k_i, r in enumerate(s_rows):
                a_name = f"{c_dedup}::{r['arm_name'].split(':')[-1]}" if ":" in str(r.get("arm_name", "")) else f"{c_dedup}::c{k_i:02d}"
                c_arms.append(a_name)
                arm_names.append(a_name)
                base_priors.append(float(c_prior) * shares[k_i])
                quality_mults.append(float(r.get("quality_mult", 1.0)))
                ref_val = r.get("ref_nats_per_byte")
                ref_npb_list.append(None if ref_val is None else float(ref_val))
                m_grp = infer_macro_task_group(str(r.get("macro_group") or c_dedup))
                macro_groups.append(m_grp)
            arm_names_by_corpus.append(c_arms)
        else:
            c_arms = [f"{c_dedup}::c{k_i:02d}" for k_i in range(k_c)]
            arm_names_by_corpus.append(c_arms)
            m_grp = infer_macro_task_group(c_dedup)
            for a_name in c_arms:
                arm_names.append(a_name)
                base_priors.append(float(c_prior) / max(1, k_c))
                quality_mults.append(1.0)
                ref_npb_list.append(None)
                macro_groups.append(m_grp)

    p_sum = sum(base_priors) or 1.0
    base_priors = [p / p_sum for p in base_priors]
    return (
        router_heads,
        n_features,
        arm_names_by_corpus,
        arm_names,
        base_priors,
        quality_mults,
        ref_npb_list,
        macro_groups,
    )


class SemanticClusterSamplingDataset(_WrapperDataset):
    """Read-time semantic-cluster deficit sampler over COS / Parquet / Arrow `strata` streams.

    Supports heterogeneous cluster counts `K_c` per corpus (e.g., `[24, 24, 8, 8]` = 64 semantic arms),
    fork-safe ~5 us/doc CPU hashed n-gram routing (`0` PVC shard files, `0` GPU proxy contention),
    bounded per-cluster lookahead buffers (`LME_TIER_BUFFER_CAP`), and live OS shared-memory `weights_shm`.
    """

    def __init__(
        self,
        datapath: str,
        dataset,
        delimiter_token: Any,
        corpus_names: Sequence[str],
        router_heads: Sequence[ tuple ],
        n_features: int,
        weights: Sequence[float],
        token_byte_table: Optional[List[bytes]] = None,
        tokenizer=None,
        weights_shm=None,
        max_lookahead: Optional[int] = None,
        buffer_cap: int = 256,
    ):
        super().__init__(dataset)
        self.datapath = datapath
        self.delimiter = delimiter_token
        self.corpus_names = list(corpus_names)
        self.router_heads = list(router_heads)
        self.n_features = int(n_features)
        self.clusters_per_corpus = [int(b.shape[0]) for _, b in self.router_heads]
        self.arm_offsets = [0]
        for k_c in self.clusters_per_corpus:
            self.arm_offsets.append(self.arm_offsets[-1] + k_c)
        self.num_arms = self.arm_offsets[-1]

        _s = float(sum(weights)) or 1.0
        self.weights = [float(w) / _s for w in weights]
        assert len(self.weights) == self.num_arms, f"weights {len(self.weights)} != arms {self.num_arms}"
        self.weights_shm = weights_shm
        if self.weights_shm is not None:
            assert len(self.weights_shm) == self.num_arms, (
                f"weights_shm length {len(self.weights_shm)} must match number of arms {self.num_arms}"
            )

        self.token_byte_table = token_byte_table
        self.tokenizer = tokenizer if token_byte_table is None else None
        self.tokens_seen = [0] * self.num_arms
        max_k = max(self.clusters_per_corpus) if self.clusters_per_corpus else 1
        self.max_lookahead = int(max_lookahead) if max_lookahead is not None else max(64, 4 * max_k)
        self.buffer_cap = max(4, int(buffer_cap))
        self._dropped = 0
        self._starve_fallback = 0
        self.corpus_data = []
        self.state_params = ["tokens_seen"]

    def _live_weights(self):
        if self.weights_shm is not None:
            return self.weights_shm.tolist()
        return self.weights

    def setup(self):
        if not self.is_setup:
            _StatefulDataset.setup(self)
            self.corpus_data = []
            for i, c in enumerate(self.corpus_names):
                self.corpus_data.append(deepcopy(self.dataset))
                self.corpus_data[-1].datapath = os.path.join(self.datapath, c)
                self.corpus_data[-1].rank = self.rank
                self.corpus_data[-1].worldsize = self.worldsize
                self.corpus_data[-1].local_worldsize = self.local_worldsize
                log_rank_0(
                    logging.INFO,
                    f"Worker {self.rank} assembled semantic-cluster corpus base for {c} "
                    f"({self.clusters_per_corpus[i]} clusters), {i+1} of {len(self.corpus_names)}",
                )
            [d.setup() for d in self.corpus_data]

    def _arm_to_corpus_and_cluster(self, arm_idx: int):
        c_idx = bisect.bisect_right(self.arm_offsets, arm_idx) - 1
        c_idx = max(0, min(c_idx, len(self.corpus_names) - 1))
        return c_idx, arm_idx - self.arm_offsets[c_idx]

    def _cluster_of(self, c_idx: int, doc: Sequence[int]) -> int:
        w_mat, b_vec = self.router_heads[c_idx]
        if b_vec.shape[0] <= 1:
            return 0
        txt = _decode_doc_prefix_fast(
            doc, self.token_byte_table, tokenizer=self.tokenizer, delimiter=self.delimiter, max_tokens=192
        )
        return _route_doc_with_head(txt, w_mat, b_vec, self.n_features)

    def __iter__(self):
        self.setup()
        iters = [iter(d) for d in self.corpus_data]
        delimiter = self.delimiter
        buffers = [[[] for _ in range(k_c)] for k_c in self.clusters_per_corpus]

        def pull_doc(c_idx):
            full = []
            while True:
                ch = next(iters[c_idx])
                full.extend(ch)
                if len(ch) > 0 and ch[-1] == delimiter:
                    return full

        while True:
            weights = self._live_weights()
            denom = sum(self.tokens_seen) + 1e-9
            offs = [weights[a] - self.tokens_seen[a] / denom for a in range(self.num_arms)]
            a = max((diff, i) for i, diff in enumerate(offs))[1]
            c, k = self._arm_to_corpus_and_cluster(a)
            k_c = self.clusters_per_corpus[c]

            pulls = 0
            lookahead_c = max(32, min(self.max_lookahead, 4 * k_c))
            while len(buffers[c][k]) == 0 and pulls < lookahead_c:
                doc = pull_doc(c)
                kk = self._cluster_of(c, doc)
                if len(buffers[c][kk]) < self.buffer_cap:
                    buffers[c][kk].append(doc)
                else:
                    self._dropped += 1
                    if self._dropped % 100000 == 1:
                        log_rank_0(
                            logging.INFO,
                            f"ZPD+LP semantic: buffer_cap={self.buffer_cap} hit; dropped #{self._dropped} "
                            f"(corpus_idx={c} cluster={kk}) -- bounds memory, doc re-drawn later",
                        )
                pulls += 1

            if len(buffers[c][k]) == 0:
                cand = [kk for kk in range(k_c) if buffers[c][kk]]
                if not cand:
                    doc = pull_doc(c)
                    kk = self._cluster_of(c, doc)
                    buffers[c][kk].append(doc)
                    cand = [kk]
                k = max(cand, key=lambda kk: (len(buffers[c][kk]), -abs(kk - k)))
                a = self.arm_offsets[c] + k
                self._starve_fallback += 1
                if self._starve_fallback % 1000 == 1:
                    log_rank_0(
                        logging.INFO,
                        f"ZPD+LP semantic: starvation fallback #{self._starve_fallback} "
                        f"(corpus_idx={c} served cluster={k})",
                    )

            doc = buffers[c][k].pop(0)
            self.tokens_seen[a] += len(doc)
            yield doc

    def state_dict(self):
        self.setup()
        out = {self.statename("semantic_corpus_states"): [d.state_dict() for d in self.corpus_data]}
        out.update(_StatefulDataset.state_dict(self))
        return out

    def load_state_dict(self, state_dicts, sharded_input=False):
        self.setup()
        sharded_dicts = _StatefulDataset.load_state_dict(self, state_dicts, sharded_input)
        for i, subdata in enumerate(self.corpus_data):
            subdata.load_worldsize = self.load_worldsize
            subdata.load_state_dict(
                [sd[self.statename("semantic_corpus_states")][i] for sd in sharded_dicts],
                True,
            )
        return sharded_dicts


def build_semantic_experimental_data_loader(
    cfg,
    tokenizer: TOKENIZER_TYPE,
    router_heads,
    n_features: int,
    arm_weights: Sequence[float],
    weights_shm=None,
    token_byte_table: Optional[List[bytes]] = None,
):
    """Build COS/Parquet/Arrow `strata` training DataLoader routed by `SemanticClusterSamplingDataset`."""
    datasets, _ = parse_data_args(cfg.datasets, cfg.weights)

    def causal_lm(data_seq, prompt_len=0):
        return torch.LongTensor(data_seq)

    droplist = [int(x.strip()) for x in cfg.drop_tokens.split(",") if len(x.strip()) > 0]
    droplist = droplist + [cfg.bos_token, cfg.eos_token]
    filehandler = _build_filehandler(cfg, tokenizer)
    if token_byte_table is None:
        token_byte_table = _build_fast_token_byte_table(tokenizer)

    data = StreamingDocDataset(
        cfg.dataset_path,
        ProcessGroupManager.get_data_parallel_rank(),
        ProcessGroupManager.get_data_parallel_world_size(),
        filehandler,
        cfg.eos_token,
        bos_token=None if cfg.bos_token == -1 else cfg.bos_token,
        strip_tokens=set(droplist),
        min_length=3,
        seed=42,
    )
    data = ScalableShardDataset(
        data,
        cfg.eos_token,
        n_logical_shards=cfg.logical_shards,
    )
    data = SemanticClusterSamplingDataset(
        cfg.dataset_path,
        data,
        cfg.eos_token,
        corpus_names=datasets,
        router_heads=router_heads,
        n_features=n_features,
        weights=arm_weights,
        token_byte_table=token_byte_table,
        tokenizer=tokenizer,
        weights_shm=weights_shm,
        buffer_cap=int(os.environ.get("LME_TIER_BUFFER_CAP", "256")),
    )
    data = BufferDataset(
        data,
        cfg.seq_len + 1,
        pack_hard=True,
    )
    _preload = int(os.environ.get("LME_PRELOAD_BUFFER", "10000"))
    data = PreloadBufferDataset(data, _preload)
    data = PreprocessDataset(data, causal_lm)
    if cfg.enable_checkpoint and not cfg.checkpoint_model_weights_only:
        data = CheckpointDataset(
            data,
            cfg.checkpoint_folder,
            cfg.checkpoint_interval,
            cfg.batch_size * cfg.gradient_accumulation_steps / max(1, cfg.num_workers),
        )
    return iter(torch.utils.data.DataLoader(data, num_workers=cfg.num_workers, batch_size=cfg.batch_size))


def _build_zpd_lp_semantic_probe_batches(
    cfg,
    tokenizer,
    corpora: Sequence[str],
    router_heads,
    n_features: int,
    arm_names_by_corpus: Sequence[Sequence[str]],
    micro_batch_size: int,
    probe_steps: int,
    token_byte_table: Optional[List[bytes]] = None,
):
    """Cache `probe_steps` probe batches `[micro_batch_size, seq_len+1]` per semantic cluster arm on COS `strata`."""
    need = int(cfg.seq_len) + 1
    delimiter = cfg.eos_token
    target = probe_steps * micro_batch_size
    if token_byte_table is None:
        token_byte_table = _build_fast_token_byte_table(tokenizer)

    probe_batches_per_arm = []
    for c_idx, c in enumerate(corpora):
        w_mat, b_vec = router_heads[c_idx]
        k_c = int(b_vec.shape[0])
        c_arm_names = arm_names_by_corpus[c_idx]
        cluster_seqs = [[] for _ in range(k_c)]
        cluster_buf = [[] for _ in range(k_c)]
        # Use n_logical_shards=1 during initial probe caching to read COS parquet files sequentially
        gen = _iter_whole_docs(iter(_corpus_chunk_source(cfg, tokenizer, c, rank=0, worldsize=1, n_logical_shards=1)), delimiter)
        cap = max(256, target * k_c * 40)
        pulled = 0
        while not all(len(cluster_seqs[k]) >= target for k in range(k_c)) and pulled < cap:
            full = next(gen)
            pulled += 1
            txt = _decode_doc_prefix_fast(
                full, token_byte_table, tokenizer=tokenizer, delimiter=delimiter, max_tokens=192
            )
            kk = _route_doc_with_head(txt, w_mat, b_vec, n_features)
            cluster_buf[kk].extend(full)
            while len(cluster_buf[kk]) >= need:
                cluster_seqs[kk].append(cluster_buf[kk][:need])
                cluster_buf[kk] = cluster_buf[kk][need:]

        # Flush any partial tail buffers that still help scarce clusters before borrowing from donors
        for k in range(k_c):
            if len(cluster_seqs[k]) == 0 and len(cluster_buf[k]) > 0:
                reps = int(math.ceil(need / len(cluster_buf[k])))
                cluster_seqs[k].append((cluster_buf[k] * reps)[:need])

        for k in range(k_c):
            if len(cluster_seqs[k]) < target:
                donors = sorted(
                    (kk for kk in range(k_c) if cluster_seqs[kk]),
                    key=lambda kk: (-len(cluster_seqs[kk]), abs(kk - k)),
                )
                pool = cluster_seqs[k][:] or (cluster_seqs[donors[0]][:] if donors else [])
                idx_p = 0
                while len(cluster_seqs[k]) < target and pool:
                    cluster_seqs[k].append(pool[idx_p % len(pool)])
                    idx_p += 1
            batches = [
                torch.tensor(cluster_seqs[k][b * micro_batch_size : (b + 1) * micro_batch_size], dtype=torch.long)
                for b in range(probe_steps)
            ]
            probe_batches_per_arm.append(batches)
            log_rank_0(
                logging.INFO,
                f"ZPD+LP semantic probe: cached {probe_steps} x {tuple(batches[0].shape)} batches for arm '{c_arm_names[k]}'",
            )
    return probe_batches_per_arm


def get_zpd_lp_ibm_dataloaders(args, tokenizer, zpd_lp_state=None):
    """ZPD+LP auto-curriculum over the COS / on-the-fly-tokenization stream (FSDPDataset / IBMDataset).

    Supports three modes via `args.zpd_lp_args`:
      1. `cluster_index_dir != None`: Read-time 64-cluster semantic routing (`SemanticClusterSamplingDataset`)
         + optional within-shard `quality_mult` + static `ref_nats_per_byte` excess-NLL floors (`0` PVC shards, `0` GPU proxy).
      2. `num_tiers_per_shard > 1`: Read-time per-doc length-tiering (`TieredSamplingDataset`, `corpus::t0..tK`).
      3. `num_tiers_per_shard == 1`: Per-subdataset dynamic sampling (`SamplingDataset`).
    All three modes support `enable_task_crosstalk: true` and checkpoint state resume.
    """
    from .megatron.zpd_lp_dataset import SoftenedZPDLPScheduler, ZPDLPController

    assert len(args.datasets) == 1
    cfg = train_config(args.datasets[0].class_args)
    cfg.set("batch_size", args.training_parameters.micro_batch_size)
    cfg.set("seq_len", cfg.sequence_length)
    cfg.set("checkpoint_interval", args.save_args.save_interval)
    cfg.set("gradient_accumulation_steps", args.training_parameters.gradient_accumulation_steps)

    zpd_cfg = deepcopy(args.zpd_lp_args)
    micro_batch_size = int(args.training_parameters.micro_batch_size)
    sequence_length = int(cfg.sequence_length)
    probe_steps = int(zpd_cfg.probe_steps)

    datasets, weights = parse_data_args(cfg.datasets, cfg.weights)
    assert datasets is not None and len(datasets) >= 1, "ZPD+LP IBM path requires explicit datasets in class_args"
    if weights is None:
        weights = [1.0] * len(datasets)
    assert len(weights) == len(datasets), f"weights ({len(weights)}) must match datasets ({len(datasets)})"
    num_tiers = int(zpd_cfg.num_tiers_per_shard)
    corpora = list(datasets)
    _w_sum = float(sum(weights))
    corpus_priors = [float(w) / _w_sum for w in weights]

    if zpd_cfg.cluster_index_dir:
        token_byte_table = _build_fast_token_byte_table(tokenizer)
        (
            router_heads,
            n_features,
            arm_names_by_corpus,
            arm_names,
            base_priors,
            quality_mults,
            ref_npb_list,
            auto_macro_groups,
        ) = _load_cos_cluster_index(zpd_cfg.cluster_index_dir, corpora, corpus_priors)

        # Apply within-corpus RHO-1/Mindermann quality_mult while preserving each corpus's initial macro budget
        if zpd_cfg.apply_cluster_quality_mult and any(abs(q - 1.0) > 1e-6 for q in quality_mults):
            tilted = []
            offset = 0
            for c_idx, c_arms in enumerate(arm_names_by_corpus):
                k_c = len(c_arms)
                sub_q = [base_priors[offset + k] * quality_mults[offset + k] for k in range(k_c)]
                sub_s = sum(sub_q) or 1.0
                c_p = corpus_priors[c_idx]
                tilted.extend([c_p * (v / sub_s) for v in sub_q])
                offset += k_c
            t_sum = sum(tilted) or 1.0
            base_priors = [v / t_sum for v in tilted]

        if zpd_cfg.macro_groups is None:
            zpd_cfg.macro_groups = auto_macro_groups

        num_arms = len(arm_names)
        log_rank_0(
            logging.INFO,
            f"> building ZPD+LP semantic-cluster COS curriculum ({num_arms} arms from {zpd_cfg.cluster_index_dir})",
        )
        weights_shm = torch.tensor(base_priors, dtype=torch.float64).share_memory_()
        train_dataloader = build_semantic_experimental_data_loader(
            cfg,
            tokenizer,
            router_heads=router_heads,
            n_features=n_features,
            arm_weights=base_priors,
            weights_shm=weights_shm,
            token_byte_table=token_byte_table,
        )
        probe_batches_per_arm = _build_zpd_lp_semantic_probe_batches(
            cfg,
            tokenizer,
            corpora=corpora,
            router_heads=router_heads,
            n_features=n_features,
            arm_names_by_corpus=arm_names_by_corpus,
            micro_batch_size=micro_batch_size,
            probe_steps=probe_steps,
            token_byte_table=token_byte_table,
        )

        # Auto-wire cached `nats/byte` reference floors into exact token-space `arm_ref_losses` (`excess_nll`)
        if (
            zpd_cfg.use_cluster_ref_floors
            and zpd_cfg.arm_ref_losses is None
            and all(r is not None for r in ref_npb_list)
        ):
            arm_ref_losses = []
            for a_idx, arm_batches in enumerate(probe_batches_per_arm):
                if token_byte_table is not None:
                    t_len = len(token_byte_table)
                    tot_b = 0
                    tot_t = 0
                    for tb in arm_batches:
                        tgt = tb[:, 1:].reshape(-1).tolist()
                        tot_t += len(tgt)
                        tot_b += sum(len(token_byte_table[i]) for i in tgt if 0 <= i < t_len)
                    bpt = max(1.0, float(tot_b) / float(max(1, tot_t)))
                else:
                    bpt = 4.0
                arm_ref_losses.append(float(ref_npb_list[a_idx]) * bpt)
            zpd_cfg.arm_ref_losses = arm_ref_losses
            zpd_cfg.zpd_mode = "excess_nll"
            log_rank_0(
                logging.INFO,
                f"> ZPD+LP semantic-cluster COS: activated excess_nll with {len(arm_ref_losses)} cached proxy floors",
            )
    elif num_tiers <= 1:
        # ---- arms = sub-datasets (default COS path; unchanged) ----
        arm_names = list(corpora)
        base_priors = list(corpus_priors)
        num_arms = len(arm_names)
        log_rank_0(
            logging.INFO,
            f"> building ZPD+LP curriculum ({num_arms} arms = sub-datasets): "
            + ", ".join(f"{n}={p:.4f}" for n, p in zip(arm_names, base_priors)),
        )
        # Shared-memory live weights, created BEFORE the DataLoader forks its workers so all readers + the
        # controller share one buffer. SamplingDataset reads it each doc-selection; the controller writes it each probe.
        weights_shm = torch.tensor(base_priors, dtype=torch.float64).share_memory_()
        # Training loader with the shm weights threaded into SamplingDataset.
        train_dataloader = build_experimental_data_loader(cfg, tokenizer, weights_shm=weights_shm)
        # Per-arm cached probe batches ([micro_batch_size, seq_len+1]), drawn once per DP rank (TP=1 => every rank
        # is tp-first; the controller all-reduces per-arm stats across the DP group).
        probe_batches_per_arm = _build_zpd_lp_probe_batches(cfg, tokenizer, arm_names, micro_batch_size, probe_steps)
    else:
        # ---- arms = corpus x length-tier (option B: read-time tiering) ----
        cutoffs = _compute_corpus_length_cutoffs(cfg, tokenizer, corpora, num_tiers)
        arm_names = [f"{c}::t{t}" for c in corpora for t in range(num_tiers)]
        base_priors = []
        for cp in corpus_priors:
            base_priors.extend([cp / num_tiers] * num_tiers)
        _bp = float(sum(base_priors))
        base_priors = [p / _bp for p in base_priors]
        num_arms = len(arm_names)
        log_rank_0(
            logging.INFO,
            f"> building ZPD+LP curriculum ({num_arms} arms = corpus x tier, num_tiers={num_tiers}): "
            + ", ".join(f"{n}={p:.4f}" for n, p in zip(arm_names, base_priors)),
        )
        for c in corpora:
            log_rank_0(logging.INFO, f">   tier cutoffs[{c}] (tokens) = {cutoffs[c]}")
        weights_shm = torch.tensor(base_priors, dtype=torch.float64).share_memory_()
        train_dataloader = build_tiered_experimental_data_loader(
            cfg, tokenizer, cutoffs, num_tiers, weights_shm=weights_shm
        )
        probe_batches_per_arm = _build_zpd_lp_tiered_probe_batches(
            cfg, tokenizer, corpora, cutoffs, num_tiers, micro_batch_size, probe_steps
        )

    scheduler = SoftenedZPDLPScheduler(arm_names=arm_names, base_priors=base_priors, cfg=zpd_cfg)
    controller = ZPDLPController(
        scheduler=scheduler,
        weights_shm=weights_shm,
        probe_batches_per_arm=probe_batches_per_arm,
        micro_batch_size=micro_batch_size,
        sequence_length=sequence_length,
    )
    if zpd_lp_state is not None:
        controller.load_state_dict(zpd_lp_state)  # restores scheduler EMAs/weights + re-syncs shm
    ZPDLPController.set_active(controller)

    # train.py also looks for the controller as an attribute on the train iterator; attach it best-effort.
    try:
        train_dataloader.zpd_lp_controller = controller
    except Exception:
        pass

    return train_dataloader, [], []
