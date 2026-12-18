"""Lazy reader for remote OME-Zarr volumes stored as a single ``.ozx`` file.

An ``.ozx`` file is a ZIP archive (uncompressed) of an OME-Zarr v0.5 hierarchy
(https://github.com/ome/ngff/blob/main/rfc/9/index.md). Everything here is read
with HTTP range requests: the ZIP central directory once, then for every chunk
the index of its shard (once per shard) and the chunk bytes. Nothing else of the
file is downloaded.

Only depends on numpy and numcodecs, so that it also runs in a JupyterLite
kernel (xeus-python from emscripten-forge), where HTTP goes through synchronous
XMLHttpRequests.
"""

import asyncio
import http.client
import json
import struct
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import numpy as np

IN_BROWSER = sys.platform == "emscripten"


# ------------------------------------------------------------------ HTTP
class RangeReader:
    """Read byte ranges of a remote file over HTTP."""

    def __init__(self, url):
        self.url = url
        parts = urllib.parse.urlsplit(url)
        self._https = parts.scheme == "https"
        self._host = parts.netloc
        self._path = parts.path + ("?" + parts.query if parts.query else "")
        self._local = threading.local()
        self._lock = threading.Lock()
        #: number of requests and bytes downloaded so far
        self.requests = 0
        self.bytes = 0

    def read(self, start, size):
        """``size`` bytes from offset ``start``."""
        return self._get(f"bytes={start}-{start + size - 1}")

    def read_tail(self, size):
        """The last ``size`` bytes (no need to know the file size)."""
        return self._get(f"bytes=-{size}")

    def _get(self, byte_range):
        data = self._get_browser(byte_range) if IN_BROWSER else self._get_http(byte_range)
        with self._lock:
            self.requests += 1
            self.bytes += len(data)
        return data

    def _get_http(self, byte_range):
        error = None
        for attempt in range(4):
            conn = getattr(self._local, "conn", None)
            if conn is None:
                cls = http.client.HTTPSConnection if self._https else http.client.HTTPConnection
                conn = self._local.conn = cls(self._host, timeout=10)
            try:
                conn.request("GET", self._path, headers={"Range": byte_range})
                resp = conn.getresponse()
                data = resp.read()
                if resp.status in (200, 206):
                    return data
                error = OSError(f"HTTP {resp.status} for {self.url} ({byte_range})")
                if resp.status < 500:
                    break
            except (http.client.HTTPException, OSError) as e:
                error = e
            # broken keep-alive connection, server error: retry with a new one
            conn.close()
            self._local.conn = None
            time.sleep(0.2 * attempt)
        raise error

    def _get_browser(self, byte_range):
        import pyjs

        xhr = pyjs.js.XMLHttpRequest.new()
        # synchronous requests are allowed in workers, where the kernel runs
        xhr.open("GET", self.url, False)
        xhr.setRequestHeader("Range", byte_range)
        xhr.responseType = "arraybuffer"
        xhr.send()
        if int(xhr.status) not in (200, 206):
            raise OSError(f"HTTP {xhr.status} for {self.url} ({byte_range})")
        return pyjs.to_py(pyjs.js.Uint8Array.new(xhr.response)).tobytes()


# ------------------------------------------------------------------- ZIP
class RemoteZip:
    """Index of an uncompressed ZIP archive, from its central directory."""

    def __init__(self, reader):
        self.reader = reader
        tail = reader.read_tail(65536 + 22)
        i = tail.rfind(b"PK\x05\x06")
        if i < 0:
            raise ValueError("Not a ZIP file (no end of central directory)")
        cd_size, cd_offset = struct.unpack("<II", tail[i + 12 : i + 20])
        j = tail.rfind(b"PK\x06\x06", 0, i)  # ZIP64 end of central directory
        if j >= 0:
            cd_size, cd_offset = struct.unpack("<QQ", tail[j + 40 : j + 56])
        # the ZIP64 records and the end of central directory follow the directory
        self.size = cd_offset + cd_size + len(tail) - (j if j >= 0 else i)
        cd = reader.read(cd_offset, cd_size)

        entries = []
        p = 0
        while cd[p : p + 4] == b"PK\x01\x02":
            flags, method = struct.unpack("<HH", cd[p + 8 : p + 12])
            csize, usize = struct.unpack("<II", cd[p + 20 : p + 28])
            name_len, extra_len, comment_len = struct.unpack("<HHH", cd[p + 28 : p + 34])
            (offset,) = struct.unpack("<I", cd[p + 42 : p + 46])
            name = cd[p + 46 : p + 46 + name_len].decode()
            extra = cd[p + 46 + name_len : p + 46 + name_len + extra_len]
            q = 0
            while q + 4 <= len(extra):
                tag, n = struct.unpack("<HH", extra[q : q + 4])
                if tag == 1:  # ZIP64 sizes and offset, only those that overflowed
                    values = iter(struct.unpack(f"<{n // 8}Q", extra[q + 4 : q + 4 + n]))
                    if usize == 0xFFFFFFFF:
                        usize = next(values)
                    if csize == 0xFFFFFFFF:
                        csize = next(values)
                    if offset == 0xFFFFFFFF:
                        offset = next(values)
                q += 4 + n
            if method != 0:
                raise ValueError(f"{name} is compressed, only stored entries are supported")
            entries.append([name, offset, csize, flags])
            p += 46 + name_len + extra_len + comment_len

        # the data of an entry ends where the next local header starts, which
        # saves reading every local header (unless there is a data descriptor)
        entries.sort(key=lambda e: e[1])
        self._entries = {}
        for k, (name, offset, size, flags) in enumerate(entries):
            end = entries[k + 1][1] if k + 1 < len(entries) else cd_offset
            start = None if flags & 8 else end - size
            self._entries[name] = [offset, size, start]

    def __contains__(self, name):
        return name in self._entries

    def names(self):
        return list(self._entries)

    def span(self, name):
        """``(start, size)`` of the entry's bytes in the archive."""
        entry = self._entries[name]
        if entry[2] is None:
            header = self.reader.read(entry[0], 30)
            name_len, extra_len = struct.unpack("<HH", header[26:30])
            entry[2] = entry[0] + 30 + name_len + extra_len
        return entry[2], entry[1]

    def read(self, name, offset=0, size=None):
        start, total = self.span(name)
        if size is None:
            size = total - offset
        return self.reader.read(start + offset, size)


# ------------------------------------------------------------------ Zarr
def _codec(spec):
    import numcodecs

    name, cfg = spec["name"], spec.get("configuration", {})
    if name == "zstd":
        return numcodecs.Zstd(level=cfg.get("level", 0))
    if name == "gzip":
        return numcodecs.GZip(level=cfg.get("level", 1))
    if name == "blosc":
        return numcodecs.Blosc()
    raise NotImplementedError(f"Zarr codec {name!r}")


class ShardedArray:
    """A Zarr v3 array with sharding, read chunk by chunk."""

    def __init__(self, archive, path):
        self.archive = archive
        self.path = path
        meta = json.loads(archive.read(f"{path}/zarr.json"))
        self.shape = tuple(meta["shape"])
        self.dtype = np.dtype(meta["data_type"])
        self.fill_value = meta.get("fill_value", 0)
        self.shard_shape = tuple(meta["chunk_grid"]["configuration"]["chunk_shape"])
        sharding = meta["codecs"][0]
        if sharding["name"] != "sharding_indexed":
            raise NotImplementedError("Only sharded Zarr v3 arrays are supported")
        cfg = sharding["configuration"]
        self.chunk_shape = tuple(cfg["chunk_shape"])
        if cfg.get("index_location", "end") != "end":
            raise NotImplementedError("Only shard indexes at the end are supported")
        self._codecs = [_codec(c) for c in cfg["codecs"] if c["name"] not in ("bytes", "crc32c")]
        self._per_shard = tuple(s // c for s, c in zip(self.shard_shape, self.chunk_shape))
        n = int(np.prod(self._per_shard))
        has_crc = any(c["name"] == "crc32c" for c in cfg["index_codecs"])
        self._index_size = 16 * n + (4 if has_crc else 0)
        sep = meta["chunk_key_encoding"].get("configuration", {}).get("separator", "/")
        self._key = lambda s: f"{path}/c{sep}" + sep.join(map(str, s))
        self._indexes = {}
        #: number of chunks along each axis
        self.chunks = tuple(-(-s // c) for s, c in zip(self.shape, self.chunk_shape))

    def _shard_index(self, shard):
        index = self._indexes.get(shard)
        if index is None:
            key = self._key(shard)
            if key not in self.archive:
                index = np.full(self._per_shard + (2,), np.iinfo(np.uint64).max, np.uint64)
            else:
                _, size = self.archive.span(key)
                raw = self.archive.read(key, size - self._index_size, self._index_size)
                index = np.frombuffer(raw[: 16 * int(np.prod(self._per_shard))], "<u8")
                index = index.reshape(self._per_shard + (2,))
            self._indexes[shard] = index
        return index

    def chunk_nbytes(self, chunk):
        """Compressed size of a chunk, 0 if it is empty (only fill values)."""
        shard = tuple(c // n for c, n in zip(chunk, self._per_shard))
        inner = tuple(c % n for c, n in zip(chunk, self._per_shard))
        offset, nbytes = self._shard_index(shard)[inner]
        return 0 if offset == np.iinfo(np.uint64).max else int(nbytes)

    def read_chunk(self, chunk):
        """A full chunk (edge chunks are padded), or None if it is empty."""
        shard = tuple(c // n for c, n in zip(chunk, self._per_shard))
        inner = tuple(c % n for c, n in zip(chunk, self._per_shard))
        offset, nbytes = self._shard_index(shard)[inner]
        if offset == np.iinfo(np.uint64).max:
            return None
        data = self.archive.read(self._key(shard), int(offset), int(nbytes))
        for codec in reversed(self._codecs):
            data = codec.decode(data)
        return np.frombuffer(data, self.dtype).reshape(self.chunk_shape)


class OMEZarr:
    """A remote multiscale OME-Zarr image in a single ``.ozx`` file."""

    def __init__(self, url):
        self.reader = RangeReader(url)
        self.archive = RemoteZip(self.reader)
        root = json.loads(self.archive.read("zarr.json"))
        attrs = root["attributes"]
        ome = attrs.get("ome", attrs)
        multiscale = ome["multiscales"][0]
        self.name = multiscale.get("name", "")
        self.axes = [a["name"] for a in multiscale["axes"]]
        #: one array per resolution level, the finest first
        self.levels = [ShardedArray(self.archive, d["path"]) for d in multiscale["datasets"]]

    def __repr__(self):
        shapes = ", ".join("x".join(map(str, a.shape)) for a in self.levels)
        return f"<OMEZarr {self.name!r} {self.levels[0].dtype} levels: {shapes}>"


# ------------------------------------------------------------- job runner
class JobRunner:
    """Runs blocking jobs (downloads) without blocking the kernel.

    With threads (regular Python), up to ``workers`` jobs run in parallel and
    their results are handed back on the kernel's event loop. In the browser
    there are no threads: one job runs per event loop iteration, so that the
    kernel still handles widget messages (camera moves) in between.
    """

    def __init__(self, workers=8):
        try:
            self.loop = asyncio.get_running_loop()
        except RuntimeError:
            self.loop = None
        threaded = not IN_BROWSER and self.loop is not None
        self.capacity = workers if threaded else 1
        self._pool = ThreadPoolExecutor(workers) if threaded else None
        self.running = 0

    def submit(self, job, done):
        """Run ``job()``, then ``done(result, error)`` on the kernel's thread."""
        self.running += 1

        def finish(result, error):
            self.running -= 1
            done(result, error)

        if self._pool is not None:

            def run():
                try:
                    result, error = job(), None
                except Exception as e:  # reported by ``done``
                    result, error = None, e
                self.loop.call_soon_threadsafe(finish, result, error)

            self._pool.submit(run)
        else:

            def run_inline():
                try:
                    result, error = job(), None
                except Exception as e:
                    result, error = None, e
                finish(result, error)

            if self.loop is not None:
                self.loop.call_soon(run_inline)
            else:
                run_inline()
