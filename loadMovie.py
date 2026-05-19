"""
load_movie.py
Python conversion of LoadMovie.m
Original copyright 2015 Q-State Biosciences
"""

import os
import struct
import numpy as np
import json
import warnings
from tkinter import Tk, filedialog
from dataclasses import dataclass, field
from typing import Optional, List, Callable


# ---------------------------------------------------------------------------
# Movie class (mirrors the MATLAB Movie object)
# ---------------------------------------------------------------------------

class Movie:
    def __init__(self, data: np.ndarray, metadata: dict):
        self.data = data
        self.metadata = metadata

    @property
    def size(self):
        return self.data.shape


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def load_movie(
    file_name: str,
    save_dir: str = "",
    frame_list: Optional[List[int]] = None,
    only_metadata: bool = False,
    remote_file: bool = False,
    show_progress: bool = True,
    supplemental_metadata_func: Optional[Callable] = None,
    force_supplemental_metadata: bool = False,
    rescue_broken_file: bool = False,
    format_metadata: bool = True,
    use_db_metadata: bool = False,       # disabled – mirrors the hardcoded override in .qsm loader
    allow_local_metadata: bool = True,
    validate_db_metadata: bool = False,
    use_db_metadata_for_protocols: bool = False,
):
    """
    Load a movie file and return a Movie object (or metadata dict).

    Parameters
    ----------
    file_name : str
        Full path to the file.  Pass an empty string or a directory path to
        open a GUI file-picker.
    save_dir : str
        Directory to start the GUI file picker in.
    frame_list : list of int, optional
        1-based frame indices to load.  None → all frames.
    only_metadata : bool
        Return a metadata dict instead of a Movie object.
    format_metadata : bool
        Run FormatMetadata on the loaded metadata (stub – extend as needed).
    """
    options = dict(
        file_name=file_name,
        save_dir=save_dir,
        frame_list=frame_list or [],
        only_metadata=only_metadata,
        remote_file=remote_file,
        show_progress=show_progress,
        supplemental_metadata_func=supplemental_metadata_func,
        force_supplemental_metadata=force_supplemental_metadata,
        rescue_broken_file=rescue_broken_file,
        format_metadata=format_metadata,
        use_db_metadata=use_db_metadata,
        allow_local_metadata=allow_local_metadata,
        validate_db_metadata=validate_db_metadata,
        use_db_metadata_for_protocols=use_db_metadata_for_protocols,
    )

    file_name, file_type = _get_load_file(options)

    if not file_name:
        raise FileNotFoundError("File not found or no file selected.")
    if not os.path.isfile(file_name):
        raise FileNotFoundError(f"File {file_name!r} doesn't exist.")

    ext = file_type.lower()

    if ext == ".qsm":
        movie = _load_qsm_movie(file_name, options)
    elif ext == ".bin":
        movie = _load_bin_movie(file_name, None, options)
    elif ext == ".meta":
        movie = _load_bin_movie(None, file_name, options)
    elif ext in (".tif", ".tiff"):
        movie = _read_tiff(file_name, options)
    elif ext == ".dcimg":
        movie = _load_dcimg_movie(file_name, options)
    else:
        raise ValueError(f"Can't load movies of type: {ext}")

    # ---- supplemental / format metadata ----
    if options["only_metadata"]:
        movie = _get_supplemental_metadata(file_name, file_type, movie, options)
        if options["format_metadata"]:
            movie = _format_metadata(movie)
    else:
        hw_info = movie.metadata.get("hardwareInfo", {})
        if hw_info.get("MultiReadHeadScope", False):
            movie = _split_multi_read_head_movie_set(movie)
            for i, m in enumerate(movie):
                m.metadata = _get_supplemental_metadata(
                    file_name, file_type, m.metadata, options
                )
                if options["format_metadata"]:
                    m.metadata = _format_metadata(m.metadata)
        else:
            movie.metadata = _get_supplemental_metadata(
                file_name, file_type, movie.metadata, options
            )
            if options["format_metadata"]:
                movie.metadata = _format_metadata(movie.metadata)

    return movie


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_load_file(options):
    fname = options["file_name"]

    if os.path.isfile(fname):
        _, ext = os.path.splitext(fname)
        return fname, ext

    # GUI picker
    if os.path.isdir(fname):
        start_dir = fname
    else:
        start_dir = options.get("save_dir", "")

    root = Tk()
    root.withdraw()
    chosen = filedialog.askopenfilename(
        initialdir=start_dir or ".",
        title="Select movie file",
    )
    root.destroy()

    if not chosen:
        return None, None

    _, ext = os.path.splitext(chosen)
    return chosen, ext


def _get_supplemental_metadata(file_name, file_type, metadata, options):
    """Add supplemental metadata fields."""

    supp_func, need_first = _guess_metadata_func(file_name, file_type)

    # allow caller to override the guessed function
    if options.get("supplemental_metadata_func"):
        supp_func = options["supplemental_metadata_func"]

    if need_first and "size" in metadata:
        return metadata  # already have what we need

    # mandatory fields
    metadata.setdefault("fileName", file_name)
    metadata.setdefault("format", file_type)
    stat = os.stat(metadata["fileName"])
    import datetime
    metadata.setdefault(
        "fileModDate",
        datetime.datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
    )
    metadata.setdefault("fileSize", stat.st_size)

    if supp_func is not None:
        try:
            init_meta = {
                "fileName": metadata["fileName"],
                "fileModDate": metadata["fileModDate"],
                "fileSize": metadata["fileSize"],
            }
            if not need_first:
                init_meta["size"] = metadata["size"]
                init_meta["timeDim"] = metadata["timeDim"]
            metadata = supp_func(init_meta)
        except Exception as err:
            if options.get("force_supplemental_metadata"):
                raise
            warnings.warn(
                f"LoadMovie proceeding without supplemental metadata: {err}"
            )

    return metadata


def _guess_metadata_func(file_name, file_type):
    """
    Returns (callable_or_None, need_first_bool).
    need_first=True means we need metadata.size before loading.
    """
    ext = file_type.lower()
    if ext == ".qsm":
        return None, False
    elif ext in (".bin", ".meta"):
        # placeholder – replace with your ReadMetadataBiogen equivalent
        return _read_metadata_biogen, True
    elif ext in (".tif", ".tiff"):
        return None, False
    elif ext == ".dcimg":
        fname_lower = file_name.lower()
        if "epilepsy project" in fname_lower:
            return _read_metadata_epilepsy, False
        elif "lamtherapeutic" in fname_lower:
            return _read_metadata_lam, False
        elif "merck_neuropoc" in fname_lower:
            return _read_metadata_merck, False
        elif "_gsk_" in fname_lower:
            return _read_metadata_gsk, False
        elif "als poc" in fname_lower:
            return _read_metadata_als_poc, False
        else:
            return _read_generic_dcimg_metadata, False
    else:
        raise ValueError(f"Can't guess metadata of movies of type: {file_type}")


# ---------------------------------------------------------------------------
# Custom UBJSON decoder compatible with MATLAB JSONlab output
# ---------------------------------------------------------------------------
# JSONlab deviates from the UBJSON Draft-9 spec in two main ways:
#   1. Object keys are prefixed with an 'S' type marker (spec says no marker)
#   2. Extra numeric types: 'u' uint16, 'm' uint32, 'M' uint64
# The standard 'ubjson' PyPI package rejects both, so we decode manually.

class _UBJSONDecoder:
    """Streaming UBJSON decoder that handles JSONlab (MATLAB) output."""

    # map marker → (struct format, byte width)
    _SCALARS = {
        'U': ('>B', 1),   # uint8
        'i': ('>b', 1),   # int8
        'I': ('>h', 2),   # int16
        'u': ('>H', 2),   # uint16  (JSONlab extension)
        'l': ('>i', 4),   # int32
        'm': ('>I', 4),   # uint32  (JSONlab extension)
        'L': ('>q', 8),   # int64
        'M': ('>Q', 8),   # uint64  (JSONlab extension)
        'd': ('>f', 4),   # float32
        'D': ('>d', 8),   # float64
    }

    def __init__(self, data: bytes):
        self.data = data
        self.pos  = 0

    # ---- low-level byte reading ----------------------------------------

    def _byte(self) -> int:
        b = self.data[self.pos]; self.pos += 1; return b

    def _marker(self) -> str:
        return chr(self._byte())

    def _peek(self) -> str:
        return chr(self.data[self.pos])

    def _read(self, n: int) -> bytes:
        b = self.data[self.pos:self.pos + n]; self.pos += n; return b

    # ---- public entry point --------------------------------------------

    def decode(self):
        return self._value(self._marker())

    # ---- value dispatcher ----------------------------------------------

    def _value(self, m: str):
        if m == 'Z':  return None
        if m == 'T':  return True
        if m == 'F':  return False
        if m == 'C':  return self._read(1).decode('latin-1')  # char
        if m == 'S':  return self._string_body()
        if m == 'H':  return self._high_precision()
        if m == '[':  return self._array()
        if m == '{':  return self._object()
        if m in self._SCALARS:
            fmt, width = self._SCALARS[m]
            return struct.unpack(fmt, self._read(width))[0]
        raise ValueError(f"Unknown UBJSON marker {m!r} at byte {self.pos - 1}")

    # ---- strings -------------------------------------------------------

    def _string_body(self) -> str:
        """Read string after its 'S' marker has already been consumed."""
        length = self._length_value()
        return self._read(length).decode('utf-8', errors='replace')

    def _length_value(self) -> int:
        """Read a length integer (U/i/I/l/L marker + bytes)."""
        m = self._marker()
        if m not in self._SCALARS:
            raise ValueError(f"Expected length marker, got {m!r} at byte {self.pos-1}")
        fmt, width = self._SCALARS[m]
        return struct.unpack(fmt, self._read(width))[0]

    def _high_precision(self):
        s = self._string_body()
        try:    return int(s)
        except: return float(s)

    # ---- object key ----------------------------------------------------

    def _key(self) -> str:
        """Object keys: optionally prefixed with 'S' (JSONlab extension)."""
        if self._peek() == 'S':
            self._byte()          # consume the 'S'
        return self._string_body()

    # ---- arrays --------------------------------------------------------

    def _array(self):
        items = []
        if self._peek() == '$':
            # strongly-typed:  [$ <type> # <count> <values…>
            self._byte()            # consume '$'
            type_m = self._marker()
            assert self._marker() == '#', "Expected '#' after type in array"
            count = self._length_value()
            for _ in range(count):
                items.append(self._value(type_m))
        elif self._peek() == '#':
            # sized (mixed types):  [# <count> <marker+value>…
            self._byte()            # consume '#'
            count = self._length_value()
            for _ in range(count):
                items.append(self._value(self._marker()))
        else:
            # unsized: values until ']'
            while self._peek() != ']':
                items.append(self._value(self._marker()))
            self._byte()            # consume ']'
        return items

    # ---- objects -------------------------------------------------------

    def _object(self):
        obj = {}
        if self._peek() == '$':
            # strongly-typed:  {$ <type> # <count> (<key> <value>)…
            self._byte()
            type_m = self._marker()
            assert self._marker() == '#'
            count = self._length_value()
            for _ in range(count):
                obj[self._key()] = self._value(type_m)
        elif self._peek() == '#':
            # sized:  {# <count> (<key> <marker+value>)…
            self._byte()
            count = self._length_value()
            for _ in range(count):
                obj[self._key()] = self._value(self._marker())
        else:
            # unsized: key-value pairs until '}'
            while self._peek() != '}':
                obj[self._key()] = self._value(self._marker())
            self._byte()            # consume '}'
        return obj


def _load_jsonlab_ubjson(data: bytes):
    """Parse a UBJSON byte string produced by MATLAB's JSONlab toolbox."""
    decoder = _UBJSONDecoder(data)
    return decoder.decode()


# ---------------------------------------------------------------------------
# QSM loader
# ---------------------------------------------------------------------------

def _load_qsm_movie(file_name, options):
    with open(file_name, "rb") as fh:
        # ---- read metadata length stored in last 8 bytes ----
        fh.seek(-8, 2)
        metadata_start = struct.unpack("<Q", fh.read(8))[0]

        # ---- read raw metadata tail (the 8 bytes we just read, as chars) ----
        fh.seek(-8, 2)
        metadata_tail = fh.read()  # everything from metadataStart offset to EOF

        # ---- read metadata string ----
        fh.seek(metadata_start)
        metadata_str_bytes = fh.read()
        # strip the tail
        metadata_str_bytes = metadata_str_bytes[: len(metadata_str_bytes) - len(metadata_tail)]
        metadata_str = metadata_str_bytes.decode("utf-8", errors="replace")

        # ---- parse metadata ----
        # QSM files store metadata as UBJSON written by MATLAB's JSONlab
        # toolbox, which deviates from the standard UBJSON spec (e.g. object
        # keys are prefixed with an extra 'S' marker).  We use a custom
        # decoder rather than the standard 'ubjson' package.
        # Fall back to plain JSON for any legacy files that use it.
        try:
            metadata = _load_jsonlab_ubjson(metadata_str_bytes)
        except Exception:
            try:
                metadata = json.loads(metadata_str)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Could not parse metadata in {file_name}: {e}"
                ) from e

        metadata = _fix_buggy_cell_array_metadata(metadata)

        # override: do not use DB metadata (mirrors the hardcoded line in MATLAB)
        options = {**options, "use_db_metadata": False}

        metadata["fileName"] = file_name
        metadata.setdefault("formatVersion", "1.0")

        if options["only_metadata"]:
            return metadata

        # ---- compressed movie ----
        if metadata.get("compressionStatus") == "compressed":
            movie_data = _decompress_movie_via_pca(file_name)
            metadata["compressionStatus"] = "decompressed"
            movie_data = np.transpose(movie_data, (2, 1, 0))
            expected = tuple(metadata["size"])
            if movie_data.shape != expected:
                raise ValueError(
                    f"Decompressed movie size {movie_data.shape} != expected {expected}"
                )
            return Movie(movie_data, metadata)

        # ---- uncompressed movie ----
        fh.seek(0)
        dtype = _matlab_dtype_to_numpy(metadata["dataType"])
        size = tuple(metadata["size"])

        frame_list = options.get("frame_list", [])
        if not frame_list:
            num_elements = int(np.prod(size))
            raw = np.frombuffer(fh.read(num_elements * np.dtype(dtype).itemsize), dtype=dtype)
            movie_data = raw.reshape(size, order="F")
        else:
            chunk_list, metadata = _get_chunks(metadata, frame_list)
            movie_data = _read_chunks(fh, chunk_list, metadata, dtype)

    movie = Movie(movie_data, metadata)

    # ---- yDimensionFirst flip ----
    if metadata.get("yDimensionFirst", False):
        td = metadata.get("timeDim", 3)
        if td == 1:
            movie.data = np.transpose(movie.data, (0, 2, 1))
        elif td == 2:
            movie.data = np.transpose(movie.data, (2, 1, 0))
        else:
            movie.data = np.transpose(movie.data, (1, 0, 2))
        movie.metadata["yDimensionFirst"] = False

    return movie


# ---------------------------------------------------------------------------
# Binary (.bin / .meta) loader
# ---------------------------------------------------------------------------

def _load_bin_movie(bin_file_name, meta_file_name, options):
    metadata = {"fileName": bin_file_name, "metaFileName": meta_file_name}
    metadata = _get_supplemental_metadata(bin_file_name, ".bin", metadata, options)

    if options["only_metadata"]:
        return metadata

    size = tuple(metadata["size"])
    dtype = np.dtype("uint16")
    num_elements = int(np.prod(size))

    with open(bin_file_name, "rb") as fh:
        raw = np.frombuffer(fh.read(num_elements * dtype.itemsize), dtype=dtype)

    movie_data = raw.reshape(size, order="F")
    return Movie(movie_data, metadata)


# ---------------------------------------------------------------------------
# TIFF loader (stub – extend with tifffile or PIL)
# ---------------------------------------------------------------------------

def _read_tiff(file_name, options):
    try:
        import tifffile
    except ImportError:
        raise ImportError(
            "Install tifffile to load .tif/.tiff files:  pip install tifffile"
        )
    frame_list = options.get("frame_list", [])
    data = tifffile.imread(file_name)
    if frame_list:
        # convert to 0-based
        idx = [f - 1 for f in frame_list]
        data = data[idx]
    metadata = {
        "fileName": file_name,
        "format": ".tif",
        "size": list(data.shape),
        "timeDim": 1,
        "dataType": str(data.dtype),
    }
    if options.get("only_metadata"):
        return metadata
    return Movie(data, metadata)


# ---------------------------------------------------------------------------
# DCIMG loader (stub – wraps dcimgmatlab equivalent if available)
# ---------------------------------------------------------------------------

def _load_dcimg_movie(file_name, options):
    """
    Stub for Hamamatsu .dcimg loading.
    Replace with your preferred DCIMG reader (e.g. dcimg package or
    a ctypes wrapper around the vendor SDK).
    """
    try:
        import dcimg  # third-party package: pip install dcimg
        mov = dcimg.DCIMGFile(file_name)
        data = np.array(mov[:])          # shape (T, H, W)
        data = np.transpose(data, (1, 2, 0))  # → (H, W, T)
    except ImportError:
        raise ImportError(
            "Install the dcimg package to load .dcimg files:  pip install dcimg"
        )

    frame_list = options.get("frame_list", [])
    if frame_list:
        idx = [f - 1 for f in frame_list]
        data = data[:, :, idx]

    metadata = {
        "fileName": file_name,
        "format": ".dcimg",
        "size": list(data.shape),
        "timeDim": 3,
        "dataType": str(data.dtype),
    }
    if options.get("only_metadata"):
        return metadata
    return Movie(data, metadata)


# ---------------------------------------------------------------------------
# Chunk reading (partial frame loading for .qsm)
# ---------------------------------------------------------------------------

def _get_chunks(metadata, frame_list):
    """
    Divide movie data into contiguous chunks matching frame_list.
    frame_list is 1-based (matching MATLAB convention).
    """
    frame_list = np.array(sorted(set(frame_list)), dtype=np.uint64)
    size = metadata["size"]
    time_dim = metadata["timeDim"]  # 1-based
    num_frames = np.uint64(size[time_dim - 1])

    frame_list = frame_list[(frame_list >= 1) & (frame_list <= num_frames)]

    # find contiguous runs
    breaks = np.where(np.diff(frame_list) != 1)[0]
    breaks = np.concatenate([[0], breaks + 1, [len(frame_list)]])
    frame_chunks = [frame_list[breaks[i]: breaks[i + 1]] for i in range(len(breaks) - 1)]

    # build chunk list
    chunk_list = []
    prev_end = np.uint64(0)
    for fc in frame_chunks:
        num_skip = int(fc[0] - 1 - prev_end)
        num_take = int(fc[-1] - fc[0] + 1)
        chunk_list.append({"numSkip": num_skip, "numTake": num_take})
        prev_end = fc[-1]

    # account for non-time dimensions
    if time_dim == 1:
        num_pixels = int(np.prod([size[i] for i in range(1, len(size))]))
        first_list = list(chunk_list)
        chunk_list[0]["numSkip"] += int(num_frames) - int(max(frame_list))
        chunk_list = first_list + chunk_list * (num_pixels - 1)
        # merge zero-skip adjacent chunks
        i = 1
        while i < len(chunk_list):
            if chunk_list[i]["numSkip"] == 0:
                chunk_list[i - 1]["numTake"] += chunk_list[i]["numTake"]
                del chunk_list[i]
            else:
                i += 1
    else:
        num_pixels = int(np.prod([size[i] for i in range(len(size) - 1)]))
        chunk_list = [
            {"numSkip": c["numSkip"] * num_pixels, "numTake": c["numTake"] * num_pixels}
            for c in chunk_list
        ]

    # update metadata size
    size = list(size)
    if time_dim == 1:
        size[0] = len(frame_list)
    else:
        size[-1] = len(frame_list)
    metadata = {**metadata, "size": size}

    if "sampleTimes" in metadata:
        metadata["sampleTimes"] = [metadata["sampleTimes"][f - 1] for f in frame_list]

    return chunk_list, metadata


def _read_chunks(fh, chunk_list, metadata, dtype):
    size = tuple(metadata["size"])
    num_bytes = np.dtype(dtype).itemsize
    num_data = int(np.prod(size))
    data = np.zeros(num_data, dtype=dtype)

    i2 = 0
    for chunk in chunk_list:
        fh.seek(chunk["numSkip"] * num_bytes, 1)  # relative seek
        i1 = i2
        i2 = i1 + chunk["numTake"]
        raw = np.frombuffer(fh.read(chunk["numTake"] * num_bytes), dtype=dtype)
        data[i1:i2] = raw

    return data.reshape(size, order="F")


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------

def _fix_buggy_cell_array_metadata(obj):
    """
    Mirrors MATLAB fixBuggyCellArrayMetadata.
    JSON dicts stay as dicts; lists are inspected for the
    'list of same-length lists' pattern that indicates a transposed 2-D array.
    """
    if isinstance(obj, dict):
        for key, val in obj.items():
            if isinstance(val, list):
                obj[key] = _fix_buggy_cell_array_metadata(val)
            elif isinstance(val, dict):
                if key in ("controlSignals", "protocol"):
                    obj[key] = [_fix_buggy_cell_array_metadata(val)]
    elif isinstance(obj, list):
        # check for 'list of same-length lists' (transposed 2-D cell array)
        if (
            all(isinstance(col, list) for col in obj)
            and len(set(len(col) for col in obj)) == 1
            and len(obj) > 0
        ):
            num_cols = len(obj)
            num_rows = len(obj[0])
            corrected = [[obj[c][r] for c in range(num_cols)] for r in range(num_rows)]
            obj = corrected
        obj = [
            _fix_buggy_cell_array_metadata(item)
            if isinstance(item, (list, dict))
            else item
            for item in obj
        ]
    return obj


def _matlab_dtype_to_numpy(matlab_type: str) -> np.dtype:
    mapping = {
        "uint8": np.uint8, "uint16": np.uint16, "uint32": np.uint32,
        "uint64": np.uint64, "int8": np.int8, "int16": np.int16,
        "int32": np.int32, "int64": np.int64,
        "single": np.float32, "double": np.float64,
    }
    if matlab_type not in mapping:
        raise ValueError(f"Unknown MATLAB data type: {matlab_type!r}")
    return np.dtype(mapping[matlab_type])


def _format_metadata(metadata):
    """Stub for FormatMetadata. Extend with your own logic."""
    return metadata


def _split_multi_read_head_movie_set(movie):
    """Stub for SplitMultiReadHeadMovieSet. Returns a list containing the movie."""
    return [movie]


def _decompress_movie_via_pca(file_name):
    """Stub for DecompressMovieViaPCA. Implement PCA decompression as needed."""
    raise NotImplementedError("PCA decompression not yet implemented.")


# ---------------------------------------------------------------------------
# Metadata reader stubs (replace with real implementations)
# ---------------------------------------------------------------------------

def _read_metadata_biogen(init_meta):
    raise NotImplementedError("ReadMetadataBiogen not implemented.")

def _read_metadata_epilepsy(init_meta):
    raise NotImplementedError("ReadMetadataEpilepsy not implemented.")

def _read_metadata_lam(init_meta):
    raise NotImplementedError("ReadMetadataLam not implemented.")

def _read_metadata_merck(init_meta):
    raise NotImplementedError("ReadMetadataMerck not implemented.")

def _read_metadata_gsk(init_meta):
    raise NotImplementedError("ReadMetadataGsk not implemented.")

def _read_metadata_als_poc(init_meta):
    raise NotImplementedError("ReadMetadataAlsPoc not implemented.")

def _read_generic_dcimg_metadata(init_meta):
    raise NotImplementedError("ReadGenericDcimgMetadata not implemented.")


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else ""
    movie = load_movie(path)
    print(f"Loaded movie: shape={movie.size}, dtype={movie.data.dtype}")
    print(f"Metadata keys: {list(movie.metadata.keys())}")