import os
import struct
import numpy as np
import LoadUbjson
import SaveUbjson
# import pdb


"""NOTE: This is a mostly-functional R&D tool and is not fully-featured
         or fully tested, user beware"""
# TODO: rename fxns according to convention where _ indicates functions
# intended to be internal to the module
# TODO: Provide a top-level `load_metadata` fxn to correspond to `onlyMetadata`
# option in Matlab
# TODO: Refactor movie-loading and movie-saving into _load_qsm and _save_qsm, 
# callable from load_movie
# TODO: Docstrings

def get_metadata_address(filename='movie.qsm'):
    with open(filename, 'rb') as file:
        file.seek(-1 * 8, os.SEEK_END)
        a = file.read(8)
    # Q - unsigned long long, int64
    metadata_start_byte = struct.unpack('Q', a)[0]
    print("Metadata starts at: {}".format(metadata_start_byte))
    return metadata_start_byte


def get_metadata_string(metadata_start=None, filename=None):
    size_in_bytes = os.path.getsize(filename)
    metadata_length = size_in_bytes - metadata_start - 8
    with open(file=filename, mode='rb') as file:
        file.seek(metadata_start)
        metadata_byte_string = file.read(metadata_length)
    print("Metadata byte string has {} elements".format(len(metadata_byte_string)))
    metadata_string = metadata_byte_string.decode('utf-8')
    metadata_byte_string = bytes([ord(num) for num in metadata_string])
    return metadata_byte_string


def load_movie(filename=None):
    metadata_address = get_metadata_address(filename=filename)
    metadata_string = get_metadata_string(filename=filename, metadata_start=metadata_address)
    # print("Decoding metadata...", end="", flush=True)
    metadata = LoadUbjson.load_ubjson(input=metadata_string)
    # print("done", flush=True)
    # print("Getting file size...", end="", flush=True)
    size_in_bytes = os.path.getsize(filename)
    # print("done", flush=True)
    metadata_length = size_in_bytes - metadata_address - 8
    data_length = size_in_bytes - metadata_length - 8

    # print("Loading movie data...", end='', flush=True)
    with open(filename, 'rb') as file:
      file.seek(0, os.SEEK_SET)
      data_bytes = file.read(data_length)
      # As far as I understand, this syntax for calling reshape most closely
      # mimics what we're doing in Matlab - Matlab uses Fortran order for
      # reshaping matrices. To do this without the order='F' arg, you'll have
      # to manually specify the correct order of axes in newshape arg
      # https://bic-berkeley.github.io/psych-214-fall-2016/index_reshape.html
      # https://numpy.org/doc/stable/reference/generated/numpy.reshape.html
      data = np.reshape(np.frombuffer(buffer=data_bytes, dtype=metadata['dataType']),
        order='F',
        newshape=metadata['size'])
    # print("done", flush=True)

    # Permute axes to expected order - logic from LoadMovie.m. Numpy does
    # the transposition safely in memory, no new memory is allocated
    if 'yDimensionFirst' in metadata and metadata['yDimensionFirst']:
      if metadata['timeDim'] == 1:
        raise NotImplementedError("I don't have a test movie for timeDim==1")
        # Should be: data = np.transpose(a=data, axes=(0, 2, 1))
      elif metadata['timeDim'] == 2:
        raise NotImplementedError("I don't have a test movie for timeDim==2")
        # Should be: data = np.transpose(a=data, axes=(2, 1, 0))
      else:
        data = np.transpose(a=data, axes=(1, 0, 2))
      metadata['yDimensionFirst'] = False
      metadata['size'] = np.asarray(data.shape)

    return data, metadata

def save_movie(filename: str=None, data: np.ndarray=None, metadata: dict=None) -> bool:
    metadata_byte_string = SaveUbjson.save_ubjson(rootname='', obj=metadata)
    # This syntax is clumsy, but is the only way I've figured out to make this
    # work:
    #  - SaveUbjson encodes objects as byte strings
    #  - LoadUbjson (in Matlab and Python) expect metadata strings to be written
    #    as UTF-8-encoded text - not bytes
    #  - Only `str`-type objects can be written in text mode, not `bytes`-type
    #  - Python refuses to encode the bytestring to UTF-8 directly
    # Therefore, we have to awkwardly coerce the bytestring into a string without
    # changing it.
    metadata_string = ''.join([chr(element) for element in metadata_byte_string])
    with open(filename, 'wb') as file:
        print("Starting movie data writing at byte: {}".format(file.tell()))
        file.write(data.tobytes(order='F'))
        print("Finishing movie data writing at byte: {}".format(file.tell()))
    # `newline` argument is necessary to prevent Windows from inserting extra
    # carriage-return characters into the text
    with open(file=filename, mode='at', encoding='utf8', newline='') as file:
        print("Starting metadata writing at byte: {}".format(file.tell()))
        file.write(metadata_string)
        print("Finishing metadata writing at byte: {}".format(file.tell()))

    with open(filename, 'ab') as file:
        metadata_start = np.asarray(data.dtype.itemsize * data.size, dtype='int64')
        print("Starting metadata address at byte: {}".format(file.tell()))
        file.write(metadata_start)
        print("Finishing metadata address at byte: {}".format(file.tell()))
