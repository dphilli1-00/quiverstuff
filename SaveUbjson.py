import numpy as np
import re


# TODO: Support for complex numbers
# TODO: Support for sparse matrices

def save_ubjson(rootname: str='root', obj=None) -> bytes:
    # opt = None
    rootisarray = False
    rootlevel = 1
    forceroot = False # controlled by optional input in Matlab
    # establish whether root is array
    if (isinstance(obj, (int, float, bool, dict, str, list, np.ndarray))
       and not rootname
       and not forceroot):
        rootisarray = True
        rootlevel = 0
    else:
        if not rootname:
            rootname = 'root'

    if isinstance(obj, (list, dict)) and rootname is None and forceroot:
        rootname = 'root'

    # By this point, rootname, obj, and rootlevel should be established
    ubjson = obj2ubjson(name=rootname, item=obj, level=rootlevel)
    if not rootisarray:
        ubjson = ("{".encode("UTF-8")
                 + ubjson
                 + "}".encode("UTF-8"))
    # File I/O - choosing not to support for now
    return ubjson


# Conversion to ubjson starts here
def obj2ubjson(name: str, item, level: int) -> bytes:
    # Matlab Type => Python Type
    # --------------------------
    # cell        => list
    # struct      => dict
    # char        => string
    # matrix      => ndarray
    if isinstance(item, list):
        txt = cell2ubjson(name, item, level)
    elif isinstance(item, dict):
        txt = struct2ubjson(name, item, level)
    elif isinstance(item, str):
        txt = str2ubjson(name, item, level)
    elif isinstance(item, (int, float, bool, np.ndarray)):
        txt = mat2ubjson(name, item, level)
    elif item is None:
        txt = none2ubjson(name, item, level)
    else:
        raise TypeError(("Supported input types are int, float, list, dict, "
                        "string, and ndarray, input was type {}".format(type(item))))
    return txt


# Presumably 'list2ubjson' on the python side?
# In Python, lists are 1D but can be nested - no need to support ND
def cell2ubjson(name: str=None, item: list=None, level: int=None):
    txt = "".encode("UTF-8")
    length = len(item)
    if length > 1:
        # Not sure what name will be if it's 'empty'
        # Note that these if conditions are flipped
        # from Matlab
        if name is None or len(name) == 0:
            txt = "[".encode("UTF-8")
            name = ''
        else:
            txt = N_(checkname(name)) + "[".encode("UTF-8")
            name = ''
    elif length==0:
        if name is None or len(name) == 0:
            txt = "Z".encode("UTF-8")
        else:
            txt = N_(checkname(name)) + "Z".encode("UTF-8")

    # NOTE - Matlab implementation here is more complex because Matlab
    # cell arrays can be n-dimensional. I'm interpreting those in Python
    # as nested lists, which encode just fine, but in a different way.
    # There's an example case for this in TestSaveUbjson. I haven't made
    # a call yet on whether it's 'correct', but it's readable in Matlab.
    for jj in range(0, length):
        txt = txt + obj2ubjson(name, item[jj], level+int(length > 1))

    if length > 1:
        txt = txt + "]".encode("UTF-8")
    return txt


# Presumably 'dict2ubjson' on the python side?
# Matlab version spends a lot of time dealing with struct arrays,
# no sensible implementation of that here
def struct2ubjson(name: str=None, item: dict=None, level: int=None):
    txt = "".encode("UTF-8")
    if not isinstance(item, dict):
        raise ValueError("Input is not a struct")

    dict_names = [key for key in item.keys()]
    if name:
        txt = txt + N_(checkname(name)) + "{".encode("UTF-8")
    else:
        txt = txt + "{".encode("UTF-8")

    if dict_names:
        for n in dict_names:
            # txt = txt + obj2ubjson(n.encode("UTF-8"), item[n], level + 1)
            txt = txt + obj2ubjson(n, item[n], level + 1)

    return txt + "}".encode("UTF-8")


# Matlab uses this fxn to process character arrays and character matrices
# Rows of those matrices are explicitly turned elements in a list of strings
# Python doesn't have char matrices AFAIK, and does support strings and lists
# of strings, so that simplifies this problem for us.
def str2ubjson(name: str=None, item: str=None, level: int=None) -> bytes:
    # Matlab does some reshaping here that seems to avoid
    # empty (0x0) entries. I'm guessing this relates to
    # the possibility of character matrices - a problem we don't have
    if len(name) == 0:
        return S_(string=item)
    else:
        return N_(checkname(name=name)) + S_(string=item)


def none2ubjson(name: str, item=None, level: int=None) -> bytes:
    if len(name) == 0:
        return "Z".encode("UTF-8")
    else:
        return N_(checkname(name=name)) + "Z".encode("UTF-8")


# Organize the conversion of numeric types into bytes
# mostly subcontracts out to matdata2ubjson
def mat2ubjson(name: str, item, level: int) -> bytes:
    if isinstance(item, (int, float, bool)):
        # By converting all built-in types to ndarrays, we can let
        # NumPy do most of the hard work for us. It will choose
        # reasonable dtypes - bool for bool, int64 for integer,
        # float64 for floats.
        item = np.array(item)
    elif not isinstance(item, np.ndarray):
        raise TypeError("Unsupported type in mat2ubjson")
    # In Matlab logic, this was where the following are handled:
    # 1. Anything multidimensional (tensors)
    # 2. Sparse matrices
    # 3. Complex matrices
    # 4. Matrices that are empty but have non-zero size (e.g., [1 x 0])
    # 5. 'ArrayToStruct' option
    #
    # 1 and 3 are explicitly addressed below as not supported. We may
    # choose to in the future, NumPy might make that easy, but the
    # Matlab interpreter would need to be considered. I can absolutely
    # imagine that these could be useful.
    # 2 might be useful, but no sparse matrix type is a valid input, so
    # they can't make it this far into the fxn
    # 4 doesn't make sense in Python. A lot of mat2ubjson in the Matlab
    # implementation deals with this and its fallout.
    # 5 we don't support, but we could choose to
    if item.ndim > 2:
        raise NotImplementedError("Tensors not supported yet")
    elif np.iscomplex(item).any():
        raise NotImplementedError("Complex-valued items not supported yet")
    else:
        if len(name) == 0:
            txt = matdata2ubjson(item, level+1)
        else:
            if item.size == 1: # Scalar
                raw_text = matdata2ubjson(item, level+1)
                # Remove open and close brackets
                txt_no_open_bracket = re.sub(b'^\\[', b'', raw_text)
                txt_no_brackets = re.sub(b'\\]$', b'', txt_no_open_bracket)
                txt = N_(checkname(name)) + txt_no_brackets
            else:
                txt = N_(checkname(name)) + matdata2ubjson(item, level+1)
        return txt


# Takes ndarray input from mat2ubjson and, based on contents, organizes
# the conversion to bytes
def matdata2ubjson(mat: np.ndarray, level: int) -> bytes:
    if mat.size == 0:
        return "Z".encode("UTF-8")
    type_id = ""
    has_negative = (mat < 0).any()
    if (isinstance(mat, int)
        or (isinstance(mat, np.ndarray) and np.issubdtype(mat.dtype, np.integer))):
        # TODO: Support floats that are actually integers in disguise (Matlab does)
        # TODO: This logic for calculating and using has_negative diverges from the
        # Matlab implementation, but I think this is correct. Need to verify that
        # it doesn't break either Python or Matlab decoders
        if not has_negative:
            if np.max(mat) <= 2**8:
                type_id = "U"
        if len(type_id) == 0:
            # TODO (original to jsonlab)
            # need to consider negative ones separately
            id_var, _ = np.histogram(np.abs(np.max(mat)), [0, 2**7, 2**15, 2**31, 2**63])
            if not any(id_var != 0):
                raise TypeError('High-Precision data is not yet supported')
            key = 'iIlL'
            bin_index = [ii for ii in range(0, len(id_var)) if id_var[ii]]
            type_id = key[bin_index[0]] # need to de-list, should be a single element

        # separately handle scalar and ndarray values
        if isinstance(mat, int) or isinstance(mat, float):
            txt = I_a(num=mat, type_id=type_id, dim=(1,))
        elif isinstance(mat, np.ndarray):
            txt = I_a(num=mat, type_id=type_id, dim=np.array(np.atleast_2d(mat).shape))
            # No need to handle Inf here - AFAICT, by IEEE 754 there is no
            # integer infinity, and the same seems to apply to NaN

    elif (isinstance(mat, bool)
          or (isinstance(mat, np.ndarray) and mat.dtype is np.dtype('bool'))):
        logicalval = [bytearray("F", "UTF-8"), bytearray("T", "UTF-8")]
        if mat.size == 1:
            txt = logicalval[mat.item()]
        else:
            matrix_shape = np.array(np.atleast_2d(mat).shape)
            txt = ("[$U#".encode("UTF-8")
                   + I_a(num=matrix_shape, type_id='l')
                   + mat.tobytes(order='F'))

    elif (isinstance(mat, float)
        or (isinstance(mat, np.ndarray) and np.issubdtype(mat.dtype, np.floating))):
        if mat.size == 1: # scalar
            txt = "[".encode("UTF-8") + D_(mat) + "]".encode("UTF-8")
        else:
            # TODO: Gains to be had here by not encoding all float
            # arrays as double-precision
            matrix_shape = np.array(np.atleast_2d(mat).shape)
            txt = D_a(num=mat, type_id="D", dim=matrix_shape)

    else:
        # Shouldn't be possible
        raise TypeError("Unsupported type in matdata2ubjson")

    return txt


# On the matlab side, this function is used to parse names that are in a 'hex'
# format - (eg, 0x00FF_). I'm not sure when those could show up, so I'm not
# implementing it here, but I'm leaving this fxn as a hook.
def checkname(name: str) -> str:
    return name


# Convert name fields to byte strings
def N_(string: str) -> bytes:
    name_as_bytes = string.encode("UTF-8")
    return I_(len(name_as_bytes)) + name_as_bytes


# Convert strings to byte strings
def S_(string: str) -> bytes:
    if len(string) == 1:
        val = ("C".encode("UTF-8")
               + string.encode("UTF-8"))
    else:
        val = ("S".encode("UTF-8")
               + I_(num=len(string))
               + string.encode("UTF-8"))
    return val


# Convert scalar integer values to byte-string
def I_(num: int) -> bytes:
    if num >= 0 and num < 255:
        val = "U".encode("UTF-8") + num.to_bytes(1, "big")
        return val
    key = "iIlL"
    # cid = ['int8', 'int16', 'int32', 'int64']
    blen = [1, 2, 4, 8]
    for counter in range(0,4):
        if ((num > 0 and num < 2**((counter+1)*8-1))
            or (num < 0 and num > -2**((counter+1)*8-1))):
            val = (key[counter].encode("UTF-8")
                  + num.to_bytes(blen[counter], "big"))
            return val
    raise TypeError("Unsupported integer type in I_()")


# Convert scalar floating-point values to byte-string
def D_(num: np.ndarray=None) -> bytes:
    # TODO: Support switchable endianness
    # TODO: Support switchable column order (fortran matches Matlab)
    if np.issubdtype(num.dtype, np.single):
        type_id = "d"
        dtype = "<f4"
    elif np.issubdtype(num.dtype, np.double):
        type_id = "D"
        dtype = "<f8"
    return (type_id.encode("UTF-8")
           + num.astype(dtype=np.dtype(dtype)).tobytes(order='F'))


# Convert integer arrays to byte-string
def I_a(num: np.ndarray=None, type_id: str='', dim: tuple=None) -> bytes:
    type_index = 'iUIlL'.find(type_id)
    if type_index < 0:
        raise TypeError('Unsupported integer array type: {}'.format(type_id))
    # Based on UBJSON specs, all integer types are stored in big-endian format
    # for NumPy arrays, prepending the dtype string with '>' indicates big-endian
    # https://numpy.org/doc/stable/reference/arrays.dtypes.html#arrays-dtypes-constructing
    if type_index == 0: # i, int8
        numpy_dtype = np.dtype('>i1')
        blen = 1
    elif type_index == 1: # U, uint8
        numpy_dtype = np.dtype('>u1')
        blen = 1
    elif type_index == 2: # I, int16
        numpy_dtype = np.dtype('>i2')
        blen = 2
    elif type_index == 3: # l, int32
        numpy_dtype = np.dtype('>i4')
        blen = 4
    elif type_index == 4: # L, int64
        numpy_dtype = np.dtype('>i8')
        blen = 8
    data = num.astype(dtype=numpy_dtype).tobytes(order='F')

    if num.size > 1:
        if dim is not None and (len(dim) == 1 or (len(dim) >= 2 and np.prod(np.array(dim)) != dim[1])):
            # Matrices
            cid = I_(int(np.max(dim)))
            data = ("$".encode("UTF-8")
                    + type_id.encode("UTF-8")
                    + "#".encode("UTF-8")
                    + I_a(np.array(dim), cid.decode("UTF-8")[0])
                    + data)
        else:
            # Arrays
            data = ("$".encode("UTF-8")
                   + type_id.encode("UTF-8")
                   + "#".encode("UTF-8")
                   + I_(int(len(data)/blen))
                   + data)
        return "[".encode("UTF-8") + data
    else:
        # Scalars
        return ("[".encode("UTF-8")
                + type_id.encode("UTF-8")
                + data + "]".encode("UTF-8"))


# Convert floating point arrays to byte string
def D_a(num=None, type_id: str=None, dim: tuple=None) -> bytes:
    type_index = 'dD'.find(type_id)
    # TODO: Support both little and big endianness here
    # This convention chosen because it's what Matlab
    # appears to be doing
    if type_index == 0: # d, float32 (4 bytes)
        # Note: as written, this branch of logic cannot be reached
        # in either Matlab or Python implementations
        numpy_dtype = np.dtype('<f4')
        blen = 4
    elif type_index == 1: # D, float64
        numpy_dtype = np.dtype('<f8')
        blen = 8
    else:
        raise TypeError("Unsupported floating point in D_a()")

    data = num.astype(dtype=numpy_dtype).tobytes(order='F')
    if num.size > 1:
        if len(dim) == 1 or (len(dim) >= 2 and np.prod(np.array(dim)) != dim[1]):
            # Matrices (m x n)
            cid = I_(int(np.max(dim)))
            data = ("$".encode("UTF-8")
                    + type_id.encode("UTF-8")
                    + "#".encode("UTF-8")
                    + I_a(np.array(dim), cid.decode("UTF-8")[0])
                    + data)
        else:
            # Arrays (1 x n)
            data = ("$".encode("UTF-8")
                     + type_id.encode("UTF-8")
                     + "#".encode("UTF-8")
                     + I_(int(len(data)/blen))
                     + data)
        return "[".encode("UTF-8") + data
    else:
        raise NotImplementedError(("Matlab implementation had what appeared"
                                   "to be an unreachable chunk of logic down"
                                "here - congratulations, you are exploring"
                                "the unknown!"))

