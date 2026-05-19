import numpy as np
import re
import struct


"""NOTE: This is a mostly-functional R&D tool and is not fully-featured
         or fully tested, user beware"""

# Initialize some global variables
pos = 0
input_string = b''
length = 0

# TODO: in original, can optionally be overwritten, and there's an interaction
# between the endianness of file and system that this doesn't capture
fileendian = "little" # "big"

# Matlab implementation makes use of system and file endian-ness information
# in different ways. That _appears_ to be unnecessary here, but hasn't been
# thoroughly tested.
# systemendian = sys.byteorder
def load_ubjson(input: bytes=None):
    global pos, length, input_string
    input_string = input
    pos = 0

    length = len(input_string)
    # jsoncount = 0 # counts number of objects. Not currently used.
    data = []
    while pos < length:
        if next_char() == b'{':
            data.append(parse_object())
        elif next_char() == b'[':
            data.append(parse_array())
        else:
            raise ValueError("Outer level data structure must be an object or an array")
    if len(data) == 1:
        data = data[0]
    return data


def parse_object():
    """ UBJSON recognizes two types of data structures - objects and arrays.
    parse_object handles parsing of dict / struct-like structures"""
    global pos, input_string

    parse_char(b'{')
    local_object = dict()
    count = -1
    if next_char() == b'$':
        pos = pos + 2
    if next_char() == b'#':
        pos = pos + 1
        count = parse_number()
    if next_char() != b'}':
        num = 0
        while True:
            # TODO: original has an option for parsing name
            # with parse_string instead of parse_name()
            local_string = parse_name()
            val = parse_value()
            num += 1
            local_object[local_string] = val
            if next_char() == b'}' or (count >= 0 and num >= count):
                break
    if count == -1:
        parse_char(b'}')

    return local_object


def elem_info(type_id: bytes=None):
    """Converts UBJSON type specification into something Python can use
    to unpack the bytes into values"""
    types   = [b'i', b'U', b'I', b'l', b'L', b'd', b'D']
    # types = [105, 85,  73, 108,  76,  100, 68]
    bytelen = [  1,  1,   2,   4,   8,    4,  8]
    # These are the codes for c types in python
    # https://python.readthedocs.io/en/stable/library/struct.html
    dataclass = ['b', 'B', 'h', 'i', 'q', 'f', 'd']
    try:
        id = types.index(type_id)
    except ValueError:
        print("Unsupported type at position {}".format(pos))
        raise
    cid = dataclass[id]
    elem_len = bytelen[id]
    return cid, elem_len


def parse_block(type_id: bytes=None, count: int=None):
    """Parses a block of same-type elements in an array"""
    global pos, input_string, fileendian
    
    cid, elem_len = elem_info(type_id)
    datastr = input_string[pos:pos+elem_len*count]
    format_string = cid*count
    # UBJSON spec is that all integer types are big-endian
    if cid in ['b', 'B', 'h', 'i', 'q']:
        format_string = ">" + format_string
    else:
    # TODO: Allow override of endianness here, see parse_number as well
        if fileendian == "little":
            format_string = "<" + format_string
        elif fileendian == "big":
            format_string = ">" + format_string
    newdata = struct.unpack(format_string, datastr)
    return np.asarray(newdata), elem_len*count


def parse_array():
    """ UBJSON recognizes two types of data structures - objects and arrays.
    parse_array handles parsing of list-like structures"""
    global pos, input_string

    parse_char(b'[')
    local_object = []
    dim = None
    type_id = None
    count = -1
    if next_char() == b'$':
        type_id = input_string[pos+1:pos+2]
        pos = pos + 2

    if next_char() == b'#':
        pos += 1
        if next_char() == b'[':
            dim = parse_array()
            count = np.prod(dim)
        else:
            count = parse_number()
            
    if type_id is not None:
        if count >= 0:
            local_object, adv = parse_block(type_id=type_id, count=count)
            if dim is not None:
                local_object = np.reshape(local_object, newshape=dim, order='F').squeeze()
            pos = pos + adv
            return local_object
        else:
            raise NotImplementedError("Second path through parse_array not implemented yet")

    if next_char() != b']':
        while True:
            val = parse_value()
            local_object.append(val)
            if next_char() == b']':
                break

    if count == -1:
        parse_char(b']')

    return local_object


def parse_char(c: bytes=None):
    """Assert expectation that the next non-whitespace character is `c`,
    then advance position `pos` to after that character"""
    global pos, input_string, length

    skip_whitespace()
    if pos > length or input_string[pos:pos+1] != c:
        raise ValueError("Expected {} at position {}".format(c, pos))
    else:
        pos = pos + 1
        skip_whitespace()


def next_char():
    """Return the next non-whitespace character; advance position `pos` if necessary"""
    global pos, input_string, length

    skip_whitespace()
    if pos >= length:
        c = None
    else:
        # Weird slicing here preserves output as a byte, instead of int
        c = input_string[pos:pos+1]
    return c


def skip_whitespace():
    """Advance position `pos` to skip any whitespace characters, which are
    meaningless in the UBJSON spec"""
    global pos, input_string, length

    while pos < length and isspace(input_string[pos]):
        pos = pos + 1


def parse_name():
    """parse a string corresponding to the name of an object"""
    global pos, input_string, length

    bytelen = parse_number()
    if length >= pos+bytelen-1:
        name_string = input_string[pos:pos+bytelen].decode("UTF-8")
        pos = pos + bytelen
    else:
        raise EOFError("End of file while searching for name")
    return name_string


def parse_string():
    """parse string-type values"""
    global pos, input_string, length
    
    type_id = input_string[pos:pos+1]
    if type_id not in [b'S', b'C', b'H']:
        raise ValueError("String expected at position {}".format(pos))
    else:
        pos = pos + 1
    if type_id == b'C':
        pos = pos + 1
        return input_string[pos:pos+1].decode("UTF-8")

    bytelen = parse_number()
    if length >= pos + bytelen-1:
        local_string = input_string[pos:pos+bytelen]
        pos = pos + bytelen
        return local_string.decode("UTF-8")
    raise EOFError("End of file while expecting string")


def parse_number():
    """Parse numeric type values - integers, floats"""
    global pos, input_string
    types     = [b'i', b'U', b'I', b'l', b'L', b'd', b'D']
    # types   = [105,  85,   73,   108,  76,  100,   68]
    bytelen   = [1,    1,    2,    4,    8,    4,    8]
    dataclass = ['b',  'B',  'h',  'i',  'q',  'f',  'd']
    try:
        id = types.index(input_string[pos:pos+1])
    except ValueError:
        print("Expecting a number specifying a type at position {}, got {} instead"
            .format(pos, input_string[pos:pos+1]))
        raise

    datastr = input_string[pos+1:pos+bytelen[id]+1]
    cid = dataclass[id]
    # UBJSON spec is that all integer types are big-endian
    if cid in ['b', 'B', 'h', 'i', 'q']:
        format_string = ">" + cid
    else:
    # TODO: support overriding of endianness, see parse_block as well
        if fileendian == "little":
            format_string = "<" + cid
        elif fileendian == "big":
            format_string = ">" + cid

    newdata = struct.unpack(format_string, datastr)
    if len(newdata) == 1:
        # Some internal fxns are expecting to get back integers
        # from parse_number - returning a tuple breaks them (struct.unpack
        # always returns data packed into tuples)
        newdata = newdata[0]

    pos = pos + bytelen[id] + 1
    return newdata


def parse_value():
    """For object inputs, like dicts or structs, parse the value part
    of their name-value pair. Looks for the type indicator (part of the
    UBJSON spect) to indicate which subfunction will do the parsing"""
    global pos, input_string

    type_id = input_string[pos:pos+1]
    if type_id in [b'S', b'C', b'H']:
        return parse_string()
    elif type_id == b'[':
        return parse_array()
    elif type_id == b'{':
        return parse_object()
    elif type_id in [b'i',b'U',b'I',b'l',b'L',b'd',b'D']:
        return parse_number()
    elif type_id == b'T':
        pos = pos + 1
        return True
    elif type_id == b'F':
        pos = pos + 1
        return False
    elif type_id in [b'Z', b'N']:
        pos = pos + 1
        # TODO: Is this right? MATLAB returns empty []
        return None
    else:
        raise ValueError("Value expected at position {}".format(pos))


def valid_field(str): # Might be unnecessary for Python dicts
    raise NotImplementedError("valid_field")


def matching_quote(str=None): # Not currently needed
    raise NotImplementedError("matching_quote")


def matching_bracket(str=None): # Not currently needed
    raise NotImplementedError("matching_bracket")


def isspace(character: int=None) -> bool:
    """Expects integers indexed out of byte strings.
    Otherwise this function is modeled on Matlab's 'isspace()', which
    returns true for 9, 10, 11, 12, 13, 32, and 133 among the first 128
    ASCII characters (which include tab, line feed, carriage return, and 
    space). It also returns true for other Unicode characters, but the 
    only one I'm explicitly supporting is 160"""
    return character in [9, 10, 11, 12, 13, 32, 133, 160]

