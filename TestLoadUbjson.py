import math
import numpy as np
import pdb
import unittest
from SaveUbjson import save_ubjson
from LoadUbjson import load_ubjson, isspace


"""Given a preset list of known UBJSON byte strings, test
whether load_ubjson produces the correct *object* in memory.
Byte strings are taken from Python implementation of save_ubjson,
and are *almost* identical to Matlab implementation
NOTE: These tests are reflections of the tests for save_ubjson,
HOWEVER there are some that are omitted because it turns out there
are bytestrings that save_ubjson can produce that load_ubjson cannot
parse - this is true in both Matlab and Python. Probably fixable."""
# TODO: unit test for struct array from MATLAB
# TODO: unit test for tensor (ND > 2)
class TestLoadUbjson(unittest.TestCase):
    # Test Cases
    def test_isspace(self):
        test_string = b'\x01\x09\x0a\x0b\x0c\x0d\x0f\x20\x21\x85\x86\xa0'
        value_is_space = [False, True, True, True, True, True, False, True, False, True, False, True]
        for ii, num in enumerate(test_string):
            self.assertEqual(isspace(num), value_is_space[ii])

    def test_integer_array_uint8(self):
        test_ndarray = np.array([0, 1, 10, 2**7])
        obj_as_bytestring = b'[$U#U\x04\x00\x01\x0a\x80'
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertTrue(np.array_equal(test_ndarray, obj))

    def test_integer_array_int8(self):
        test_ndarray = np.array([0, 1, -10, 2**6])
        obj_as_bytestring = b'[$i#U\x04\x00\x01\xf6\x40'
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertTrue(np.array_equal(test_ndarray, obj))

    def test_integer_array_int16(self):
        test_ndarray = np.array([0, 1, 10, 2**9])
        obj_as_bytestring = b'[$I#U\x04\x00\x00\x00\x01\x00\x0a\x02\x00'
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertTrue(np.array_equal(test_ndarray, obj))

    def test_integer_array_int16_with_name(self):
        test_ndarray = np.array([0, 1, 10, 2**9])
        obj_as_bytestring = b'{U\x0aarray_name[$I#U\x04\x00\x00\x00\x01\x00\x0a\x02\x00}'
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, dict)
        self.assertTrue(np.array_equal(test_ndarray, obj['array_name']))

    def test_integer_array_int32(self):
        test_ndarray = np.array([0, 1, 10, 2**30])
        obj_as_bytestring = (b'[$l#U\x04'
                             b'\x00\x00\x00\x00\x00\x00\x00\x01'
                             b'\x00\x00\x00\x0a\x40\x00\x00\x00')
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertTrue(np.array_equal(test_ndarray, obj))

    def test_integer_array_int64(self):
        test_ndarray = np.array([0, 1, 10, 2**50])
        obj_as_bytestring = (b'[$L#U\x04'
                             b'\x00\x00\x00\x00\x00\x00\x00\x00'
                             b'\x00\x00\x00\x00\x00\x00\x00\x01'
                             b'\x00\x00\x00\x00\x00\x00\x00\x0a'
                             b'\x00\x04\x00\x00\x00\x00\x00\x00')
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertTrue(np.array_equal(test_ndarray, obj))

    def test_ndarray_logical(self):
        test_ndarray = np.array([True, False, True, False])
        obj_as_bytestring = (b'[$U#[$l#U\x02'
                             b'\x00\x00\x00\x01\x00\x00\x00\x04'
                             b'\x01\x00\x01\x00')
        obj = load_ubjson(input=obj_as_bytestring)
        # Technically the array returns full of 1 and 0, instead of True and False
        # but that's good enough
        self.assertTrue(np.array_equal(test_ndarray, obj))
        # it's int64, not boolean

    def test_ndarray_logical_matrix(self):
        test_ndarray = np.array([[True, False, False], [True, False, False]])
        obj_as_bytestring = (b'[$U#[$l#U\x02'
                             b'\x00\x00\x00\x02\x00\x00\x00\x03'
                             b'\x01\x01\x00\x00\x00\x00')
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertTrue(np.array_equal(test_ndarray, obj))
        # Array in a list, and it's int64, not boolean

    def test_list_uint8(self):
        test_list = [0, 1, 10, 2**7]
        obj_as_bytestring = b'[[U\x00][U\x01][U\n][U\x80]]'
        obj = load_ubjson(input=obj_as_bytestring)
        # Returned object is expected to have double-nested list values, like so:
        # expected_answer = [[0], [1], [10], [2**7]]
        delisted_obj = [elem[0] for elem in obj]
        self.assertEqual(delisted_obj, test_list)
        # correct values, but lists nested in lists
        # I think this is the same thing Matlab does, tbh

    def test_list_uint8_with_name(self):
        test_list = [0, 1, 10, 2**7]
        obj_as_bytestring = b'{U\x0aempty_name[[U\x00][U\x01][U\x0a][U\x80]]}'
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, dict)
        # see: test_list_uint8 for double-listing
        delisted_obj = [elem[0] for elem in obj['empty_name']]
        self.assertTrue(np.array_equal(test_list, delisted_obj))

    def test_list_float(self):
        # This test case also includes the uint8 / int16 divergence present
        # in the integer ndarray test cases
        test_list = [0.1, 1.2, 7.5, 2**7]
        obj_as_bytestring = (b'[[D\x9a\x99\x99\x99\x99\x99\xb9\x3f]'
                             b'[D\x33\x33\x33\x33\x33\x33\xf3\x3f]'
                             b'[D\x00\x00\x00\x00\x00\x00\x1e\x40]'
                             b'[U\x80]]')
        obj = load_ubjson(input=obj_as_bytestring)
        # see: test_list_uint8 for double-listing
        delisted_obj = [elem[0] for elem in obj]
        self.assertTrue(np.array_equal(test_list, delisted_obj))

    def test_list_logical(self):
        test_list = [False, True, True, False]
        obj_as_bytestring = b'[FTTF]'
        obj = load_ubjson(input=obj_as_bytestring)
        # For whatever reason, *this* list doesn't get nested.
        # Probably related to bools being stored as F/T with no
        # type-specification - must travel a different path inside
        # load_ubjson
        self.assertEqual(test_list, obj)

    def test_string_with_name(self):
        test_string = "The Rain in Spain"
        obj_as_bytestring = b'{U\x0btest_stringSU\x11The Rain in Spain}'
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, dict)
        self.assertTrue(np.array_equal(test_string, obj['test_string']))

    def test_list_string(self):
        test_string = ['elemOne', 'elem_twoo', 'ELEM_THREE', '\n\t\\']
        obj_as_bytestring = b'[SU\x07elemOneSU\telem_twooSU\nELEM_THREESU\x03\n\t\\]'
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertEqual(test_string, obj)

    def test_empty_ndarray_with_name(self):
        # test_array = np.array([])
        obj_as_bytestring = b'{U\x0aempty_nameZ}'
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, dict)
        self.assertIsNone(obj['empty_name'])

    def test_empty_list_with_name(self):
        # test_list = []
        obj_as_bytestring = b'{U\x0aempty_nameZ}'
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, dict)
        self.assertIsNone(obj['empty_name'])

    def test_scalar_float_builtin(self):
        # Gets interpreted as float64
        test_float = 3.14
        obj_as_bytestring = b'[D\x1f\x85\xebQ\xb8\x1e\t@]'
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, list)
        self.assertEqual(obj[0], test_float)
        # Worth noting that scalar, built-in floats come back
        # as scalar, built-in floats in a list - not ndarrays

    def test_scalar_float_numpy_32(self):
        test_float = np.array(3.14, dtype=np.float32)
        obj_as_bytestring = b'[d\xc3\xf5H@]'
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, list)
        # These can't be equal because of floating point errors, but
        # they should be substantially similar
        self.assertLess(np.abs(test_float - obj[0]), 1e-6)

    def test_scalar_float_numpy_64(self):
        test_float = np.array(3.14, dtype=np.float64)
        obj_as_bytestring = b'[D\x1f\x85\xebQ\xb8\x1e\t@]'
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, list)
        self.assertEqual(obj[0], test_float)
        # Worth noting that scalar, numpy floats come back
        # as scalar, built-in floats in a list

    def test_float_32_array(self):
        test_float = np.array([1.0, 2, 3.14, 7.5], dtype=np.float32)
        obj_as_bytestring = (b'[$D#U\x04'
                          b'\x00\x00\x00\x00\x00\x00\xf0\x3f'
                          b'\x00\x00\x00\x00\x00\x00\x00\x40'
                          b'\x00\x00\x00\x60\xb8\x1e\x09\x40'
                          b'\x00\x00\x00\x00\x00\x00\x1e\x40')
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, np.ndarray)
        # Again, within floating-point error at 32-bit
        self.assertTrue(all(np.abs(test_float - obj) < 1e-6))

    def test_float_64_array(self):
        test_float = np.array([1.0, 2, 3.14, 7.5], dtype=np.float64)
        obj_as_bytestring = (b'[$D#U\x04'
                             b'\x00\x00\x00\x00\x00\x00\xf0\x3f'
                             b'\x00\x00\x00\x00\x00\x00\x00\x40'
                             b'\x1f\x85\xeb\x51\xb8\x1e\x09\x40'
                             b'\x00\x00\x00\x00\x00\x00\x1e\x40')
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertTrue(np.array_equal(test_float, obj))

    def test_float_32_matrix(self):
        test_float = np.array([[1.0, 2], [3.14, 7.5]], dtype=np.float32)
        obj_as_bytestring = (b'[$D#[$U#U\x02\x02\x02'
                          b'\x00\x00\x00\x00\x00\x00\xf0\x3f'
                          b'\x00\x00\x00\x60\xb8\x1e\x09\x40'
                          b'\x00\x00\x00\x00\x00\x00\x00\x40'
                          b'\x00\x00\x00\x00\x00\x00\x1e\x40')
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, np.ndarray)
        self.assertTrue(obj.shape == (2,2))
        self.assertTrue((np.abs(test_float - obj) < 1e-6).all())

    def test_float_64_matrix(self):
        test_float = np.array([[1.0, 2], [3.14, 7.5]], dtype=np.float64)
        obj_as_bytestring = (b'[$D#[$U#U\x02\x02\x02'
                             b'\x00\x00\x00\x00\x00\x00\xf0\x3f'
                             b'\x1f\x85\xeb\x51\xb8\x1e\x09\x40'
                             b'\x00\x00\x00\x00\x00\x00\x00\x40'
                             b'\x00\x00\x00\x00\x00\x00\x1e\x40')
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, np.ndarray)
        self.assertTrue(obj.shape == (2,2))
        self.assertTrue(np.array_equal(test_float, obj))

    def test_integer_matrix(self):
        test_ndarray = np.array([[0, 1], [10, 2**9]])
        obj_as_bytestring = (b'[$I#[$U#U\x02\x02\x02'
                             b'\x00\x00\x00\n\x00\x01\x02\x00')
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, np.ndarray)
        self.assertTrue(obj.shape == (2,2))
        self.assertTrue(np.array_equal(test_ndarray, obj))

    def test_inf_ndarray(self):
        # if Infs are in an NDarray, Numpy handles the conversion
        # for us, no special logic required
        test_ndarray = np.array([0, np.inf, -np.inf, 2**7])
        obj_as_bytestring = (b'[$D#U\x04'
                             b'\x00\x00\x00\x00\x00\x00\x00\x00'
                             b'\x00\x00\x00\x00\x00\x00\xf0\x7f'
                             b'\x00\x00\x00\x00\x00\x00\xf0\xff'
                             b'\x00\x00\x00\x00\x00\x00\x60\x40')
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, np.ndarray)
        self.assertTrue(obj.shape == (4,))
        self.assertTrue(np.array_equal(test_ndarray, obj))

    # TODO: When we get to NumPy v1.19, array_equal has 'equal_nan' option
    # - use that for this test
    def test_nan_ndarray(self):
        test_ndarray = np.array([0, np.NaN, np.NaN, 2**7])
        obj_as_bytestring = (b'[$D#U\x04'
                             b'\x00\x00\x00\x00\x00\x00\x00\x00'
                             b'\x00\x00\x00\x00\x00\x00\xf8\x7f'
                             b'\x00\x00\x00\x00\x00\x00\xf8\x7f'
                             b'\x00\x00\x00\x00\x00\x00\x60\x40')
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, np.ndarray)
        self.assertTrue(obj.shape == (4,))
        self.assertEqual(test_ndarray[0], obj[0])
        self.assertEqual(test_ndarray[3], obj[3])
        self.assertTrue(np.isnan(obj[1]))
        self.assertTrue(np.isnan(obj[2]))

    def test_builtin_scalar_int(self):
        test_scalar = 120
        obj_as_bytestring = b'[Ux]'
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, list)
        self.assertEqual(obj[0], test_scalar)

    def test_builtin_scalar_int_with_name(self):
        test_scalar = 320
        obj_as_bytestring = b'{U\x08int_nameI\x01\x40}'
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, dict)
        self.assertEqual(obj['int_name'], test_scalar)

    def test_builtin_scalar_float(self):
        test_scalar = 3.14159
        obj_as_bytestring = b'[D\x6e\x86\x1b\xf0\xf9\x21\x09\x40]'
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, list)
        self.assertEqual(obj[0], test_scalar)

    def test_math_scalar_inf(self):
        test_scalar = math.inf
        obj_as_bytestring = b'[D\x00\x00\x00\x00\x00\x00\xf0\x7f]'
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, list)
        self.assertEqual(obj[0], test_scalar)

    def test_math_scalar_nan(self):
        # There are multiple acceptable byte sequences for NaN
        # Python prefers this one (below), and Matlab interprets it correctly
        # test_scalar = math.nan
        obj_as_bytestring = b'[D\x00\x00\x00\x00\x00\x00\xf8\x7f]'
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, list)
        self.assertTrue(np.isnan(obj[0]))

    def test_scientific_notation(self):
        test_scalar = 1e-100
        obj_as_bytestring = b'[D\x30\x05\x8e\xe4\x2e\xff\x2b\x2b]'
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, list)
        self.assertEqual(obj[0], test_scalar)

        test_scalar = 1e-5
        obj_as_bytestring = b'[D\xf1\x68\xe3\x88\xb5\xf8\xe4\x3e]'
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, list)
        self.assertEqual(obj[0], test_scalar)

        test_scalar = 1e5
        obj_as_bytestring = b'[D\x00\x00\x00\x00\x00\x6a\xf8\x40]'
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, list)
        self.assertEqual(obj[0], test_scalar)

        test_scalar = 1e100
        obj_as_bytestring = b'[D\x7d\xc3\x94\x25\xad\x49\xb2\x54]'
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, list)
        self.assertEqual(obj[0], test_scalar)

    def test_dict(self):
        test_dict = dict()
        test_dict['key'] = 'value'
        obj_as_bytestring = b'{U\x03keySU\x05value}'
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, dict)
        self.assertEqual(obj['key'], 'value')

    def test_dict_with_name(self):
        test_dict = dict()
        test_dict['key'] = 'value'
        obj_as_bytestring = b'{U\x09dict_name{U\x03keySU\x05value}}'
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertIsInstance(obj, dict)
        self.assertIsInstance(obj['dict_name'], dict)
        self.assertEqual(obj['dict_name']['key'], 'value')

    def test_long_list(self):
        # I'm not writing out all 527 bytes of the correct byte string by hand,
        # So this one test gets to be partially dependent on save_ubjson
        test_list = np.array(range(0, 260))
        obj_as_bytestring = save_ubjson(rootname='', obj=test_list)
        obj = load_ubjson(input=obj_as_bytestring)
        self.assertTrue(all(test_list == obj))


if __name__ == '__main__':
    unittest.main()
