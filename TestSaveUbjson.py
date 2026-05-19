import math
import numpy as np
import unittest
from SaveUbjson import save_ubjson


"""Results produced by test cases within match what is produced
by the matlab implementation of saveubjson unless otherwise 
specified (there are exceptions)"""
class TestSaveUbjson(unittest.TestCase):
    # Test Cases
    # Note that because of what appears to be a bug in the Matlab logic,
    # this test case produces a different answer in Matlab vs. Python.
    # The difference comes down to type - Matlab is unable to identify 
    # elements of an array as uint8 ('U') and assigns them int16 'I'
    # instead, also upgrading them to two bytes per number
    def test_integer_array_uint8(self):
        test_ndarray = np.array([0, 1, 10, 2**7])
        correct_answer = b'[$U#U\x04\x00\x01\n\x80'
        txt = save_ubjson(rootname='', obj=test_ndarray)
        self.assertEqual(txt, correct_answer)

    def test_integer_array_int8(self):
        test_ndarray = np.array([0, 1, -10, 2**6])
        correct_answer = b'[$i#U\x04\x00\x01\xf6\x40'
        txt = save_ubjson(rootname='', obj=test_ndarray)
        self.assertEqual(txt, correct_answer)

    def test_integer_array_int16(self):
        test_ndarray = np.array([0, 1, 10, 2**9])
        correct_answer = b'[$I#U\x04\x00\x00\x00\x01\x00\n\x02\x00'
        txt = save_ubjson(rootname='', obj=test_ndarray)
        self.assertEqual(txt, correct_answer)

    def test_integer_array_int16_with_name(self):
        test_ndarray = np.array([0, 1, 10, 2**9])
        correct_answer = b'{U\x0aarray_name[$I#U\x04\x00\x00\x00\x01\x00\x0a\x02\x00}'
        txt = save_ubjson(rootname='array_name', obj=test_ndarray)
        self.assertEqual(txt, correct_answer)

    def test_integer_array_int32(self):
        test_ndarray = np.array([0, 1, 10, 2**30])
        correct_answer = (b'[$l#U\x04'
                          b'\x00\x00\x00\x00\x00\x00\x00\x01'
                          b'\x00\x00\x00\n\x40\x00\x00\x00')
        txt = save_ubjson(rootname='', obj=test_ndarray)
        self.assertEqual(txt, correct_answer)

    def test_integer_array_int64(self):
        test_ndarray = np.array([0, 1, 10, 2**50])
        correct_answer = (b'[$L#U\x04'
                          b'\x00\x00\x00\x00\x00\x00\x00\x00'
                          b'\x00\x00\x00\x00\x00\x00\x00\x01'
                          b'\x00\x00\x00\x00\x00\x00\x00\n'
                          b'\x00\x04\x00\x00\x00\x00\x00\x00')
        txt = save_ubjson(rootname='', obj=test_ndarray)
        self.assertEqual(txt, correct_answer)

    def test_ndarray_logical(self):
        test_ndarray = np.array([True, False, True, False])
        correct_answer = (b'[$U#[$l#U\x02'
                          b'\x00\x00\x00\x01\x00\x00\x00\x04'
                          b'\x01\x00\x01\x00')
        txt = save_ubjson(rootname='', obj=test_ndarray)
        self.assertEqual(txt, correct_answer)

    def test_ndarray_logical_matrix(self):
        test_ndarray = np.array([[True, False, False], [True, False, False]])
        correct_answer = (b'[$U#[$l#U\x02'
                          b'\x00\x00\x00\x02\x00\x00\x00\x03'
                          b'\x01\x01\x00\x00\x00\x00')
        txt = save_ubjson(rootname='', obj=test_ndarray)
        self.assertEqual(txt, correct_answer)

    # Note: Because of what I think is a logic error in the Matlab code,
    # this test produces a different result. see test_integer_array_uint8.
    # From simple testing, it does appear that Matlab will correctly 
    # interpret these strings.
    def test_list_uint8(self):
        test_list = [0, 1, 10, 2**7]
        correct_answer = b'[[U\x00][U\x01][U\n][U\x80]]'
        txt = save_ubjson(rootname='', obj=test_list)
        self.assertEqual(txt, correct_answer)

    def test_list_uint8_with_name(self):
        test_list = [0, 1, 10, 2**7]
        correct_answer = b'{U\x0aempty_name[[U\x00][U\x01][U\x0a][U\x80]]}'
        txt = save_ubjson(rootname='empty_name', obj=test_list)
        self.assertEqual(txt, correct_answer)

    def test_list_float(self):
        # This test case also includes the uint8 / int16 divergence present
        # in the integer ndarray test cases
        test_list = [0.1, 1.2, 7.5, 2**7]
        correct_answer = (b'[[D\x9a\x99\x99\x99\x99\x99\xb9\x3f]'
                          b'[D\x33\x33\x33\x33\x33\x33\xf3\x3f]'
                          b'[D\x00\x00\x00\x00\x00\x00\x1e\x40]'
                          b'[U\x80]]')
        txt = save_ubjson(rootname='', obj=test_list)
        self.assertEqual(txt, correct_answer)

    def test_list_logical(self):
        test_list = [False, True, True, False]
        correct_answer = b'[FTTF]'
        txt = save_ubjson(rootname='', obj=test_list)
        self.assertEqual(txt, correct_answer)

    def test_string(self):
        test_string = 'asDf'
        correct_answer = b'SU\x04asDf'
        txt = save_ubjson(rootname='', obj=test_string)
        self.assertEqual(txt, correct_answer)

    def test_empty_string(self):
        test_string = ""
        correct_answer = b'SU\x00'
        txt = save_ubjson(rootname='', obj=test_string)
        self.assertEqual(txt, correct_answer)

    def test_single_char(self):
        test_string = "A"
        correct_answer = b'CA'
        txt = save_ubjson(rootname='', obj=test_string)
        self.assertEqual(txt, correct_answer)

    def test_string_with_name(self):
        test_string = "The Rain in Spain"
        correct_answer = b'{U\x0btest_stringSU\x11The Rain in Spain}'
        txt = save_ubjson(rootname='test_string', obj=test_string)
        self.assertEqual(txt, correct_answer)

    # This example may also expose a difference b/t the two versions
    # Python treats \t, \n, etc. as single characters - Matlab treats
    # them as two for most purposes until they're 'printed'. There's one
    # additional wrinkle - \t and \n show up _twice_ in this byte string,
    # once each as characters and the other time as _length_ specifiers
    # (for elem_twoo and ELEM_THREE). In Matlab's implementation, the length
    # specifiers count as one character, the contents count as two.
    def test_list_string(self):
        test_string = ['elemOne', 'elem_twoo', 'ELEM_THREE', '\n\t\\']
        correct_answer = b'[SU\x07elemOneSU\telem_twooSU\nELEM_THREESU\x03\n\t\\]'
        txt = save_ubjson(rootname='', obj=test_string)
        self.assertEqual(txt, correct_answer)

    def test_empty_ndarray(self):
        test_array = np.array([])
        correct_answer = b'Z'
        txt = save_ubjson(rootname='', obj=test_array)
        self.assertEqual(txt, correct_answer)

    def test_empty_ndarray_with_name(self):
        test_array = np.array([])
        correct_answer = b'{U\x0aempty_nameZ}'
        txt = save_ubjson(rootname='empty_name', obj=test_array)
        self.assertEqual(txt, correct_answer)

    def test_empty_list(self):
        test_list = []
        correct_answer = b'Z'
        txt = save_ubjson(rootname='', obj=test_list)
        self.assertEqual(txt, correct_answer)

    def test_empty_list_with_name(self):
        test_list = []
        correct_answer = b'{U\x0aempty_nameZ}'
        txt = save_ubjson(rootname='empty_name', obj=test_list)
        self.assertEqual(txt, correct_answer)

    def test_scalar_float_builtin(self):
        # Gets interpreted as float64
        test_float = 3.14
        correct_answer = b'[D\x1f\x85\xebQ\xb8\x1e\t@]'
        txt = save_ubjson(rootname='', obj=test_float)
        self.assertEqual(txt, correct_answer)

    def test_scalar_float_numpy_32(self):
        test_float = np.array(3.14, dtype=np.float32)
        correct_answer = b'[d\xc3\xf5H@]'
        txt = save_ubjson(rootname='', obj=test_float)
        self.assertEqual(txt, correct_answer)

    def test_scalar_float_numpy_64(self):
        test_float = np.array(3.14, dtype=np.float64)
        correct_answer = b'[D\x1f\x85\xebQ\xb8\x1e\t@]'
        txt = save_ubjson(rootname='', obj=test_float)
        self.assertEqual(txt, correct_answer)

    # matdata2ubjson makes a simplifying assumption that all floating
    # point arrays are double-precision, so the float32 array will have
    # a similar encoding to the float64 array. Superficially it *should*
    # be identical, but the single-precision floating point representation
    # of these numbers actually isn't identical to the double-precision.
    def test_float_32_array(self):
        test_float = np.array([1.0, 2, 3.14, 7.5], dtype=np.float32)
        correct_answer = (b'[$D#U\x04'
                          b'\x00\x00\x00\x00\x00\x00\xf0\x3f'
                          b'\x00\x00\x00\x00\x00\x00\x00\x40'
                          b'\x00\x00\x00\x60\xb8\x1e\x09\x40'
                          b'\x00\x00\x00\x00\x00\x00\x1e\x40')
        txt = save_ubjson(rootname='', obj=test_float)
        self.assertEqual(txt, correct_answer)

    def test_float_64_array(self):
        test_float = np.array([1.0, 2, 3.14, 7.5], dtype=np.float64)
        correct_answer = (b'[$D#U\x04'
                          b'\x00\x00\x00\x00\x00\x00\xf0\x3f'
                          b'\x00\x00\x00\x00\x00\x00\x00\x40'
                          b'\x1f\x85\xeb\x51\xb8\x1e\x09\x40'
                          b'\x00\x00\x00\x00\x00\x00\x1e\x40')
        txt = save_ubjson(rootname='', obj=test_float)
        self.assertEqual(txt, correct_answer)

    def test_float_32_matrix(self):
        test_float = np.array([[1.0, 2], [3.14, 7.5]], dtype=np.float32)
        correct_answer = (b'[$D#[$U#U\x02\x02\x02'
                          b'\x00\x00\x00\x00\x00\x00\xf0\x3f'
                          b'\x00\x00\x00\x60\xb8\x1e\x09\x40'
                          b'\x00\x00\x00\x00\x00\x00\x00\x40'
                          b'\x00\x00\x00\x00\x00\x00\x1e\x40')
        txt = save_ubjson(rootname='', obj=test_float)
        self.assertEqual(txt, correct_answer)

    def test_float_64_matrix(self):
        test_float = np.array([[1.0, 2], [3.14, 7.5]], dtype=np.float64)
        correct_answer = (b'[$D#[$U#U\x02\x02\x02'
                          b'\x00\x00\x00\x00\x00\x00\xf0\x3f'
                          b'\x1f\x85\xeb\x51\xb8\x1e\x09\x40'
                          b'\x00\x00\x00\x00\x00\x00\x00\x40'
                          b'\x00\x00\x00\x00\x00\x00\x1e\x40')
        txt = save_ubjson(rootname='', obj=test_float)
        self.assertEqual(txt, correct_answer)

    def test_integer_matrix(self):
        test_ndarray = np.array([[0, 1], [10, 2**9]])
        correct_answer = (b'[$I#[$U#U\x02\x02\x02'
                          b'\x00\x00\x00\n\x00\x01\x02\x00')
        txt = save_ubjson(rootname='', obj=test_ndarray)
        self.assertEqual(txt, correct_answer)

    def test_inf_ndarray(self):
        # if Infs are in an NDarray, Numpy handles the conversion
        # for us, no special logic required
        test_ndarray = np.array([0, np.inf, -np.inf, 2**7])
        correct_answer = (b'[$D#U\x04'
                          b'\x00\x00\x00\x00\x00\x00\x00\x00'
                          b'\x00\x00\x00\x00\x00\x00\xf0\x7f'
                          b'\x00\x00\x00\x00\x00\x00\xf0\xff'
                          b'\x00\x00\x00\x00\x00\x00\x60\x40')
        txt = save_ubjson(rootname='', obj=test_ndarray)
        self.assertEqual(txt, correct_answer)

    def test_nan_ndarray(self):
        # if Infs are in an NDarray, Numpy handles the conversion
        # for us, no special logic required
        test_ndarray = np.array([0, np.NaN, np.NaN, 2**7])
        correct_answer = (b'[$D#U\x04'
                          b'\x00\x00\x00\x00\x00\x00\x00\x00'
                          b'\x00\x00\x00\x00\x00\x00\xf8\x7f'
                          b'\x00\x00\x00\x00\x00\x00\xf8\x7f'
                          b'\x00\x00\x00\x00\x00\x00\x60\x40')
        txt = save_ubjson(rootname='', obj=test_ndarray)
        self.assertEqual(txt, correct_answer)

    def test_builtin_scalar_int(self):
        test_scalar = 120
        correct_answer = b'[Ux]'
        txt = save_ubjson(rootname='', obj=test_scalar)
        self.assertEqual(txt, correct_answer)

    def test_builtin_scalar_int_with_name(self):
        test_scalar = 320
        correct_answer = b'{U\x08int_nameI\x01\x40}'
        txt = save_ubjson(rootname='int_name', obj=test_scalar)
        self.assertEqual(txt, correct_answer)

    def test_builtin_scalar_float(self):
        test_scalar = 3.14159
        correct_answer = b'[D\x6e\x86\x1b\xf0\xf9\x21\x09\x40]'
        txt = save_ubjson(rootname='', obj=test_scalar)
        self.assertEqual(txt, correct_answer)

    def test_math_scalar_inf(self):
        test_scalar = math.inf
        correct_answer = b'[D\x00\x00\x00\x00\x00\x00\xf0\x7f]'
        txt = save_ubjson(rootname='', obj=test_scalar)
        self.assertEqual(txt, correct_answer)

    def test_math_scalar_nan(self):
        # There are multiple acceptable byte sequences for NaN
        # Python prefers this one (below), and Matlab interprets it correctly
        test_scalar = math.nan
        correct_answer = b'[D\x00\x00\x00\x00\x00\x00\xf8\x7f]'
        txt = save_ubjson(rootname='', obj=test_scalar)
        self.assertEqual(txt, correct_answer)

    def test_scientific_notation(self):
        test_scalar = 1e-100
        correct_answer = b'[D\x30\x05\x8e\xe4\x2e\xff\x2b\x2b]'
        txt = save_ubjson(rootname='', obj=test_scalar)
        self.assertEqual(txt, correct_answer)
        test_scalar = 1e-5
        correct_answer = b'[D\xf1\x68\xe3\x88\xb5\xf8\xe4\x3e]'
        txt = save_ubjson(rootname='', obj=test_scalar)
        self.assertEqual(txt, correct_answer)
        # Okay, I'm actually glad we tested this, it exposed a new
        # difference! NumPy handles scientific notation slightly 
        # differently than other integers:
        # np.array(10000).dtype == np.dtype('int64)
        # np.array(1e5).dtype == np.dtype('float64)
        # Matlab handles scientific notation like this as integers,
        # so the two systems will diverge a bit as Python will treat
        # them as floats.
        test_scalar = 1e5
        correct_answer = b'[D\x00\x00\x00\x00\x00\x6a\xf8\x40]'
        txt = save_ubjson(rootname='', obj=test_scalar)
        self.assertEqual(txt, correct_answer)
        test_scalar = 1e100
        correct_answer = b'[D\x7d\xc3\x94\x25\xad\x49\xb2\x54]'
        txt = save_ubjson(rootname='', obj=test_scalar)
        self.assertEqual(txt, correct_answer)

    def test_dict(self):
        test_dict = dict()
        test_dict['key'] = 'value'
        correct_answer = b'{U\x03keySU\x05value}'
        txt = save_ubjson(rootname='', obj=test_dict)
        self.assertEqual(txt, correct_answer)

    def test_dict_with_name(self):
        test_dict = dict()
        test_dict['key'] = 'value'
        correct_answer = b'{U\x09dict_name{U\x03keySU\x05value}}'
        txt = save_ubjson(rootname='dict_name', obj=test_dict)
        self.assertEqual(txt, correct_answer)

    def test_dict_with_none_value(self):
        test_dict = dict()
        test_dict['key'] = None
        correct_answer = b'{U\x03keyZ}'
        txt = save_ubjson(rootname='', obj=test_dict)
        self.assertEqual(txt, correct_answer)

    def test_long_list(self):
        # I'm not writing out all 527 bytes of the correct answer by hand
        # The spec at the front is the part that touched unique code, and
        # I'm checking the end just to make sure
        test_list = np.array(range(0, 260))
        correct_answer_first_thirteen = b'[$I#I\x01\x04\x00\x00\x00\x01\x00\x02'
        correct_answer_last_twelve = b'\x00\xfe\x00\xff\x01\x00\x01\x01\x01\x02\x01\x03'
        txt = save_ubjson(rootname='', obj=test_list)
        self.assertEqual(txt[0:13], correct_answer_first_thirteen)
        self.assertEqual(txt[-12:], correct_answer_last_twelve)

    # def test_nested_lists(self):
    #     # see note in cell2ubjson / list2ubjson
    #     test_list = [[1, 'a'], ['cat', 1.4], [True, 5]]
    #     txt = save_ubjson(rootname='', obj=test_list)


if __name__ == '__main__':
    unittest.main()

