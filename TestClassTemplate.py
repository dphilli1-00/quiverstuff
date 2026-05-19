import unittest

"""Commonly-used assert methods provided by unittest:
assertEqual(a, b)
assertNotEqual(a, b)
assertTrue(x)
assertFalse(x)
assertIs(a, b)
assertIsNot(a, b)
assertIsNone(x)
assertIsNotNone(x)
assertIn(a, b)
assertNotIn(a, b)
assertIsInstance(a, b)
assertNotIsInstance(a, b)

Full docs here: 
https://docs.python.org/3/library/unittest.html
"""

class TestClassTemplate(unittest.TestCase):
    # Support methods
    def setUp(self):
        # Method called immediately before each test case
        pass 

    def tearDown(self):
        # Method called immediately after each test case
        # Gets called even if test fails, but not if setUp() fails
        pass 

    @classmethod
    def setUpClass(self):
        # Method called once before all test cases
        pass 

    @classmethod
    def tearDownClass(self):
        # Method called once after all test cases
        pass 

    # Test Cases
    def test_upper(self):
        self.assertEqual('foo'.upper(), 'FOO')

    def test_isupper(self):
        self.assertTrue('FOO'.isupper())
        self.assertFalse('Foo'.isupper())

    def test_split(self):
        s = 'hello world'
        self.assertEqual(s.split(), ['hello', 'world'])
        # check that s.split fails when the separator is not a string
        with self.assertRaises(TypeError):
            s.split(2)

if __name__ == '__main__':
    unittest.main()