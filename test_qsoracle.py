import unittest
import qsoracle


class TestQSOracle(unittest.TestCase):
    # Test Cases
    def test_qsoracle_credentials(self):
        # If you have the credentials file set up correctly, this should succeed
        qso = qsoracle.QSOracle()
        qso.connect()
        
    def test_qsoracle_query(self):
        qso = qsoracle.QSOracle()
        qso.connect()
        cursor = qso.cursor
        cursor.execute("select count(*) from chemreg.chemreg_batch")
        result = cursor.fetchall()
        count = result[0][0]
        print(count)
        # Assumption: This table grows and doesn't shrink
        # This test case passed on 2020-07-17
        self.assertGreater(count, 325531)

if __name__ == '__main__':
    unittest.main()