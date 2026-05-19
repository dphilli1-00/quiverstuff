from compound_plate import CompoundPlate
from qsmysql import get_qsmysql
import logging
import unittest


logging.basicConfig(level=logging.INFO,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s')

class TestCompoundPlate(unittest.TestCase):

    def test_compound_plate(self):
        qsms = get_qsmysql(schema='phtsp', instance='prod')
        qsms.connect()
        c = qsms.cursor
        sql = "select barcode from compound_plate where barcode = 'UCB-HT00589-6' and (deprecated is null or deprecated = 0) limit 1000"
        c.execute(sql)
        all_rows = c.fetchall()
        self.assertIsInstance(all_rows, tuple)
        self.assertEqual(len(all_rows), 1)
        
        barcodes = []
        for row in all_rows:
            (barcode,) = row
            barcodes.append(barcode)
        self.assertIsInstance(barcodes, list)
        self.assertEqual(len(barcodes), 1)
        self.assertEqual(barcodes[0], 'UCB-HT00589-6')
        
        try:
            print(barcodes)
            cp = CompoundPlate()
            print(cp.qsms)
            plates = cp.get_compound_plates(compound_plate_barcodes=barcodes)
            for plate in plates:
                cp = plate
                wells = cp.wells
                compound_ids = []
                for well in wells:
                    it = well.__repl__()
                    compound_ids.append(it.compound_id)
                    print(it)

            # I just picked a random subset of compounds from this plate to check for
            self.assertIn('QS0053404', compound_ids)
            self.assertIn('QS0053711', compound_ids)
            self.assertIn('QS0055253', compound_ids)
            self.assertIn('QS0090824', compound_ids)
            self.assertIn('QS0091288', compound_ids)
        except:
            raise

    def test_compound_plate_with_multiple_cell_plate_barcodes(self):
        """SD-4674 revealed that when multiple cell plates use the same
        compound plate, CompoundPlate had trouble because it tried to infer
        backwards from compound plates to cell plates and couldn't resolve
        the multiple results. That was fixed, and this should test that fix
        """
        cp = CompoundPlate()
        plates = cp.get_compound_plates(cell_plate_barcodes=['FF60170', 'FF60171'])
        compound_ids = []
        for plate in plates:
            print("")
            print(plate.cell_plate_barcode)
            wells = plate.wells
            for well in wells:
                it = well.__repl__()
                compound_ids.append(it.compound_id)
                print(it)


        self.assertIn('QS0211539', compound_ids)
        self.assertIn('QS0318070', compound_ids)
        self.assertIn('QS0090286', compound_ids)
        self.assertIn('QS0321778', compound_ids)
        self.assertIn('QS0321735', compound_ids)



if __name__ == '__main__':
    unittest.main()