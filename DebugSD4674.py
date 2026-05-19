from compound_plate import CompoundPlate
#from compound_plate import get

cp = CompoundPlate(oracle_user='readonly', oracle_password='readonly')

cp.get_compound_plates(cell_plate_barcodes=['FF60171','FF60170'])
#cp.get_compound_plates(cell_plate_barcodes=['FF60170'])
#cp.get_compound_plates(cell_plate_barcodes=['FF60171'])

#"""
#compound_ids = ['asdf', 'cat']
#sql = """SELECT object_supplier_object_id,object_supplier_batchref,corp_id,batch_num
#           FROM chemreg.chemreg_batch
#          WHERE corp_id in ('""" + "','".join(compound_ids) + "')"
#print(sql)"""
