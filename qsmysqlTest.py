from qsmysql import QSMySQL
import os
import sys


qsm = QSMySQL()
qsm.db = 'optodb_dev'
qsm.host = 'brubeck.qstatebio.local'
qsm.port = 3306
qsm.user = 'litminer'
qsm.password = 'litminer'
qsm.connect()
c = qsm.cursor

rows = qsm.select(fields=['experiment_id','p.protocol_id','subprotocol_id'],tables=['experiment e','protocol p','subprotocol sp'],joins=['e.protocol_id=p.protocol_id','p.protocol_id=sp.protocol_id'],where_data={'experiment_id':28},order_data={'subprotocol_id':'ASC'})
for row in rows:
    print(row)
    
          

type_id = qsm.get_object_id('subprotocol_type','ramp')
print("The epoch_type_id for ramp is {}".format(str(type_id)))
