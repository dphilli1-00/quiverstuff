from qsmysql import QSMySQL

qsm = QSMySQL()

qsm.connect()
all_rows = qsm.select(['name'],['subprotocol_type'])
for row in all_rows:
    print(row[0])
