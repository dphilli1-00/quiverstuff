#!/usr/bin/env
import sys
from qsmysql import get_qsmysql
import aqc_tests

def aqc_manager(assay_name):
    """
        Manager which calls each individual assay test.
        Call is from the terminal as:
            "  python aqc_manager.py 'assay_name'  "
    """

    # get a QSM cursor for auto_qc
    qsm = get_qsmysql(schema='auto_qc',instance='prod')
    c = qsm.cursor

    # retrieve test group via assay name (this will give us all tests per group per assay)
    sql = "SELECT distinct assay_id FROM assay where name = '{}'".format(assay_name)
    c.execute(sql)
    assay_id = c.fetchone()

    # retrieve test group via assay name (this will give us all tests per group per assay)
    sql = "SELECT distinct a.assay_id, test_fxn_name, t.test_id FROM assay a JOIN test_group tg ON a.assay_id = tg.assay_id JOIN test_test_group_bridge ttgb ON tg.test_group_id = ttgb.test_group_id JOIN test t ON ttgb.test_id = t.test_id WHERE a.NAME = '{}' AND t.active = 1".format(assay_name)
    c.execute(sql)
    all_rows = c.fetchall()



    fail_aqc = {}
    # 1) Remove all records from fail_aqc log which are not currently failing for this assay_id/test/assay_result_id
    sql = "DELETE FROM fail_aqc WHERE assay_id=%s".format(assay_id)
    c.execute(sql,(assay_id,))
    c.connection.commit()

    # loop calling each test
    for assay_id,test_fxn_name,test_id in all_rows:
        test_fxn = getattr(aqc_tests, test_fxn_name)
        assay_result_id_failure = test_fxn(assay_id)

        # 2) Insert any new failures
        for ar_id_failure in assay_result_id_failure:
            id = qsm.insert('fail_aqc', insert_data={'assay_result_id':ar_id_failure, 'assay_id':assay_id, 'test_id':test_id, 'failure_msg':'failed '+test_fxn_name})
        qsm.cursor.connection.commit()
        fail_aqc[test_fxn_name] = assay_result_id_failure


    # flag records in assaydb.assay_result as fail_aqc = 1 for this list of assay_result_ids
    # get a QSM cursor for assaydb
    qsm = get_qsmysql(schema='assaydb',instance='prod')
    c = qsm.cursor
    sql = "UPDATE assay_result SET fail_aqc=0 WHERE assay_id={}".format(assay_id) # reset failures for assay to "pass"
    c.execute(sql)
    c.connection.commit()

    # purposely breaking into loop over tests to break up batch of updates (for very large failure sets)
    for test_name in fail_aqc:
        in_string = "(" + ','.join(str(v) for v in fail_aqc[test_name]) + ")"
        sql = "UPDATE assay_result SET fail_aqc=1 WHERE assay_result_id IN {}".format(in_string) # update with curr assay fails
        c.execute(sql)
        c.connection.commit()


if __name__ == "__main__":
    assay_name = sys.argv[1]
    # assay_name = 'TSC2 CRISPR KO HTS (5 uM)'  # for debugging
    aqc_manager(assay_name)
