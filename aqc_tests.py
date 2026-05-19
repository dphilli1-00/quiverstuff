#!/usr/bin/env
from qsmysql import get_qsmysql

"""
    This script is a library of auto_qc tests.  Each test is a function which is called by aqc_manager and managed by 
    the auto_qc database.
    
    Relevant tables in auto_qc:  assay(view), test_group, test, test_to_test_group_bridge, fail_aqc (report)
"""


db_schema = 'assaydb'
db_instance = 'prod'

def aqc_snr_zscore_min(assay_id):
    """
        Sample Test: Upper threshold for snr_zscore = 2. If > 2 then it does not pass this test.
        Returns list of assay_result_id's
    """

    # get a QSM cursor
    qsm = get_qsmysql(schema=db_schema,instance=db_instance)
    c = qsm.cursor

    # sql query to retrieve the readout for the set of records being tested
    sql = "select readout_id from readout where name = 'snr_zscore'"
    c.execute(sql)
    readout_id = c.fetchone()[0]  # should be only 1 readout (possibly more than one for more general tests?)

    # query to run test. Anything with a ZScore > 2 is returned as 'problematic' and added to the list of failures
    sql = "select assay_result_id from assay_result where result_value > 10 and readout_id = {} and assay_id = {}".format(readout_id, assay_id)
    c.execute(sql)
    failed_assay_result_ids = c.fetchall()

    # convert the sql response from a tuple of tuples to a tuple of integers to return to aqc_manager (caller)
    failed_assay_result_ids = [x[0] for x in failed_assay_result_ids]

    return failed_assay_result_ids


def aqc_cells_per_group_min(assay_id, min_cells_per_group=75):
    """
        Test: For the UCB screen, we had to have 75 spiking sources per well to pass QC
        Returns list of assay_result_id's
    """

    # get a QSM cursor
    qsm = get_qsmysql(schema=db_schema,instance=db_instance)
    c = qsm.cursor

    # sql query to retrieve the readout for the set of records being tested
    # Should be readout_id = 69
    sql = "SELECT readout_id FROM readout WHERE name = 'cellsPerGroup'"
    c.execute(sql)
    readout_id = c.fetchone()[0]  # should be only 1 readout (possibly more than one for more general tests?)

    # query to run test. Anything with cellsPerGroup < 75 is returned as 'problematic' and added to the list of failures
    sql = """SELECT assay_result_id 
               FROM assay_result 
              WHERE result_value < {} and readout_id = {} and assay_id = {}
          """.format(min_cells_per_group, readout_id, assay_id)
    c.execute(sql)
    failed_assay_result_ids = c.fetchall()

    # convert the sql response from a tuple of tuples to a tuple of integers to return to aqc_manager (caller)
    failed_assay_result_ids = [x[0] for x in failed_assay_result_ids]

    return failed_assay_result_ids
