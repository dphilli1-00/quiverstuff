from qsmysql import get_qsmysql
import os
import time
import datetime
output_dir = "/mnt/storage/internalData/spotfireData"
import logging



def get_project_id(project):
    qsm = get_qsmysql(schema='cell_culture',instance='prod')
    c = qsm.cursor
    sql = "select project_id from project where name = %s"
    c.execute(sql,(project,))
    row = c.fetchone()
    if row:
        return row[0]
    else:
        return None

def generate_query(qsm,project='UCB'):
    """ Generate a fairly complex query to get a pivot table from assaydb
    """
    project_id = get_project_id(project)
    c = qsm.cursor
    sql = "select distinct r.readout_id,r.name from readout r join assay_result ar on ar.readout_id=r.readout_id join assay a on a.assay_id=ar.assay_id where a.project_id = %s order by name";
    c.execute(sql,(project_id,))
    all_readouts = c.fetchall()
    clauses = []

    headers = ['compound_id','compound_id','batch_id','concentration','compound_plate_barcode','cell_plate_barcode','well_location','operator','screening_plate_contents','screening_well_contents','a.assay_id','assay_date','concentration_units']
    result_headers = []
    query = "select " + ",".join(headers) + ","
    for row in all_readouts:
        readout_id,name = row
        clause = "avg(if(r.name = '{0}',result_value,null)) as {0}".format(name)
        clauses.append(clause)
        headers.append(name)
        result_headers.append(name)

    query += ", ".join(clauses)
    query += " from assay_result ar join assay a on a.assay_id = ar.assay_id join readout r on r.readout_id=ar.readout_id where project_id = {} group by compound_id,batch_id,concentration,cell_plate_barcode, well_location order by cell_plate_barcode,well_location".format(project_id)

#    print(query)
    return query,result_headers

def get_object_batch_id(row):
    if row['screening_well_contents'] == 'positive':
        return 'MAX'
    elif row['screening_well_contents'] == 'negative':
        return 'MIN'
    elif row['compound_id'] == 'XE-991':
        return 'CTRL1'
    elif row['compound_id'] == 'Torin-1':
        return 'CTRL2'
    elif row['compound_id'].startswith('QS'):
        return row['compound_id']

def get_object_batch_ref(row):
    if row['compound_id'].startswith('QS'):
        return 'QS_BATCH_01'
    else:
        return 'CTRL'

def get_format(row):
    if row['screening_plate_contents'] == 'sentinel':
        return 'QC96_MAX_MIN_CTRL'
    elif row['screening_plate_contents'] == 'screen':
        return 'ASSAY96_88CPDS_MAX'
    else:
        raise ValueError("Unexpected value {} for screening_plate_contents.".format(row['screening_plate_contents']))

def reformat_row(row=None,result_headers=None):
    columns = ['UCB_Abase_Protocol_ID','Testset_ID','Actual_Start_date','LabNoteBook','Test_Comment','Tester',
               'PlateBarcode','Well_Ref','Structure','Obj_Batch_ID','Obj_Batch_ref','Group','Format',
               'Concentration_uM','drug1ConcentrationUnits','EXPROTID','Loaded_Date']
    if not row:
        return columns
    row['UCB_Abase_Protocol_ID'] = 'QSTATE_HTS_SP01';
    assay_date = row['assay_date']
    row['Testset_ID'] = assay_date.strftime("%y%m%d_Qstate_HTS")
    row['Actual_Start_date'] = assay_date.strftime("%m/%d/%Y")
    row['LabNoteBook'] = "NA"
    row['Test_Comment'] = row['operator']
    row['Tester'] = 'U026640'
    row['PlateBarcode'] = row['compound_plate_barcode']
    row['Well_Ref'] = row['well_location']
    row['Structure'] = row['compound_id']
    row['Obj_Batch_ID'] = get_object_batch_id(row)
    row['Obj_Batch_ref'] = get_object_batch_ref(row)
    row['Group'] = 'LOGISTIC'
    row['Format'] = get_format(row)
    if row['concentration_units'] == 'uM':
        row['Concentration_uM'] = row['concentration']
        row['drug1ConcentrationUnits'] = row['concentration_units']
    else:
        row['Concentration_uM'] = 'ND'
        row['drug1ConcentrationUnits'] = 'ND'

    row['EXPROTID'] = 'QState_TSC2_201.1'
    row['Loaded_Date'] = datetime.datetime.now().strftime("%d%m%y")

    output_row = []
    for column in columns + result_headers:
        if not row[column]:
            logging.info("Missing value for {}".format(column))
            row[column] = ''
        output_row.append(row[column])
    return output_row

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,format='%(asctime)s    %(levelname)s    %(message)s')
    sleep_time = 15*60
    while True:
        all_projects = ['UCB','SPH']
        for project in all_projects:
            output_file = os.path.join(output_dir,"{}.spotfire.txt".format(project))
            temp_file = output_file + ".tmp"
            qsm = get_qsmysql(schema='assaydb',instance='test')
            d = qsm.dict_cursor
            sql,result_headers = generate_query(qsm,project=project)
            logging.warning(sql)
            d.execute(sql)
            all_rows = d.fetchall()
            headers = reformat_row(None)
            headers = headers + result_headers
            with open(temp_file,'w') as f:
                f.write("\t".join([str(x) for x in headers]) + "\n")
                for row in all_rows:
                    row = reformat_row(row,result_headers)
                    f.write("\t".join([str(x) for x in row]) + "\n")
            os.rename(temp_file,output_file)
            logging.info("Completed dump of {} data to {}".format(project,output_file))
        logging.info("Sleeping for {} seconds".format(sleep_time))
        time.sleep(sleep_time)
