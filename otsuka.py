from qsmysql import QSMySQL

qsm = QSMySQL()
qsm.db = "optodb"
qsm.user = "litminer"
qsm.password = "litminer"
qsm.connect()

sql = "select experiment_id from experiment where project_id=5"
qsm.cursor.execute(sql)
all_rows= qsm.cursor.fetchall()
experiment_ids = [row[0] for row in all_rows]
data_by_source = {}
all_fields = {}
for experiment_id in experiment_ids:
    # gather data and store it in data_by_source

    # get experiment metadata
    metadata = None
    sql = "select fov_number,well_number,round_number,genotype,concentration,concentration_units,plate_number,genotype,imaging_start from ((experiment e left join plate p on e.plate_id=p.plate_id) left join well w on w.plate_id = p.plate_id) left join compound_addition ca on ca.experiment_id = e.experiment_id where e.experiment_id=%s and compound_addition_number = 1";
    qsm.dict_cursor.execute(sql,(experiment_id,))
    metadata = qsm.dict_cursor.fetchone()

    # get all source_ids for this experiment
    sql = "select source_id from analysis a, source s where a.analysis_id = s.analysis_id and a.experiment_id = %s";
    qsm.cursor.execute(sql,(experiment_id,))
    all_rows = qsm.cursor.fetchall()
    all_source_ids = []
    for row in all_rows:
        all_source_ids.append(row[0])
    source_count = len(all_source_ids)
    metadata['source_per_fov'] = source_count
    for source_id in all_source_ids:
        if not source_id in data_by_source:
            data_by_source[source_id] = {}
        for field in metadata:
            data_by_source[source_id][field] = metadata[field]
            all_fields[field] = True

    # get source quality params
    sql = "select s.source_id,sqpt.name,property_value from analysis a, source s, source_quality_property sqp, source_quality_property_type sqpt where a.analysis_id=s.analysis_id and s.source_id=sqp.source_id and sqp.source_quality_property_type_id=sqpt.source_quality_property_type_id and a.experiment_id = %s"
    qsm.cursor.execute(sql,(experiment_id,))
    all_rows = qsm.cursor.fetchall()
    for row in all_rows:
        source_id,property,value = row
        if not source_id in data_by_source:
            data_by_source[source_id] = {}
        if property in data_by_source[source_id]:
            raise Exception("Multiple values for {} in source_quality_property for source_id {}?".format(property,source_id))
        data_by_source[source_id][property] = value
        all_fields[field] = True


    # get the various 'flavors' of spike parameter
    
    suffix_to_constraints = {  '' : {'evoked': 0},# spontaneous
                             '_1': {'evoked':1,'e.epoch_type_id': 1},   # evoked,staircase
                             '_2': {'e.epoch_type_id':1}, #staircase, evoked or spontaneous
                             '_3': {'evoked':1,'e.epoch_type_id':2} # ramp, evoked
                             }

    for suffix,constraints in suffix_to_constraints.items():
        sql = "select so.source_id,spt.name,avg(value) from analysis a, source so, spike sk,spike_property sp, spike_property_type spt,epoch e where a.analysis_id=so.analysis_id and so.source_id=sk.source_id and sp.spike_id=sk.spike_id and sk.epoch_id=e.epoch_id and sp.spike_property_type_id=spt.spike_property_type_id and experiment_id = {}".format(experiment_id)
        for column,value in constraints.items():
            sql = sql + " and {} = {} ".format(column,str(value))
        sql+= " group by so.source_id,spt.spike_property_type_id"
        qsm.cursor.execute(sql)
        all_rows = qsm.cursor.fetchall()
        for row in all_rows:
            source_id,property,avg = row
            label = "Average" + property.capitalize() + suffix
            if not source_id in data_by_source:
                data_by_source[source_id] = {}
            data_by_source[source_id][label] = avg
            all_fields[label] = True

    # now get staircase fi properties by epoch.  Some of these could be calculated but
    # are loaded from the JSON in source_epoch_property 
    sql = "select source_id,sept.name,epoch_number,avg(property_value) from experiment x, subprotocol sp, epoch e, source_epoch_property sep, source_epoch_property_type sept where x.experiment_id=%s and x.protocol_id=sp.protocol_id and sp.subprotocol_id=e.subprotocol_id and e.epoch_id=sep.epoch_id and sep.source_epoch_property_type_id=sept.source_epoch_property_type_id and e.epoch_type_id=1  group by source_id,epoch_number,sep.source_epoch_property_type_id";
    qsm.cursor.execute(sql,(experiment_id,))
    all_rows = qsm.cursor.fetchall()
    for row in all_rows:
        source_id,property,epoch_number,avg = row
        label = property.capitalize() + "_" + str(epoch_number)
        if not source_id in data_by_source:
            data_by_source[source_id] = {}
        data_by_source[source_id][label] = avg            
        all_fields[label] = True


    # ramp properties.  This section is almost identical to the staircase section above, except it requires epoch_type_id=2 (ramp) and does not separate by epoch_number.  
    sql = "select source_id,sept.name,avg(property_value) from experiment x, subprotocol sp, epoch e, source_epoch_property sep, source_epoch_property_type sept where x.experiment_id=%s and x.protocol_id=sp.protocol_id and sp.subprotocol_id = e.subprotocol_id and e.epoch_id=sep.epoch_id and sep.source_epoch_property_type_id=sept.source_epoch_property_type_id and e.epoch_type_id=2  group by source_id,sep.source_epoch_property_type_id";
    qsm.cursor.execute(sql,(experiment_id,))
    all_rows = qsm.cursor.fetchall()
    for row in all_rows:
        source_id,property,avg = row
        label = property.capitalize()
        if not source_id in data_by_source:
            data_by_source[source_id] = {}
        data_by_source[source_id][label] = avg
        all_fields[label] = True

    sql = "select source_id,sspt.name,property_value from experiment x, subprotocol sp, source_subprotocol_property ssp, source_subprotocol_property_type sspt where x.experiment_id = %s and x.protocol_id = sp.protocol_id and sp.subprotocol_id=ssp.subprotocol_id and ssp.source_subprotocol_property_type_id=sspt.source_subprotocol_property_type_id and sspt.name in ('QuasAr2_Citrine','CheRiff_mOrange')"
    qsm.cursor.execute(sql,(experiment_id,))
    all_rows = qsm.cursor.fetchall()
    for row in all_rows:
        source_id,property,value = row
        if not source_id in data_by_source:
            data_by_source[source_id] = {}
        data_by_source[source_id][property] = value
        all_fields[property] = True


    #finally, source quality properties
    sql = "select so.source_id, sqpt.name,property_value from experiment x, analysis a, source so, source_quality_property sqp, source_quality_property_type sqpt where x.experiment_id=a.experiment_id and a.analysis_id = so.analysis_id and so.source_id=sqp.source_id and sqp.source_quality_property_type_id=sqpt.source_quality_property_type_id and x.experiment_id=%s"
    qsm.cursor.execute(sql,(experiment_id,))
    all_rows = qsm.cursor.fetchall()
    for row in all_rows:
        source_id,property,value = row
        label = property.capitalize()
        if not source_id in data_by_source:
            data_by_source[source_id] = {}
        data_by_source[source_id][label] = value
        all_fields[label] = True

headers = ['source']
headers = headers + sorted(all_fields.keys())
line = "\t".join(headers)
print(line)
for source_id,data in data_by_source.items():
    row = ["source_" + str(source_id)]
    for field in sorted(all_fields.keys()):
        val = data.get(field,None)
        if val is None:
            val = 'NaN'
        row.append(str(val))
    print("\t".join(row))
