from flask import Flask, render_template, request,g,make_response
from qsmysql import QSMySQL
import datetime
import re
import json
import struct
import math 
import numpy
from serenity import app
from .util import assets

def connect_db():
    qsms = QSMySQL()
    qsms.db = app.config['DB']
    qsms.host = app.config['DBHOST']
    qsms.user = app.config['DBUSER']
    qsms.password = app.config['DBPASSWORD']
    qsms.port = app.config['DBPORT']
    qsms.testing = app.config['DBTESTING']
    qsms.verbose = app.config['DBVERBOSE']
    qsms.connect()
    return qsms

def get_list_from_hex(hex,type):
    """ Given a hex value and type, convert it (back) to a list
    """
    size = {'f':4,
            'd':8,
            'i':4,
            'l':8}
#    raise Exception(len(hex))
    return struct.unpack('{}{}'.format(int(len(hex)/size[type]),type),hex)


def get_qsms():
    """Opens a new database connection if there is none yet for the
    current application context.
    """
    if not hasattr(g, 'qsms'):
        g.qsms = connect_db()
    return g.qsms


@app.route('/')
def index():
    return render_template("serenity.html")
 
@app.route('/get_plate_table')
def get_plate_table():
    sql = "select p.plate_id,p.barcode,x.imaging_start,prj.name from plate p, experiment x, project prj where p.plate_id=x.plate_id and x.project_id=prj.project_id group by plate_id order by imaging_start"
    qsms = get_qsms()
    c = qsms.dict_cursor
    c.execute(sql)
    all_rows = c.fetchall()
    for row in all_rows:
        row['imaging_start'] = row['imaging_start'].strftime("%Y-%m-%d")
        row['barcode'] = re.sub(r"\s+","_",row['barcode'])
    return render_template("plate_table_row.html",rows = all_rows)

def _get_well_number(row,col):
    return ((row - 1) * 4) + col

@app.route('/get_source_table',methods=['POST'])
def get_source_table():
    plate_ids = request.form.getlist('plateId')
    instring = "(" + ",".join(plate_ids) + ")"
    sql = "select x.plate_id,x.fov_number,x.experiment_id,a.analysis_id,s.source_id,s.source_number,compound_id,batch_id,concentration,compound_addition_number,row,col,barcode from ((((experiment x left join analysis a on x.experiment_id=a.experiment_id) left join source s on a.analysis_id = s.analysis_id) left join compound_addition ca on x.experiment_id=ca.experiment_id) left join plate p on x.plate_id=p.plate_id) left join well w on w.well_id=x.well_id where x.plate_id in {} and source_id is not null".format(instring);
    qsms = get_qsms()
    c = qsms.dict_cursor
    c.execute(sql)
    all_rows = c.fetchall()
    source_info = {}
    for row in all_rows:
        source_id = row.get('source_id',None)
        well_number = _get_well_number(row['row'],row['col']);
        row['well_number'] = well_number
        if not source_id in source_info:
            source_info[source_id] = {}
        for k,v in row.items():
            if k not in source_info[source_id]:
                source_info[source_id][k] = {}
            source_info[source_id][k][v] = 1
    source_info = json.dumps(source_info)
    return source_info

def normalize_traces(traces):
    for i,trace in enumerate(traces):
        t = numpy.array(trace)
        t = t - t[10]
        traces[i] = t.tolist()
    return traces

def _get_source_count(group_data):
    total = 0
    for group in group_data:
        source_ids = group.get("sourceIds",[])
        total += len(source_ids)
    return total

@app.route('/get_plate_content_maps',methods=['GET','POST'])
def get_plate_content_maps():
    plate_ids = request.form.getlist('plateId')
    instring = "(" + ",".join(plate_ids) + ")"
    plate_ids = [int(x) for x in plate_ids]
    qsms = get_qsms()
    c = qsms.cursor
    plate_barcode = {}
    # right now assumes one compound addition per plate.
    sql = "select p.plate_id,barcode,x.experiment_id,row,col,compound_id,batch_id,concentration,concentration_units from ((experiment x left join plate p on p.plate_id=x.plate_id) left join well w on x.well_id=w.well_id) left join compound_addition ca on ca.experiment_id=x.experiment_id where p.plate_id in {} order by barcode,row,col".format(instring);   
    c.execute(sql)
    all_rows = c.fetchall()
    plate_dict = {}
    for row in all_rows:
        plate_id,barcode,experiment_id,well_row,well_col,compound_id,batch_id,concentration,concentration_units = row
        if batch_id:
            compound_id += ":" + str(batch_id)
        plate_barcode[plate_id] = barcode
        well_row = well_row - 1
        well_col = well_col - 1
        if not plate_id in plate_dict:
            plate_dict[plate_id] = {}
        if not well_row in plate_dict[plate_id]:
            plate_dict[plate_id][well_row] = {}
        if not well_col in plate_dict[plate_id][well_row]:
            plate_dict[plate_id][well_row][well_col] = {}
        plate_dict[plate_id][well_row][well_col]['compound_id'] = compound_id
        plate_dict[plate_id][well_row][well_col]['concentration'] = str(concentration) + ' ' + concentration_units
    tables = []
    for plate_id in plate_ids:
        table = "<SPAN CLASS=plate_content_map_header>{}</SPAN><TABLE CLASS=plate_content_map>".format(plate_barcode.get(plate_id,''))
        for well_row in range(2):
            table_row = []
            for well_col in range(4):
                data = plate_dict.get(plate_id,{}).get(well_row,{}).get(well_col,{})
                compound_id = data.get('compound_id','(empty)')
                concentration = data.get('concentration','')
                well_number = _get_well_number(well_row+1,well_col+1)
                string = "<DIV CLASS=well_number>Well {}</DIV><DIV CLASS=compound_id>{}</div><div class=concentration>{}</div>".format(well_number,compound_id,concentration)
                table_row.append(string)
            row_data = "<TR><TD>" + "</TD><TD>".join(table_row) + "</TD></TR>"
            table = table + row_data
        table += "</table>"
        tables.append(table)
    return "<p>".join(tables)

    

        
@app.route('/get_plate_heatmap_data',methods=['GET','POST'])
def get_plate_heatmap_data():
    plate_ids = request.form.getlist('plateId')
    instring = "(" + ",".join(plate_ids) + ")"
    plate_ids = [int(x) for x in plate_ids]
    qsms = get_qsms()
    c = qsms.cursor
    plate_barcode = {}
    sql = "select p.plate_id,barcode,x.experiment_id,row,col,count(distinct source_id)/count(distinct x.experiment_id) from experiment x, plate p, well w, analysis a, source s where x.plate_id=p.plate_id and x.well_id=w.well_id and w.plate_id=p.plate_id and x.experiment_id=a.experiment_id and s.analysis_id=a.analysis_id and x.plate_id in {} group by barcode,row,col".format(instring);
    c.execute(sql)
    all_rows = c.fetchall();
    sources_per_fov = {}
    for row in all_rows:
        (plate_id,barcode,experiment_id,plate_row,plate_col,value) = row
        plate_barcode[plate_id] = barcode
        # convert 1-indexed plate_col to 0-indexed x
        x = plate_col - 1
        # convert plate_row to zero-indexed AND flip vertically (so 2 becomes 0, 1 stays 1)
        y = plate_row
        if (y == 2):
            y = 0
        if not barcode in sources_per_fov:
            sources_per_fov[barcode] = {}
        if not x in sources_per_fov[barcode]:
            sources_per_fov[barcode][x] = {}
        if not y in sources_per_fov[barcode][x]:
            sources_per_fov[barcode][x][y] = float(value)
    output_data = {'barcodes':[],
                  'values': []}
    for plate_id in plate_ids:
        barcode = plate_barcode[plate_id];
        z = []
        for row_index in range(2):
            row = []
            for column_index in range(4):
                val = sources_per_fov.get(barcode,{}).get(column_index,{}).get(row_index,0)
                row.append(val)
            z.append(row)
        output_data['barcodes'].append(barcode)
        output_data['values'].append(z)
    return json.dumps(output_data)

def _get_source_trace_data(group_data):
    # group data is a list of dicts with groupName and sourceIds as keys
    graph_data = []
    source_count = _get_source_count(group_data)
    series_names = ['t']
    max_trace_length = 0
    averaging = False
    traces = []
    sample_times = []
    for group in group_data:
        group_name = group.get('groupName',None)
        group_traces = []
        group_sample_times = []
        group_source_names = []
        source_ids = group.get('sourceIds',[])
        if group_name is None:
            continue
        instring = ",".join(source_ids)
#        sql = "select source_id,parameter_value as sample_time from source so, analysis a, experiment e, experiment_parameter ep where so.analysis_id=a.analysis_id and a.experiment_id=e.experiment_id and e.experiment_id=ep.experiment_id and experiment_parameter_type_id=36 and  source_id in ({})".format(instring)
#        sql = "select source_id,trace,parameter_value as sample_time from source so, analysis a, experiment e, experiment_parameter ep where so.analysis_id=a.analysis_id and a.experiment_id=ep.experiment_id and experiment_parameter_type_id=36 and source_id in ({})".format(instring)
        sql = "select a.experiment_id,source_id,trace from analysis a, source so where so.analysis_id=a.analysis_id and source_id in ({})".format(instring)
        qsms = get_qsms()
        c = qsms.dict_cursor
        c.execute(sql)
        all_rows = c.fetchall()
        source_info = {}
        for row in all_rows:
            trace = row['trace']
            source_id = row['source_id']
            experiment_id = row['experiment_id']
            trace = get_list_from_hex(trace,'f')
#            trace = trace[50:-50]
            trace = [0.01 if math.isnan(x) else x for x in trace]
#            del trace[100:]
            if len(trace) == 0:
                continue
            if len(trace) > max_trace_length:
                max_trace_length = len(trace)
            group_traces.append(trace)
            group_source_names.append(group_name + "_e" + str(experiment_id) + "_s" + str(source_id))
        if averaging:
            group_trace_average = numpy.mean(group_traces,axis=0)
            traces.append(group_trace_average)
            series_names.append(group_name)
        else:
            traces = traces + group_traces
            series_names = series_names + group_source_names
    traces = normalize_traces(traces)
    sample_time = 0.001003669226
    fake_times = [x * sample_time for x in range(len(traces[0]) +1)]
    for i in range(max_trace_length - 50):
        if (i < 5):
            continue
        row = [fake_times[i]]
        for trace in traces:
            row.append(trace[i])
        graph_data.append(row)
    data = {'graphData':graph_data,
            'labels':series_names}
    return data

def _get_source_spike_data(group_data):
    # group data is a list of dicts with groupName and sourceIds as keys
    graph_data = []
    series_names = ['t']
    spike_info = {}
    max_peak_index = 0
    peak_indices = {}
    max_num_frames = 0
    all_source_ids = []
    for group in group_data:
        source_ids = group.get('sourceIds',[])
        all_source_ids = all_source_ids + source_ids
    num_frames = _get_num_frames_for_source_ids(all_source_ids)
    last_index = num_frames - 1
    for group in group_data:
        group_name = group.get('groupName',None)
        source_ids = group.get('sourceIds',[])
        if group_name is None:
            continue
        instring = ",".join(source_ids)

        sql = "select so.source_id,sp.spike_number,sp.peak_index from source so, spike sp where so.source_id=sp.source_id and so.source_id in ({})".format(instring)
        qsms = get_qsms()
        c = qsms.dict_cursor
        c.execute(sql)
        all_rows = c.fetchall()
        for row in all_rows:
            peak_index = row['peak_index']
            if peak_index > max_peak_index:
                max_peak_index = peak_index
            source_id = row['source_id']
            spike_number = row['spike_number']
            if not group_name in spike_info:
                spike_info[group_name] = {}
            if not source_id in spike_info[group_name]:
                spike_info[group_name][source_id] = {}
            spike_info[group_name][source_id][peak_index] = True
            peak_indices[peak_index] = True
    sample_time = 0.001003669226
    fake_times = [x * sample_time for x in range(max_peak_index + 1)]
    for  peak_index in peak_indices: #range(max_peak_index):
        row = [fake_times[peak_index]]
        series_names = ['t']
        for group in group_data:
            group_name = group.get('groupName',None)
            source_ids = group.get('sourceIds',[])
            source_ids = [int(x) for x in source_ids]

            for source_id in source_ids:
                series_value = None
                if spike_info.get(group_name,{}).get(source_id,{}).get(peak_index,0):
                    series_value = len(row)*0.1
                row.append(series_value)
                series_name = group_name + "_" + str(source_id)
                series_names.append(series_name)
        graph_data.append(row)
    data = {'graphData':graph_data,
            'labels':series_names}
    return data

def _get_num_frames_for_source_ids(source_ids):
    # get the max index (frame count) for this list of sources
    instring = ",".join(source_ids)
    qsms = get_qsms()
    c = qsms.cursor
    sql = "select max(parameter_value) from experiment x, experiment_parameter xp, experiment_parameter_type xpt, analysis a, source s where x.experiment_id=xp.experiment_id and x.experiment_id=a.experiment_id and a.analysis_id = s.analysis_id and s.source_id in ({}) and xp.experiment_parameter_type_id=xpt.experiment_parameter_type_id and xpt.name='MOVIE_NUM_FRAMES'".format(instring)
    c.execute(sql)
    num_frames = int(c.fetchone()[0])
    return num_frames

def _get_date_window(group_data):
    # return a "dateWindow" value for dygraphs (xMin,xMax) based on sources in group_data
    all_source_ids = []
    for group in group_data:
        source_ids = group.get('sourceIds',[])
        all_source_ids+=source_ids
    xmin = 0
    xmax = _get_num_frames_for_source_ids(source_ids) - 1
    sample_time = 0.001003669226
    xmax *= sample_time
    return (xmin,xmax)

def _get_source_frequency_data2(group_data):
    # group data is a list of dicts with groupName and sourceIds as keys
    graph_data = []
    series_names = ['t']
    max_peak_index = 0
    #    peak_indices = {}
    # window size must be odd
    window_size = 21
    window_radius = int((window_size - 1)/2)
    qsms = get_qsms()
    # source count is keyed by [source_id][window (where window is defined by the index of the window's center point)], and the value is the number of peaks in that window
    series_data = {}
    group_to_source_count = {}
    for group in group_data:
        # there will be one series per group.
        # for this group, first make a map of spike_index to number of spikes
        index_to_spike = {}
        group_name = group.get('groupName',None)
        source_ids = group.get('sourceIds',[])
        source_count = len(source_ids)
        group_to_source_count[group_name] = source_count
        if group_name is None:
            continue
        instring = ",".join(source_ids)
        num_frames = _get_num_frames_for_source_ids(source_ids)
        last_index = num_frames - 1

        c = qsms.dict_cursor
        sql = "select so.source_id,sp.spike_number,sp.peak_index from source so, spike sp where so.source_id=sp.source_id and so.source_id in ({})".format(instring)
        c.execute(sql)
        all_rows = c.fetchall()
        for row in all_rows:
            peak_index = row['peak_index']
            if peak_index > max_peak_index:
                max_peak_index = peak_index
            if peak_index in index_to_spike:
                index_to_spike[peak_index]+=1
            else:
                index_to_spike[peak_index] = 1
        # now for each window_center, add up the number of spikes that fall in the window
        window_center_to_count = {}
        for center in range(window_radius,last_index - window_radius):
            # start and end of window centered on center:
            window_start = center - window_radius
            window_end = center + window_radius
            # for every peak index with spikes
            for peak_index in index_to_spike:
                # is this index in the window?
                if (peak_index >= window_start and peak_index <= window_end):
                    # add peak count to window
                    if center in window_center_to_count:
                        window_center_to_count[center] += index_to_spike[peak_index]
                    else:
                        window_center_to_count[center] = index_to_spike[peak_index]
        series_data[group_name] = window_center_to_count
#        print(window_center_to_count)
    # as this is a frequency, the total values we have generated will need to be divided by the time of the window, but I am leaving that for now
    sample_time = 0.001003669226
    fake_times = [x * sample_time for x in range(max_peak_index)]
    series_names = ['t']
    for  peak_index in range(window_radius,max_peak_index):# - window_radius):
        graph_data_row = [fake_times[peak_index]]
        for group in group_data:
            group_name = group.get('groupName',None)
            frequency = series_data.get(group_name,{}).get(peak_index,0)
            source_count = group_to_source_count.get(group_name,0)
            # normalize to number of sources in this group
            frequency/=source_count
            # make it an actual frequency (instead of a spike count) by dividing by time of window
            frequency/=(sample_time * window_size)
            frequency+=0.1;
            graph_data_row.append(frequency)
            if (peak_index == window_radius):
                # if its the first one, add the group name to series_names (so as not to add it more than once)
                series_names.append(group_name)

        graph_data.append(graph_data_row)
    data = {'graphData':graph_data,
            'labels':series_names}
    return data

"""def _get_rheobase_plot_data(group_data):
    n = 1;
    stimulus_event_number = 1
    sample_time = 0.001
    for group in group_data:
        group_name = group.get('groupName',None)
        source_ids = group.get('sourceIds',[])
        instring = ",",join(source_ids)
        sql = "select so.source_id,se.start_index,spike_number,peak_index from spike sp, source so, analysis a, experiment x,subprotocol sub, poch e, stimulus_event se where so.source_id=sp.source_id and so.analysis_id = a.analysis_id and a.experiment_id = x.experiment_id and x.protocol_id=sub.protocol_id and sub.subprotocol_id=e.subprotocol_id and e.epoch_id=se.epoch_id and se.stimulus_event_number=1 and evoked=1 and  source_id in ({}) order by spike_number".format(instring);
        qsms = get_qsms()
        c = qsms.dict_cursor
        c.execute(sql)
        protocol_data = {}
        all_rows = c.fetchall()
        spike_times = {}
        first_spike_number = {}
        for row in all_rows:
            spike_number = row['spike_number']
            peak_index = row['peak_index']
            stim_start_index = row['start_index'];
            source_id = row['source_id']
            peak_time = (peak_index - stim_start_index) * sample_time
            if not source_id in spike_times:
                spike_times[source_id] = {}
                first_spike_number[source_id] = spike_number
            spike_times[source_id][spike_number - first_spike_number[source_id]+ 1] = peak_time
            nth_spike_times = [spike_times[source_id][n] for source_id in spike_times]
            mean_nth_spike_time = sum(nth_spike_times)/len(nth_spike_times)
"""            

def _get_stimulus_data(group_data):
    # group data is a list of dicts with groupName and sourceIds as keys
    # for now, stimus doesn't have start and end power values for amp.
    all_indices = {}
    max_index = 0
    for group in group_data:
        # there will be one series per group.
        # for this group, first make a map of spike_index to number of spikes
        index_to_spike = {}
        group_name = group.get('groupName',None)
        source_ids = group.get('sourceIds',[])
        instring = ",".join(source_ids)
        # Right now, a different entry in protocol is created for each experiment, since historically protocol names were not guaranteed to be uniq (I think). So, while the logic below is sound, I will just draw the first protocol for now.
        # IGNORE drawing the stimulation won't really make sense unless all sources used the same protocol, but
        # IGNORE I will not assume this is so.  If multiple stimuli get overlayed it will be a good indication
        # IGNORE things are wierd.  So, get list of uniq experiment_ids for this set
        sql = "select distinct protocol_id from experiment x, analysis a, source so where x.experiment_id=a.experiment_id and a.analysis_id=so.analysis_id and so.source_id in ({})".format(instring)
        qsms = get_qsms()
        c = qsms.dict_cursor
        c.execute(sql)
        protocol_data = {}
        all_rows = c.fetchall()
        for row in all_rows:
            protocol_id = row['protocol_id']
            protocol_data[protocol_id] = {}
            sql = "select se.start_index,se.end_index,se.stimulus_power from subprotocol sp,epoch e, stimulus_event se where sp.subprotocol_id=e.subprotocol_id and e.epoch_id=se.epoch_id and sp.protocol_id = %s order by start_index"
            c.execute(sql,(protocol_id,))
            all_rows = c.fetchall()
            # presume starts at 0
            last_value = 0
            for row in all_rows:
                start_index = row['start_index']
                end_index = row['end_index']
                stimulus_power = row['stimulus_power']
                protocol_data[protocol_id][start_index - 1] = last_value
                last_value = stimulus_power
                protocol_data[protocol_id][start_index] = 2
                protocol_data[protocol_id][end_index] = 0
                protocol_data[protocol_id][end_index - 1] = stimulus_power
                all_indices[start_index] = True
                all_indices[end_index] = True
                all_indices[start_index - 1] = True
                all_indices[end_index - 1] = True
                if end_index > max_index:
                    max_index = end_index
        sample_time = 0.001003669226
        fake_times = [x * sample_time for x in range(2901)]
        series_names = ['t']
        graph_data = []
        all_indices_list = sorted(list(all_indices.keys()))
        all_indices_list = [0] + all_indices_list + [2900]
        for index in all_indices_list:
            graph_data_row = [fake_times[index]]
            for protocol_id,stimulus_data in protocol_data.items():
                value = stimulus_data.get(index,0)
                graph_data_row.append(value)
                # only plot first protocol (they should all be the same, and they are stored redundantly now, one per experiment
                break;
            if index == all_indices_list[0]:
                series_names.append('protocol' + str(protocol_id))
            graph_data.append(graph_data_row)     
    data = {'graphData':graph_data,
            'labels':series_names}
    return data

def _get_points_data(group_data,property_type):
    graph_data = []
    epoch_number = 1
    for group in group_data:
        group_name = group.get('groupName',None)
        source_ids = group.get('sourceIds',[])    
        instring = ",".join(source_ids)

#        sql = "select source_id,property_value from source_epoch_property sep, source_epoch_property_type sept, epoch e where sep.source_epoch_property_type_id=sept.source_epoch_property_type_id and sep.epoch_id=e.epoch_id and e.epoch_number = {} and sep.source_id in ({})".format(epoch_number,instring);
        # query should be restricted to the correct epoch but there is a problem with the loaded data (epoch_id is often null) and there is only one epoch in the test data anyway so for now do not restrict;
        sql = "select source_id,property_value from source_epoch_property sep, source_epoch_property_type sept where sep.source_epoch_property_type_id=sept.source_epoch_property_type_id and sept.name = '{}' and sep.source_id in ({})".format(property_type,instring);

        print(sql)
        qsms = get_qsms()
        c = qsms.dict_cursor
        c.execute(sql)
        protocol_data = {}
        all_rows = c.fetchall()
        x_vals = []
        y_vals = []
        for row in all_rows:
            source_id = row['source_id']
            property_value = row['property_value']
            x_vals.append(group_name)
            y_vals.append(property_value)
        graph_data.append({'x' : x_vals,
                           'y' : y_vals},
                          )

    output_data = {'graphData': graph_data,
                   'xLabel': 'Group',
                   'yLabel': property_type}
    return output_data
            
@app.route('/get_source_plot_data',methods=['POST'])
def get_source_plot_data():
    input_data = request.json
    output_data = {}
    group_data = input_data['group_data']
    date_window = _get_date_window(group_data)
    output_data['date_window'] = date_window
    plot_type = input_data['plot_type']
    if (plot_type == 'composite'):
        include = input_data['include']
        if (include['spikes']):
            output_data['spike_plot_data'] = _get_source_spike_data(group_data)
        if (include['frequencies']):
            output_data['frequency_plot_data'] = _get_source_frequency_data2(group_data)
        if (include['stimulus']):
            output_data['stimulus_plot_data'] = _get_stimulus_data(group_data)
        if (include['traces']):
            output_data['trace_plot_data'] = _get_source_trace_data(group_data)
    else:
        #points plot
        property_type = input_data['property_type']
        output_data['points_plot_data'] = _get_points_data(group_data,property_type)
    output_data['html'] = render_template('source_plot_div.html')
    return json.dumps(output_data)

@app.route('/export_source_plot_data',methods=['GET'])
def export_source_plot_data():
    input_data = request.args.get('group_data')
    group_data = json.loads(input_data)
    output_data = {}
    if (False):  #(include['spikes']):
        output_data['spike_plot_data'] = _get_source_spike_data(group_data)
    if (False): #(include['frequencies']):
        output_data['trace_plot_data'] = _get_source_frequency_data2(group_data)
    if (False): #(include['stimulus']):
        output_data['stimulus_plot_data'] = _get_stimulus_data(group_data)
    if (True): #include['trace']):
        output_data['trace_plot_data'] = _get_source_trace_data(group_data)
    output_string = ""
    column_headers = output_data['trace_plot_data']['labels']
    output_string += ",".join(column_headers) + "\n"
    rows = output_data['trace_plot_data']['graphData']
    for row in rows:
        strow = [str(x) for x in row]
        output_string += ",".join(strow) + "\n";
    output = make_response(output_string)
    output.headers["Content-Disposition"] = "attachment; filename=export.csv"
    output.headers["Content-type"] = "text/csv"
    return output
