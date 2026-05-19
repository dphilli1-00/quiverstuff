#!/usr/bin/env
from qsmysql import QSMySQL
import os
import re
import json
from optodb import OptoDB
import math
import numpy as np
import pandas
import data_processing as dp

class OptoDBExperiment:
    """An object representing an optodb experiment in the database.  Reads data from the database and uses its main
    method create_json to create a data structure intended to duplicate the input JSON used to load the database.
    """

    def __init__(self,experiment_id,database):
        """Take as input an experiment_id and the name of a database.  Setup a database connection.
        """

        # db connection defaults
        self.db = database or "optodb_dev"
        self.host = "brubeck.qstatebio.com"
        self.user = "litminer"
        self.password = "litminer"
        self.port = 3306
        self.testing = False
        self.verbose = False
        self.qsm = None
        self.dbh = None
        self.cursor = None
        self.experiment_id = experiment_id
        self.plate_id = None
        self.analysis_id = None
        self.json_data = None
        self.protocol_structure = None
        self.experiment_parameter_location_file = "./experiment_parameter_locations.txt"
        self.experiment_parameter_data_type_file = "./experiment_parameter_datatypes.csv"
        self.experiment_parameter_location = {}
        self.get_parameter_locations()
        self.experiment_parameter_data_type = {}
        self.get_parameter_data_types()
        data = {}
        data['analysis'] = {}
        data['analysis']['metadata'] = {}
        data['analysis']['metadata']['experiment'] = {}
        data['analysis']['metadata']['hardwareInfo'] = {}
        self.json_data = data
        self.odb = OptoDB()

    def connect(self):
        """Connect to the optodb database and obtain a cursor object.
        """
        qsm = QSMySQL()
        qsm.db = self.db
        qsm.host = self.host
        qsm.user = self.user
        qsm.password = self.password
        qsm.port = self.port
        qsm.testing = self.testing
        qsm.verbose = self.verbose
        qsm.connect()
        self.dbh = qsm.dbh
        self.cursor = qsm.cursor
        self.dict_cursor = qsm.dict_cursor
        self.qsm = qsm

    def convert_nan(self,input_list):
        """Convert actual nan values to string representations like those in the MATLAB-derived JSON
        """
        output_list = []
        for i in range(len(input_list)):
            if math.isnan(input_list[i]):
                output_list.append("_NaN_")
            else:
                output_list.append(input_list[i])
        assert len(input_list) == len(output_list)
        return output_list

    def get_name(self,table_name,object_id):
        """A database convention is that for a simple lookup table called TABLE, there will be a field
        called NAME with the name of the object, and a unique identifier called TABLE_ID.  Given the name
        of the table and the value of TABLE_ID, return the value of NAME
        """
        if not object_id:
            return ""
        id_field= table_name + "_id"
        all_rows = self.qsm.select(['name'],[table_name],where_data = {id_field:object_id})
        return all_rows[0][0]

    def get_operator_name(self,person_id):
        """The analysis JSON names operators as FirstnameLastname (e.g. JaneJacques).  Given a PERSON_ID from the database, 
        return a name in this format
        """

        if not person_id:
            return ""
        sql = "select first_name,last_name from person where person_id = %s"
        self.cursor.execute(sql,(person_id,))
        row = self.cursor.fetchone()
        if row:
            return row[0] + row[1]
        else:
            return ""

    def get_parameter_locations(self):
        """Experiment parameters have different locations in the JSON (metadata, metadata.experiment, metadata.hardwareInfo). 
        Get a dict where the keys are fields and the values are their JSON location.  This information should be in the 
        database, but right now is stored in local files
        """
        with open(self.experiment_parameter_location_file) as input_file:
            for line in input_file:
                line = line.rstrip()
                key,val = line.split(",")
                self.experiment_parameter_location[key] = val

    def get_parameter_data_types(self):
        """Experiment parameters have datatypes, stored in a local.  Read the file and return a dict where keys
        are parameters and values are their data types
        """
        with open(self.experiment_parameter_data_type_file) as input_file:
            for line in input_file:
                line = line.rstrip()
                id,key,val = line.split(",")
                self.experiment_parameter_data_type[key] = val

    def load_json(self,file_name):
        """Given a filename, load the JSON it contains and return the resultant data structure
        """
        infile = open(file_name)
        json_string = infile.read()
        object = json.loads(json_string)
        return object

    """All the _add methods look up infomration in the database about the subject experiment and build the
    named data structure, in a format that resembles the analysis JSON produced by MATLAB (which was used to
    load the data.
    """

    def _add_analysis_data(self):
        experiment_id = self.experiment_id
        data = self.json_data
        sql = "select * from analysis where experiment_id=%s";
        self.dict_cursor.execute(sql,(experiment_id,))
        analysis = self.dict_cursor.fetchone()

        
        data['analysis']['dataHash'] = analysis['DATA_HASH'];
        self.analysis = analysis
        self.analysis_id = analysis['ANALYSIS_ID']
    
    def _add_experiment_data(self):
        sql = "select * from experiment where experiment_id=%s";
        self.dict_cursor.execute(sql,(self.experiment_id,))
        experiment = self.dict_cursor.fetchone()
        j_met = self.json_data['analysis']['metadata']
        j_exp = self.json_data['analysis']['metadata']['experiment']
        j_hwi = self.json_data['analysis']['metadata']['hardwareInfo']

        # plain values
        j_met['fileName'] = experiment.get('FILE_NAME',None)
        j_exp['datetime'] = experiment['IMAGING_START'].strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        j_exp['gitStatus'] = experiment.get('GIT_STATUS',None)

        # id-based values
        j_exp['imagingBuffer'] = self.get_name('IMAGING_BUFFER',experiment.get('IMAGING_BUFFER_ID',None))
        j_exp['project'] = self.get_name('PROJECT',experiment.get('PROJECT_ID',None))
        j_exp['scopeName'] = self.get_name('SCOPE',experiment.get('SCOPE_ID',None))
        j_exp['operatorName'] = self.get_operator_name(experiment.get('OPERATOR_ID',None))
        j_exp['fullProtocolName'] = self.get_name('PROTOCOL',experiment.get('PROTOCOL_ID',None))        

        # values stored as json
        experiment_json_fields = {}
        for k,v in experiment.items():
            if not k.endswith('JSON'):
                continue
            if not v is None:
                experiment_json_fields[k] = json.loads(v)
        if 'INPUT_SCANS_JSON' in experiment_json_fields:
            j_exp['inputScans'] = experiment_json_fields['INPUT_SCANS_JSON'] 
        if 'DMD_SETTINGS_JSON' in experiment_json_fields:
            j_hwi['DMDSettings'] = experiment_json_fields['DMD_SETTINGS_JSON']
        if 'MOTOR_SETTINGS_JSON' in experiment_json_fields:
            j_hwi['MotorSettings'] = experiment_json_fields['MOTOR_SETTINGS_JSON']
        if 'ILLUMINATOR_VALUES_JSON' in experiment_json_fields:
            j_hwi['illuminatorValues'] = experiment_json_fields['ILLUMINATOR_VALUES_JSON']
        if 'PROTOCOL_JSON' in experiment_json_fields:
            j_met['protocol'] = experiment_json_fields['PROTOCOL_JSON']
        if 'TRANSFORM_JSON' in experiment_json_fields:
            j_exp['transform'] = experiment_json_fields['TRANSFORM_JSON']
        if 'REPEATED_MEASURES_JSON' in experiment_json_fields:
            j_exp['repeatedMeasures'] = experiment_json_fields['REPEATED_MEASURES_JSON']

        # experiment blob fields
        blob_fields = ['ROI','FULL_ROI','LIVE_ROI','PROTOCOL_ROI']
        for field in blob_fields:
            blob_value = experiment[field]
            list_value = dp.get_list_from_hex(blob_value,'i')
            if field == 'ROI':
                j_met['roi'] = list_value
            elif field == 'FULL_ROI':
                self.json_data['analysis']['metadata']['fullRoi'] = list_value
            elif field == 'PROTOCOL_ROI':
                j_hwi['ProtocolROI'] = list_value
            elif field == 'LIVE_ROI':
                j_hwi['LiveROI'] = list_value
        self.experiment = experiment

    def _add_experiment_parameter_data(self):
        sql = "select ept.name,parameter_value from experiment_parameter ep, experiment_parameter_type ept where ep.experiment_parameter_type_id=ept.experiment_parameter_type_id and experiment_id=%s";
        self.cursor.execute(sql,(self.experiment_id,))
        all_rows = self.cursor.fetchall()
        other = {}
        j_met = self.json_data['analysis']['metadata']
        j_exp = self.json_data['analysis']['metadata']['experiment']
        j_hwi = self.json_data['analysis']['metadata']['hardwareInfo']

        for row in all_rows: 
            (parameter_type,value) = row
            location = self.experiment_parameter_location.get(parameter_type,'unknown')
            data_type = self.experiment_parameter_data_type.get(parameter_type,'unknown')
            if value == '_NaN_':
                pass
            elif data_type == 'float':
                value = float(value)
                if (int(value) == value):
                    value = int(value)
            elif data_type == 'int':
#                print(parameter_type)
                value = int(value)
            if location == 'metadata':
                j_met[parameter_type] = value
            elif location == 'experiment':
                j_exp[parameter_type] = value
            elif location == 'hardwareInfo':
                j_hwi[parameter_type] = value
            else:
                other[parameter_type] = value
        time_dim = other['MOVIE_TIME_DIM']
        height = other['MOVIE_HEIGHT']
        width = other['MOVIE_WIDTH']
        num_frames = other['MOVIE_NUM_FRAMES']
        time_list = []
        if int(time_dim) == 1:
            time_list = [num_frames,height,width]
        elif int(time_dim) == 2:
            time_list = [height,width,num_frames]
        else:
            time_list = [height,num_frames,width]
        j_met['size'] = time_list
        j_met['timeDim'] = time_dim

    def _add_plate_data(self):
    # get data from PLATE
        field_map  = {'PLATE_NUMBER' : 'plateNumber',
                      'PLATE_TYPE' : 'DishType',
                      'DISH_ID' : 'dishId'
                      }
            
        j_exp = self.json_data['analysis']['metadata']['experiment']

        plate_id = self.experiment.get('PLATE_ID',None)
        if plate_id:
            sql = "select * from plate where plate_id=%s"
            self.dict_cursor.execute(sql,(plate_id,))
            plate = self.dict_cursor.fetchone()
            self.plate = plate
            for key,value in plate.items():
                field_name = field_map.get(key,None)
                if field_name and value:
                    j_exp[field_name] = value
        # calculate daysSinceTransfection
        # for now do not do this, but get the information from experiment_parameter
#            if plate['TRANSFECTION_DATE']:
#                sql = "select datediff(date(transfection_date),date(imaging_start)) from plate p, experiment x where p.plate_id=x.plate_id and x.experiment_id=%s";
#                self.cursor.execute(sql,(self.experiment_id,))
#                row = self.cursor.fetchone()
#                days_since_transfection = row[0]
#                j_exp['DaysSinceTransfection'] = days_since_transfection

    def _add_well_data(self):
        field_map = {'WELL_NUMBER' : 'Well',
                     'ROW' : 'Row',
                     'COL' : 'Column',
                     'DESCRIPTION' : 'WellId',
                     'COATING' : 'coating',
                     'ROUND_NUMBER' : 'roundNumber',
                     'ANIMAL_AGE' : 'AnimalAge',
                     'CELL_TYPE' : 'cellType',
                     'GENOTYPE' : 'genotype',
                     'CONSTRUCT' : 'Construct',
                     'TRANSFECTION_METHOD' : 'TransfectionMethod',
                     'MOI' : 'MOI',
                     'CELL_PREPARATION': 'cellPreparation',
                     'PLATING_TREATMENT': 'platingTreatment',
                     'PLATING_DENSITY' : 'platingDensity',
                     'GLIA_TYPE' : 'GliaPresent',
                     'CULTURE_MEDIA' : 'CultureMedia'
                     }
        well_id = self.experiment.get("WELL_ID",None)
        j_exp = self.json_data['analysis']['metadata']['experiment']
        if well_id:
            sql = "select * from well where well_id=%s";
            self.dict_cursor.execute(sql,(well_id,))
            well = self.dict_cursor.fetchone()
            for key,value in well.items():
                if value is None:
                    continue
                if key == 'ROUND_NUMBER':
                    value = float(value)
                    if value == int(value):
                        value = int(value)
                field_name = field_map.get(key,None)
                if field_name and value:
                    j_exp[field_name] =  value
            glia_present = well.get('GLIA_PRESENT',0)
            if not glia_present:
                j_exp['GliaPresent'] = 'No'

    def _add_fov_data(self):
        # get fov data

        fov_id = self.experiment.get("FOV_ID",None)
        j_exp = self.json_data['analysis']['metadata']['experiment']
        if fov_id:
            sql = "select * from fov where fov_id=%s";
            self.dict_cursor.execute(sql,(fov_id,))
            row = self.dict_cursor.fetchone()
            if row:
                j_exp['fov'] = row['FOV_NUMBER']
                j_exp['fovId'] = row['FOV_NAME']
                fov_position = [row['X_VALUE'],row['Y_VALUE'],row['Z_VALUE']]
                fov_position = [int(x) if not x is None and not math.isnan(x) and x == float(int(x)) else x for x in fov_position]
                j_exp['fovPosition'] = fov_position
    

    def _add_compound_data(self):
        # get compound information
        sql = "select * from compound_addition where experiment_id=%s";
        self.dict_cursor.execute(sql,(self.experiment_id,))
        all_rows = self.dict_cursor.fetchall()
        j_exp = self.json_data['analysis']['metadata']['experiment']
        for row in all_rows:
            addition_number = row.get('COMPOUND_ADDITION_NUMBER','')
            num_string = ''
            if addition_number:
                num_string = str(addition_number)
                concentration = row.get('CONCENTRATION',None)
                concentration_units = row.get('CONCENTRATION_UNITS','')

            incubation_time = row.get('INCUBATION_TIME',None)
            drug_key = 'Drug' + num_string
            drug_value = row.get('COMPOUND_ID',None)
            if not drug_value is None:
                j_exp[drug_key] = drug_value
            if not concentration is None:
                conc_string = str(concentration)
                if (concentration_units):
                    conc_string = "{} {}".format(conc_string,concentration_units)
                j_exp['concentration' + num_string] = conc_string
            if (incubation_time):
                j_exp['incubationTime'] = incubationTime

    def _add_analysis_options(self):
        # get analysis options
        data = self.json_data
        # I think every file has a value of 'null' for meanFrame here, but I will verify...
        data['analysis']['meanFrame'] = None
        data['analysis']['options'] = {}
        analysis_id = self.analysis['ANALYSIS_ID'];
        sql = "select apt.name,parameter_value from analysis_parameter ap, analysis_parameter_type apt where apt.analysis_parameter_type_id=ap.analysis_parameter_type_id and analysis_id=%s"
        self.cursor.execute(sql,(self.analysis_id,))
        all_rows = self.cursor.fetchall()
        for row in all_rows:
            (parameter_type,value) = row
            if parameter_type == 'segmentImageTitle':
                continue
            try:
                if value and "." in value:
                    value = float(value)
                elif value:
                    value = int(value)
            except ValueError:
                pass
            data['analysis']['options'][parameter_type] = value
    
    def _add_random_seed(self):
        # random seed
        data = self.json_data
        sql = "select seed,state,type from random_seed where analysis_id=%s";
        self.cursor.execute(sql,(self.analysis_id,))
        row = self.cursor.fetchone()
        state_list = dp.get_list_from_hex(row[1],'l')
        for i in range(len(state_list)):
            state_list[i] = [state_list[i]]
        data['analysis']['randSeed'] = {}
        data['analysis']['randSeed']['State'] = state_list
        data['analysis']['randSeed']['Seed'] = row[0]
        data['analysis']['randSeed']['Type'] = row[2]

    def _add_supplemental_images(self):
        sql = "select image_title,width,height,image from supplemental_image where analysis_id = %s";
        self.cursor.execute(sql,(self.analysis_id,))
        all_rows = self.cursor.fetchall()
        data = self.json_data
        data['analysis']['supplementalImages'] = {}
        for row in all_rows:
            (image_title,width,height,image) = row
            image_list = dp.get_list_from_hex(image,'d')
            image_matrix = [image_list[x:x+width] for x in range(0, len(image_list), width)]
            data['analysis']['supplementalImages'][image_title] = image_matrix
        # segment image is the same as one of the supplemental images, keyed by image title
        sql = "select parameter_value from analysis_parameter ap, analysis_parameter_type apt where name = 'segmentImageTitle' and analysis_id = %s and apt.analysis_parameter_type_id = ap.analysis_parameter_type_id";
        self.cursor.execute(sql,(self.analysis_id,))
        result = self.cursor.fetchone()
        if result:
            segment_image_title = result[0]
            image = data['analysis']['supplementalImages'].get(segment_image_title,None)
            if image:
                data['analysis']['options']['segmentImage'] = image

    def _add_good_frames(self):
        # goodFrames
        sql = "select good_start_index,good_end_index from experiment x, subprotocol sp, epoch e where x.protocol_id=sp.protocol_id and sp.subprotocol_id=e.subprotocol_id and x.experiment_id = %s and epoch_type_id!=4 order by subprotocol_number,epoch_number";
        self.cursor.execute(sql,(self.experiment_id,))
        all_rows = self.cursor.fetchall()
        good_frames = []
        for row in all_rows:
            (start_index,end_index) = row
            good_frames.append([start_index,end_index])
        self.json_data['analysis']['metadata']['goodFrames'] = good_frames

    def _add_supplemental_traces(self):
        # supplemental traces
        sql = "select stt.name, trace from supplemental_trace st, supplemental_trace_type stt where stt.supplemental_trace_type_id=st.supplemental_trace_type_id and  analysis_id = %s";
        self.cursor.execute(sql,(self.analysis_id,))
        all_rows = self.cursor.fetchall()
        self.json_data['analysis']['supplementalTraces'] = {}
        for row in all_rows:
            (trace_type,trace) = row
            trace = dp.get_list_from_hex(trace,'d')
            trace = self.convert_nan(trace)
            trace = [[x] for x in trace]
            self.json_data['analysis']['supplementalTraces'][trace_type] = trace

    def _add_crosstalk_parameters(self,source_id,s):
        s['crosstalk'] = {}
        s['crosstalk']['parameters'] = []
        sql = "select parameter_index,parameter_value from crosstalk_parameter where source_id = %s order by parameter_index"
        self.cursor.execute(sql,(source_id,))
        all_rows = self.cursor.fetchall()
        for row in all_rows:
            index,value = row
            s['crosstalk']['parameters'].append(value)
            if not index == len(s['crosstalk']['parameters']) - 1:
                raise Exception("incorrect crosstalk parameter array length ({}) for index {}".format(len(data['crosstalk']['parameters']),index))
    def _add_source_quality(self,source_id,s):
        s['properties']['quality'] = {}
        s['properties']['quality']['units'] = {}
        s['properties']['quality']['somaPixels'] = s['somaPixels']
        s['properties']['quality']['units']['somaPixels'] = ''
        del(s['somaPixels'])
        sql = "select name, property_value, property_units from source_quality_property sqp, source_quality_property_type sqpt where sqpt.source_quality_property_type_id = sqp.source_quality_property_type_id and source_id = %s"
        self.cursor.execute(sql,(source_id,))
        all_rows = self.cursor.fetchall()
        soma_center = [None,None]
        soma_center_units = ''
        for row in all_rows:
            (name,value,units) = row
            if name == 'somaCenterX':
                soma_center[0] = value
            elif name == 'somaCenterY':
                soma_center[1] = value
            else:
                s['properties']['quality'][name] = value
                s['properties']['quality']['units'][name] = units
        s['properties']['quality']['somaCenter'] = soma_center       
        s['properties']['quality']['units']['somaCenter'] = soma_center_units
        s['properties']['quality']['git'] = s['git']
        s['properties']['quality']['units']['git'] = ''
        s['properties']['quality']['units']['maxRegionArea'] = 'uM^2'
        # region
        # region is always "whole movie" but I will pretend I don't know that
        sql = "select region_name from source_region where source_id = %s"
        self.cursor.execute(sql,(source_id,))
        row = self.cursor.fetchone()
        s['region'] = {'name': row[0]}
        # some "properties" here are really movie-level parameters
        sql = "select name,parameter_value from experiment_parameter ep, experiment_parameter_type ept where ep.experiment_parameter_type_id=ept.experiment_parameter_type_id and name in ('sampleTime','sampleRate') and experiment_id = %s"
        self.cursor.execute(sql,(self.experiment_id,))
        all_rows = self.cursor.fetchall()
        for row in all_rows:
            (name,value) = row
            s[name] = float(value)

    def _add_spike_data(self,source_id,s):
        # spikes and their properties
        # first get properties that are stored in the spike table
        spike_table_fields = ['inds','n1List','n2List','times']
        spikes = {}
        for field in spike_table_fields:
            spikes[field] = []
        sql = "select spike_id,spike_number,peak_index,start_index,end_index,peak_time from spike where source_id = %s order by spike_number"
        self.dict_cursor.execute(sql,(source_id,))
        all_rows = self.dict_cursor.fetchall()
        for row in all_rows:
            spike_id = row['spike_id']
            spike_index = row['spike_number'] - 1
            spikes['inds'].append(row['peak_index'])
            spikes['n1List'].append(row['start_index'])
            spikes['n2List'].append(row['end_index'])
            spikes['times'].append(row['peak_time'])

        # now get properties that are stored in spike_property
        # these can be simple or complex
        sql = "select s.spike_id,spike_number,name,simple,value,time,trace_value,ind from spike_property sp, spike_property_type spt, spike s where s.spike_id=sp.spike_id and sp.spike_property_type_id=spt.spike_property_type_id and source_id = %s order by spike_number";
        self.dict_cursor.execute(sql,(source_id,))
        all_rows = self.dict_cursor.fetchall()
        # For complex types, the value field is called different things for different types. 
        value_field_name = {'maxDeriv' : 'dV',
                            'maxV' : None,
                            'minDeriv' : 'dV',
                            'postMaxConcavity' : 'C',
                            'preMaxConcavity' : 'C',
                            'postMinV' : None,
                            'preMinV' : None}
                             
        for r in all_rows:
            spike_number = r['spike_number'];
            parameter_type = r['name']
            # complex
            if parameter_type in value_field_name:
                spikes.setdefault(parameter_type,{})
                if value_field_name[parameter_type]:
                    spikes[parameter_type].setdefault(value_field_name[parameter_type],[]).append(r['value'])
                    if not len(spikes[parameter_type][value_field_name[parameter_type]]) == spike_number:
                        raise Exception("Inconsistent values for spike_number and len(value) ({} vs {})".format(spike_number,len(spikes[parameter_type][value_field_name])))
                spikes[parameter_type].setdefault('ind',[]).append(r['ind'])
                spikes[parameter_type].setdefault('v',[]).append(r['trace_value'])
                spikes[parameter_type].setdefault('t',[]).append(r['time'])
            else:
                spikes.setdefault(parameter_type,[]).append(r['value'])         
                if not len(spikes[parameter_type]) == spike_number:
                    raise Exception("Inconsistent spike_number and list length ({} vs {})".format(spike_number,len(spikes[parameter_type])))
        s['spikes'] = spikes

    def _get_protocol_structure(self):
        """Returns the basic structure of the protocol (subprotocols and epochs and their types) which is necessary for constructing source protocol information but should be invariant across sources, so don't want to have to go back to the database to get it for each source
        """
        if self.protocol_structure is None:
            experiment_id = self.experiment_id
            sql = "select subprotocol_id,subprotocol_number, st.name from experiment x join subprotocol s on x.protocol_id=s.protocol_id join subprotocol_type st on s.subprotocol_type_id=st.subprotocol_type_id where x.experiment_id = %s order by subprotocol_number"
            self.cursor.execute(sql,(experiment_id,))
            sp_rows = self.cursor.fetchall()
            self.protocol_structure = []
            for sp_row in sp_rows:
                (subprotocol_id,subprotocol_number,subprotocol_type) = sp_row
                sp = {}
                sp['subprotocol_type'] = subprotocol_type
                sp['subprotocol_id'] = subprotocol_id
                sp['subprotocol_number'] = subprotocol_number
                sp['epochs'] = []
                sql = "select epoch_id,epoch_number,et.name,stimulus_power from epoch e join epoch_type et on e.epoch_type_id=et.epoch_type_id where e.subprotocol_id = %s order by epoch_number"
                self.cursor.execute(sql,(subprotocol_id,))
                ep_rows = self.cursor.fetchall()
                # stimulus_number is like a running count of epochs excluding power=0 epochs
                # it is used to group spike waveforms...
                stimulus_number = 0
                for ep_row in ep_rows:
                    (epoch_id,epoch_number,epoch_type,stimulus_power) = ep_row
                    ep = {}
                    ep['epoch_id'] = epoch_id
                    ep['epoch_number'] = epoch_number
                    ep['epoch_type'] = epoch_type
                    ep['stimulus_power'] = stimulus_power
                    if stimulus_power:
                        stimulus_number += 1
                        ep['stimulus_number'] = stimulus_number
                    sp['epochs'].append(ep)
                self.protocol_structure.append(sp)
        return self.protocol_structure
    
    def _add_property_averages(self,input,units):
        # takes as input an object representing protocol.properties.spikeWaveforms and computes property averages
        for category,category_data in input.items():
            firstFollow = category_data['firstFollow']
            for property in ('afterhyperpolarization','ahpTime','minDeriv','maxDeriv','height','riseTime','width'):
                values = {}
                for index,value in enumerate(category_data[property]):
                    values.setdefault('',[]).append(value)
                    if firstFollow[index]:
                        values.setdefault(firstFollow[index],[]).append(value)
                for filter in  ('','First','Follow'):
                    name = 'average' + filter + property[:1].upper() + property[1:]
                    units[name] = units.get(property,'')
                    if filter in values:
                        input[category][name] = self.ted_nan_median(values[filter])
                      #  print("{} {} {}".format(category,name,input[category][name]))
                    else:
                        input[category][name] = '_NaN_'
        return input,units

    def _get_staircase_source_subprotocol(self,source_id,subprotocol,source):
        source_subprotocol = {}
        subprotocol_type = subprotocol['subprotocol_type']
        subprotocol_id = subprotocol['subprotocol_id']
        if subprotocol_type == 'Staircase' or subprotocol_type == 'Supplemental Images':
            # get per-subprotocol info
            sql = "select sspt.name,property_value,units from source_subprotocol_property ssp join source_subprotocol_property_type sspt on ssp.source_subprotocol_property_type_id=sspt.source_subprotocol_property_type_id where source_id = %s and subprotocol_id = %s"
            self.cursor.execute(sql,(source_id,subprotocol_id))
            burst = {}
            burst['units'] = {}
            burst_properties = self.cursor.fetchall()
    #        print(burst_properties)
            for burst_property in burst_properties:
                (type,value,units) = burst_property
                burst[type] = value
                burst['units'][type] = units
            if subprotocol_type == 'Staircase':
                source_subprotocol['burst'] = burst
                # for this subprotocol type, also get per-burst properties
                sql = "select burst_number,start_index,end_index,duration,burst_frequency,spike_frequency,spike_count,duration_units,burst_frequency_units,spike_frequency_units from burst where source_id = %s and subprotocol_id= %s order by burst_number"
                self.cursor.execute(sql,(source_id,subprotocol_id))
                all_bursts = self.cursor.fetchall()
                for burst_instance in all_bursts:
                    (burst_number,start_index,end_index,duration,burst_frequency,spike_frequency,spike_count,duration_units,burst_frequency_units,spike_frequency_units) = burst_instance
                    burst.setdefault('n1List',[]).append(start_index)
                    burst.setdefault('n2List',[]).append(end_index)
                    burst.setdefault('burstDuration',[]).append(duration)
                    burst.setdefault('burstFrequency',[]).append(burst_frequency)
                    burst.setdefault('burstSpikeFrequency',[]).append(spike_frequency)
                    burst.setdefault('spikesPerBurst',[]).append(spike_count)
                    burst['units']['burstDuration'] = duration_units
                    burst['units']['burstFrequency'] = burst_frequency_units
                    burst['units']['burstSpikeFrequency'] = spike_frequency_units
                    burst['units']['spikesPerBurst'] = ''
            elif subprotocol_type == 'Supplemental Images':
                # for SI, the whole subprotocol is just this info
                source_subprotocol = burst
        if not subprotocol_type ==  'Supplemental Images':
            # get per-epoch info, which is called fi for staircase, ramp for ramp
            field_name = {'Staircase':'fi',
                          'Comb': 'comb',
                          'Ramp':'ramp'}
            fi = {}
            fi['units'] = {}
            epochs = subprotocol['epochs']
            for epoch in epochs:
                epoch_id = epoch['epoch_id']
                sql = "select sept.name,property_value,units from source_epoch_property sep join source_epoch_property_type sept on sep.source_epoch_property_type_id=sept.source_epoch_property_type_id where source_id = %s and epoch_id = %s"
                self.cursor.execute(sql,(source_id,epoch_id))
                all_fi_rows = self.cursor.fetchall();
                for fi_row in all_fi_rows:
                    (type,value,units) = fi_row
                    fi.setdefault(type,[]).append(value)
                    #assumed: units are the same for each epoch in a subprotocol
                    fi['units'][type] = units
            source_subprotocol[field_name[subprotocol_type]] = fi
            
            if not subprotocol_type ==  'Supplemental Images':
                # for each spike group, need a time array which is just an array of 201 time values incremented by sampleTime with zero in the center.  
                sample_time = float(source.get('sampleTime',0.001003669226))
                # this assumes spike_waveform length is 201....
                time = [x * sample_time - 100*sample_time for x in range(0,201)]
                # get spike waveform info
                # Spike waveforms live in SPIKE. During loading they should have been assigned an epoch_id for the epoch
                # during which they occur.  Here, collect spikes for this subprotocol based on this information
                spike_waveforms = {}
                sql = "select spike_id,spike_number,spike_waveform,evoked,epoch_number,e.stimulus_power,first from epoch e join spike s on e.epoch_id = s.epoch_id and e.subprotocol_id = %s and s.source_id = %s order by spike_number"
                self.cursor.execute(sql,(subprotocol_id,source_id))
                all_spikes = self.cursor.fetchall()
    #            print("spikes: {} for source {} sp {}".format(len(all_spikes),source_id,subprotocol_id))
                spike_units = {}
                data_by_spike = []
                for spike in all_spikes:
                    (spike_id,spike_number,spike_waveform,evoked,epoch_number,stimulus_power,first) = spike

                    # spike waveforms are sometimes null.  For now, skip those.
                    if spike_waveform is None:
                        continue
                    datum = {}
                    if evoked:
                        if first:
                            datum['firstFollow'] = 'First'
                        else:
                            datum['firstFollow'] = 'Follow'
                    else:
                        datum['firstFollow'] = ''
                    spike_waveform = dp.get_list_from_hex(spike_waveform,"d")
                    datum['allWaveforms'] = spike_waveform
                    # Ted's spikeIndex values are 1-indexed just like spikeNumber
                    datum['spikeIndex'] = spike_number
    #                print(datum)
                    datum['units'] = {}
                    sql = "select spt.name,value,units from spike_property sp join spike_property_type spt on sp.spike_property_type_id=spt.spike_property_type_id  where spike_id = %s"
                    self.cursor.execute(sql,(spike_id,))
                    all_properties = self.cursor.fetchall()
                    for property in all_properties:
                        (name,property_value,units) = property
                        if name == 'ahp':
                            name = 'afterhyperpolarization'
                        datum[name] = property_value
                        spike_units[name] = units

                    categories = ['All_spikes']
                    # Spontaneous / Stimulated_spikes depends on evoked
                    if evoked:
                        categories.append('Stimulated_spikes')
                        # which stimulus?
                        stimulus_number = subprotocol['epochs'][epoch_number - 1]['stimulus_number']
                        categories.append("Stimulus_{}".format(stimulus_number))
                    else:
                        categories.append('Spontaneous')

                    # now for each category, push the information onto the final data structure
                    for category in categories:
                        for property,val in datum.items():
    #                        if property == units:
    #                            continue
                            spike_waveforms.setdefault(category,{}).setdefault(property,[]).append(val)
    #                    if 'units' in datum:
    #                        spike_waveforms.setdefault(category,{})['units'] = datum['units']
                spike_waveforms,spike_units = self._add_property_averages(spike_waveforms,spike_units)
                for cat,cat_data in spike_waveforms.items():
                    # save mean waveform
                    spike_waveforms[cat]['meanWaveform'] = self.convert_nan(self._get_median_waveform(cat_data['allWaveforms']))
                    # and clean up individual waveforms
                    for i,wf in enumerate(cat_data['allWaveforms']):
                        cat_data['allWaveforms'][i] = self.convert_nan(wf)
                    # and add stupid time array
                    spike_waveforms[cat]['time'] = time
                    # and add a title
                    spike_waveforms[cat]['title'] = cat.replace('_',' ')
                    # add units
                    spike_units['allWaveforms'] = 'counts'
                    spike_units['spikeIndex'] = ''
                    spike_units['time'] = 'ms'
                    spike_waveforms[cat]['units'] = spike_units
                    # and delete firstFollow (which is not in real JSON)
                    del(spike_waveforms[cat]['firstFollow'])
                source_subprotocol['spikeWaveforms'] = spike_waveforms    
        source_subprotocol['protocolType'] = subprotocol_type
        return source_subprotocol

    def _get_median_waveform(self,matrix):
#        print(matrix)
        try:
            a = pandas.DataFrame(np.array(matrix,dtype=np.float))
        except ValueError:
            print(matrix)
            raise
        return pandas.DataFrame.quantile(a).tolist()

    def ted_nan_median(self,vals):
        """Ted used his own median function for some "averaging".  For an even number of elements it doesn't return
        the mean of the two central values.  It returns whichever central value is closest to the mean of all values.
        Recaputulate this seemingly odd behavior.
        """

        vals = [x for x in vals if x is not None and not x == 'NaN' and not math.isnan(x)]

        if len(vals) == 0:
            return None
        if len(vals) % 2:
            return np.median(vals)
        else:
            vals = sorted(vals)
            meanVal = np.mean(vals)
            i1 = int(-1 + len(vals)/2)
            i2 = i1 + 1
            nM1 = vals[i1]
            nM2 = vals[i2]
            if abs( nM1 - meanVal ) < abs( nM2 - meanVal ):
                return nM1
            else:
                return nM2
            
    def _get_source_protocol_json(self,source_id,source):
        """ protocol_json consists of a list of subprotocols; each subprotocol has a type (currently Staircase, Ramp, or Supplemental Images).  The representation of each of these is quite different.  
        """
        protocol_structure = self._get_protocol_structure()
        source_protocol = []
        for subprotocol in protocol_structure:
            subprotocol_type = subprotocol['subprotocol_type']
            if subprotocol_type == 'Staircase':
                source_protocol.append(self._get_staircase_source_subprotocol(source_id,subprotocol,source))
            elif subprotocol_type == 'Ramp':
                source_protocol.append(self._get_staircase_source_subprotocol(source_id,subprotocol,source))
            elif subprotocol_type == 'Comb':
                source_protocol.append(self._get_staircase_source_subprotocol(source_id,subprotocol,source))
            elif subprotocol_type == 'Supplemental Images':
                source_protocol.append(self._get_staircase_source_subprotocol(source_id,subprotocol,None))
        return source_protocol
    
    def _add_source_data(self):
        sql = "select * from source where analysis_id=%s order by source_number";
        self.dict_cursor.execute(sql,(self.analysis_id,))
        all_rows = self.dict_cursor.fetchall()
        data = self.json_data
        j_met = data['analysis']['metadata']
        for row in all_rows:
            source_id = row['SOURCE_ID']
            source_number = row['SOURCE_NUMBER']
            source_index = source_number - 1
            data['analysis'].setdefault('sources',[]).append({})
            if not source_index == len(data['analysis']['sources']) - 1:
                raise Exception("incorrect source array length ({}) for index {}".format(len(data['analysis']['sources']),source_index))
            s = self.json_data['analysis']['sources'][source_index]
            s['git'] = row.get('GIT',None)
            # this git value is also in analysis, but I am not loading it.  For now get it here (for files with sources)
            if not 'git' in data['analysis']:
                data['analysis']['git'] = s['git']
            s['userSelected'] = row.get('USER_SELECTED',None)
            s['properties'] = {}
#            s['properties']['protocol'] = json.loads(row.get('PROTOCOL_JSON',None))
            segment_method = self.get_name('SEGMENT_METHOD',row.get('SEGMENT_METHOD_ID',None))
            s['segmentMethod'] = segment_method
            select_method = self.get_name('SELECT_METHOD',row.get('SELECT_METHOD_ID',None))
            s['selectMethod'] = select_method
        # blobs
            pixel_idx_list = dp.get_list_from_hex(row['PIXEL_INDICES'],'i')
            s['PixelIdxList'] = [[x] for x in pixel_idx_list]
            pixel_weights = dp.get_list_from_hex(row['PIXEL_WEIGHTS'],'f')
            s['pixelWeights'] = [[x] for x in pixel_weights]
            s['sourceImage'] = self.convert_nan(dp.get_list_from_hex(row['SOURCE_IMAGE'],'d'))
            raw_trace = self.convert_nan(dp.get_list_from_hex(row['RAW_TRACE'],'f'))
            raw_trace = [[x] for x in raw_trace]
            s['rawTrace'] = raw_trace
            trace = self.convert_nan(dp.get_list_from_hex(row['TRACE'],'f'))
            trace = [[x] for x in trace]
            s['trace'] = trace
        # store somapixels here temporarily but it goes in quality later...
            soma_pixels = dp.get_list_from_hex(row['SOMA_PIXELS'],'i')

            soma_pixels = [[x] for x in soma_pixels]
            
            s['somaPixels'] = soma_pixels
            s['movieSize'] = j_met['size']
            s['timeDim'] = j_met['timeDim']
        # crosstalk
            self._add_crosstalk_parameters(source_id,s)
        # quality
            self._add_source_quality(source_id,s)
        # spikes and their properties
            self._add_spike_data(source_id,s)
        # source protocol json
            s['properties']['protocol'] = self._get_source_protocol_json(source_id,s)
        print(source_id)
        print(json.dumps(s))
        raise Exception
    
    def create_json(self):
        """Create and store in self.json_data a data structure (a complicated dict of lists and dicts) 
        that replicates analysis JSON. The internal method names are basically self-explanatory.
        """
        if self.cursor is None:
            self.connect()
        c = self.cursor
        dc = self.dict_cursor
        # based on the provided experiment_id, build a data structure to be converted to JSON
        self._add_analysis_data()
        self._add_experiment_data()
        self._add_experiment_parameter_data()
        self._add_plate_data()
        self._add_well_data()
        self._add_fov_data()
        self._add_analysis_options()
        self._add_random_seed()
        self._add_compound_data()
        self._add_supplemental_images()
        self._add_good_frames()
        self._add_supplemental_traces()
        self._add_source_data()
        return self.json_data
