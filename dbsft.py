import logging
from optodb import OptoDB
from qsmysql import get_qsmysql
import numpy
import csv
import os
import re
import sys

default_archive_root = "/mnt/storage/internalData/sftArchive"
if os.name == 'nt':
    default_archive_root = "T:\sftArchive"
elif sys.platform == 'darwin':
    default_archive_root = "/Volumes/Internal Data/sftArchive"

class dbSFT:
    """ Class for building SFT from database based on a list of input
    experment_ids.  Because SFTs can be large, it avoids constructing
    the entire table in memory; instead, it creates an SFT for each
    individual experiment_id, then merges them into one big file, and
    then deletes the individual files.
    """

    def __init__(self,db=None,host=None,schema=None,instance=None,user=None,password=None,port=3306,verbose=False,testing=False,output_dir='./sft_build',output_file='sft.csv',supplemental_metadata=[],archive_root=default_archive_root,use_archived_data=True,exclude_failed_experiments=False,add_qsp_compound_data=False):
        # db connection defaults
        # if no connection info is provided, connect to optodb prod; but, if any connection info is provided, honor that.
        if (schema or instance) and (db or host):
            logging.warning("dbSFT expects db connection as EITHER db + host + port OR schema + instance.  It appears elements of both have been provided (db={},host={},port={},schema={},instance={}).  Schema and instance will be honored, and host/port/db values will be used only as fallbacks.".format(db,host,port,schema,instance))
        if not (db or host or schema or instance):
            logging.warning("No db connection information has been provided.  Defaulting to shema = 'optodb', instance = 'prod'.")
            schema = 'optodb'
            instance = 'prod'
        # otherwise, pass everything on to optodb (which will pass it along to qsmysql
        self.db = db
        self.host = host
        self.user = user
        self.schema = schema
        self.instance = instance
        self.password = password
        self.port = port
        self.verbose = verbose
        self.testing = testing
        self.output_dir = output_dir
        self.output_file = output_file
        self.experiment_ids = []
        self.experiment_files = []
        self.supplemental_metadata = list(supplemental_metadata)
        self.archive_root = archive_root
        self.use_archived_data = use_archived_data
        if use_archived_data and not os.path.isdir(archive_root):
            logging.warning("use_archived_data = True, but archive_root {} doesn't exist or isn't a directory.".format(archive_root))
        self.add_qsp_compound_data = add_qsp_compound_data
        self.qsp_compound_data = {}
        self.ramp_first = {}
        self.csv_write_mode = "w"
        self.exclude_failed_experiments = exclude_failed_experiments
        self.failed_experiments = []
        if sys.version_info[0] < 3:
            self.csv_write_mode = "wb"
        # Most of these get passed on to the OptoDB object
        odb = OptoDB()
        odb.db = self.db
        odb.host = self.host
        odb.port = self.port
        odb.schema = self.schema
        odb.instance = self.instance
        odb.user = self.user
        odb.password = self.password
        odb.testing = self.testing
        odb.verbose = self.verbose
        odb.connect()
        self.odb = odb
        self.source_data = {}
        self.all_features = set()
        self.feature_type_id = {}
        normalize_pattern = re.compile(r'(.*)(minDeriv|maxDeriv|ahp|preMaxConcavity|postMaxConcavity)(.*)');
        self.normalize_pattern = normalize_pattern

    # get/set methods for experiment_ids and supplemental_metadata,
    # because if the attribute is just changed from MATLAB it comes in as a tuple
    def set_experiment_ids(self,experiment_ids=None):
        if experiment_ids is not None:
            # do some processing to normalize MATLAB input (which comes in as a tuple of floats, or sometimes a float, why not?)
            try:
                self.experiment_ids = [int(x) for x in experiment_ids]
            except TypeError:
                self.experiment_ids = [experiment_ids]
        return self.experiment_ids

    def set_supplemental_metadata(self,supplemental_metadata=None):
        if supplemental_metadata is not None:
            # do some processing to normalize MATLAB input (which comes in as a tuple)
            self.supplemental_metadata = [str(x) for x in supplemental_metadata]
        return self.supplemental_metadata


    def build_sft(self):
        """ Build an SFT for the input experiment_ids.  Rather than try to hold the entire SFT in memory, this
        method writes a separate CSV file for each experiment, then combines them at the end.  The individual
        files get written to dbsft.output_dir, and the final combined file is written in the same directory and
        called dbsft.output_file.
        """
        self.build_sfts();
        output_full_path = self.combine_csvs()
        logging.info("Done")
        return output_full_path

    def get_features(self,experiment_id):
        """ For a single experiment_id, calculate all feature values and store them in self.source_data (to be written to a file
        or to the database.
        """
        self.source_data = {}
        # try to get all but supplemental metadata from save file
        archive_source_data = None
        if self.use_archived_data:
            archive_source_data = self.read_archive_file(experiment_id=experiment_id)
        if archive_source_data:
            self.source_data = archive_source_data
        else:
            # failing that, generate it on the fly
            try:
                self.get_source_properties(experiment_id)
                self.get_quality_properties(experiment_id)
                self.get_spike_properties(experiment_id)
                self.get_source_subprotocol_properties(experiment_id)
                self.get_source_epoch_properties(experiment_id)
            except Exception as e:
                raise(e)
        for source_id in self.source_data:
            if experiment_id in self.failed_experiments:
                self.source_data[source_id]['experimentFailed'] = 1
            else:
                self.source_data[source_id]['experimentFailed'] = 0
        self.all_features.add('experimentFailed')
        self.get_supplemental_metadata(experiment_id)
        if self.add_qsp_compound_data:
            self.get_qsp_compound_data(experiment_id)

    def get_archive_location(self,experiment_id = None,analysis_id = None):
        archive_location = None
        if experiment_id:
            analysis_id = self.get_analysis_id(experiment_id)
        if analysis_id:
            m = re.match(r'\d+(\d{3})',str(analysis_id))
            subdir = m.group(1)
            analysis_string = "{:07}".format(analysis_id)
            file_name = analysis_string + ".sft.csv"
            archive_location = os.path.join(self.archive_root,subdir,file_name)
        return archive_location

    def get_analysis_id(self,experiment_id):
        sql = "select analysis_id from analysis where experiment_id = %s"
        row = self.odb.qsm.query(query_string=sql, parameters=(experiment_id,))
        try:
            (analysis_id,) = row[0]
        except TypeError as e:
            if row is None:
                raise Exception("No analysis_id found for experiment_id {}".format(experiment_id))
            else:
                raise(e)
        return analysis_id

    def read_archive_file(self,experiment_id=None,analysis_id=None):
        if experiment_id:
            analysis_id = self.get_analysis_id(experiment_id)
        archive_location = self.get_archive_location(analysis_id=analysis_id)
        source_data = {}
        if archive_location:
            try:
                with open(archive_location) as input_file:
                    dict_reader = csv.DictReader(input_file)
                    for row in dict_reader:
                        source_id = int(row['SourceID'])
                        for key,val in row.items():
                            source_data.setdefault(source_id,{})[key] = val
                            self.all_features.add(key)
            except IOError:
                logging.warning("No archive file was found for analysis {}".format(analysis_id))
                return None
            except Exception as e:
                raise(e)
            return source_data

    def archive_sft(self,analysis_id):
        archive_full_path = self.get_archive_location(analysis_id=analysis_id)
        sql = "select experiment_id,loading_completed from analysis where analysis_id = %s"
        row = self.odb.qsm.query(query_string=sql, parameters=(analysis_id,))[0]
        (experiment_id,loading_completed) = row
        if loading_completed:
            logging.info("Creating SFT for analysis {} (experiment {})".format(analysis_id,experiment_id))
            self.get_features(experiment_id)
            archive_dir = os.path.dirname(archive_full_path)
            archive_file = os.path.basename(archive_full_path)
            output_file = self.write_csv(experiment_id,output_file=archive_file,output_dir=archive_dir)
            self.all_features = set()
            self.source_data = {}
            return output_file
        else:
            logging.info("Skipping creation of SFT for analysis {} (experiment {}) because loading is incomplete.".format(analysis_id,experiment_id))
            return "(not saved; loading incomplete)"

    def update_failed_experiments(self):
        instring = ",".join([str(x) for x in self.experiment_ids])
        sql = "select experiment_id from experiment_failure where experiment_id in ({})".format(instring)
        all_rows = self.odb.qsm.query(sql)
        for row in all_rows:
            (experiment_id,) = row
            self.failed_experiments.append(experiment_id)

    def build_sfts(self):
        """ Build a SFT for each of the input experiment_ids.
        """
        experiment_ids = self.experiment_ids
        self.update_failed_experiments()
        skip = []
        if self.exclude_failed_experiments:
            skip = self.failed_experiments
#        self.odb.connect()
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        total_ids = len(experiment_ids)
        count = 1
        # iterate over experiment_ids; for each, gather the source/feature data, write it to a file,
        # then clear it before moving on to the next experiment_id.
        for experiment_id in experiment_ids:
            if experiment_id in skip:
                logging.info("Skipping experiment {} ({}/{}) because the experiment is marked as failed.".format(experiment_id,count,total_ids))
                count+=1
                continue
            logging.info("Processing experiment {} ({}/{})".format(experiment_id,count,total_ids))
            count += 1
            self.get_features(experiment_id)
            experiment_file = self.write_csv(experiment_id)
            self.experiment_files.append(experiment_file)
        # self.all_features and self.source_data only contain information from the last experiment_id,
        # and that data has been written to disk, so clear it out
        self.all_features = set()
        self.source_data = {}
        logging.info("Done")

    def get_spike_properties(self,experiment_id=None):
        """ get spike properties from the SPIKE table, normalizing where appropriate and
        taking medians to get summary values.

        Like the other "get" methods, this was originally written to be called for all experiment_ids, but
        if (as is often the case) there are a lot, this can use too much memory, so these methods can also be
        run on one experiment_id as a time by passing a value.  If no experiment_id is passed, it will query
        across all self.experiment_ids values at once.
        """
        experiment_ids = self.experiment_ids
        normalize_pattern = self.normalize_pattern
        if experiment_id is not None:
            experiment_ids = [experiment_id]
        c = self.odb.cursor
        d = self.odb.qsm.dict_cursor;

        # get _VALUE columns from spike
        sql  = "select  distinct column_name from information_schema.columns where table_name='spike' and column_name like '%_VALUE' and column_name not like '%TRACE%'";
        all_rows = self.odb.qsm.query(sql)
        value_columns = []
        for row in all_rows:
            (column,) = row
            value_columns.append(column)
        sql = "select so.source_id,sp.spike_id,et.name as epoch_type,epoch_number,evoked,first,e.stimulus_power as epoch_power,sp.epoch_id,{} from experiment x join analysis a on x.experiment_id=a.experiment_id join source so on so.analysis_id=a.analysis_id join spike sp on so.source_id=sp.source_id join epoch e on sp.epoch_id = e.epoch_id join epoch_type et on et.epoch_type_id = e.epoch_type_id where sp.project_id=x.project_id and x.experiment_id in ({})".format(",".join(value_columns),",".join([str(x) for x in experiment_ids]));
        all_rows = self.odb.qsm.query(sql, use_dict_cursor=True)
        spike_property_data = {}
        for row in all_rows:
            property_values = {}
            for k,v in row.items():
                if "_VALUE" in k:
                    spike_property_type_name = k.replace("_VALUE","")
                    property_values[spike_property_type_name] = v;
            # for each spike and property_type, add values to appropriate 'buckets' for later averaging
            # Buckets are based on epoch type, first/follow, evoked/spontaneous, etc.
            if row['epoch_type'] == 'Staircase':
                row['epoch_type'] = 'SC'
            evoked_label = None
            if row['epoch_power'] == 0 or not row['evoked']:
                # include all spikes in zero-power epochs in Spontaneous PLUS non-evoked spikes from other epochs
                evoked_label = 'Spontaneous'
            elif row['evoked']:
                # for non-zero-power epochs, only include evoked spikes in AllStim
                evoked_label = 'AllStim'
            for property_type,value in property_values.items():
                full_property_types = []
                # construct and add name for "by-epoch-number" bucket
                # for staircases and ramps, only include evoked. This is different than Ted's code but has been
                # blessed as a better way to do it.
                # For zero-power epochs, include all spikes in these bins
                if row['evoked'] or row['epoch_power'] == 0:
                    full_property_types.append("_".join([str(x) for x in (row['epoch_type'],row['epoch_number'],property_type)]))
                # construct and add name for "by-evoked-label" bucket, if evoked_label has a value
                if evoked_label is not None:
                    full_property_types.append("_".join([str(x) for x in (row['epoch_type'],evoked_label,property_type)]))
                # for each bucket, add to first, follow, and unrestricted sub-buckets, treating ramps and sc the same
                for full_property_type in full_property_types:
                    # unrestricted (first + follow + neither)
                    spike_property_data.setdefault(row['source_id'],{}).setdefault(full_property_type,{})[row['spike_id']] = value
                    # first or follow.  Note that the first spike in zero-power epochs is marked in the db as "first".  For non-zero-power epochs,
                    # the first spike during stimulation is "first", and only subsequent spikes during stimulation should be considered "follow"
                    if row['first']:
                        spike_property_data.setdefault(row['source_id'],{}).setdefault(full_property_type + "_First",{})[row['spike_id']] = value
                    elif row['epoch_power'] == 0 or row['evoked']:
                        # only include a spike in "follow" if it is not first, is in a zero-power_epoch, or is evoked (during stim).
                        spike_property_data.setdefault(row['source_id'],{}).setdefault(full_property_type + "_Follow",{})[row['spike_id']] = value

        logging.debug("Grouped spike query")
        # now iterate over buckets, normalize if appropriate, and summarize by taking median
        for source_id  in spike_property_data:
            for property in spike_property_data[source_id]:
                match = normalize_pattern.match(property)
                if (match):
                    # if this is a field requiring normalization, get the bucket name for the corresponding
                    # height parameter (which is used as the denominator in normalization)
                    prefix = match.group(1)
                    suffix = match.group(3)
                    if prefix is None:
                        prefix = ''
                    if suffix is None:
                        suffix = ''
                    # construct the corresponding height bucket name
                    height_property = "{}height{}".format(prefix,suffix)
                    if height_property in spike_property_data[source_id]:
                        # normalize the individual spike values
                        for spike_id in spike_property_data[source_id][property]:
                            if spike_property_data[source_id][property][spike_id] and spike_property_data[source_id][height_property][spike_id]:
                                spike_property_data[source_id][property][spike_id] /= spike_property_data[source_id][height_property][spike_id]
                # now summarize individual values by taking median
                # Ted's code uses equivalent of ted_median, but I will use numpy.median by consensus of the analysis group
                median_value = numpy.nanmedian(numpy.array(list(spike_property_data[source_id][property].values()),dtype=numpy.float))
                # replace individual values with median
                self.source_data.setdefault(source_id,{})[property] = median_value
                # add this property to the list of all features (for later combination of experiment_ids).
                self.all_features.add(property)
        logging.debug("Summarized spike query")

    def get_source_subprotocol_properties(self,experiment_id=None):
        """Add values from SOURCE_SUBPROTOCOL_PROPERTIES

        Like the other "get" methods, this was originally written to be called for all experiment_ids, but
        if (as is often the case) there are a lot, this can use too much memory, so these methods can also be
        run on one experiment_id as a time by passing a value.  If no experiment_id is passed, it will query
        across all self.experiment_ids values at once.
        """
        experiment_ids = self.experiment_ids
        if experiment_id is not None:
            experiment_ids = [experiment_id]
        # run the query
        sql = "select ssp.source_id,sp.subprotocol_number,ssp.property_value,sspt.name,st.name from experiment x join subprotocol sp on x.protocol_id=sp.protocol_id join source_subprotocol_property ssp on ssp.subprotocol_id=sp.subprotocol_id join source_subprotocol_property_type sspt on ssp.source_subprotocol_property_type_id = sspt.source_subprotocol_property_type_id join subprotocol_type st on st.subprotocol_type_id=sp.subprotocol_type_id where experiment_id in (" + ",".join([str(x) for x in experiment_ids]) + ")"
        all_rows = self.odb.qsm.query(sql)
        # iterate over returned rows and save source information
        for row in all_rows:
            (source_id,subprotocol_number,value,property,subprotocol_type) = row
            full_property_type = "_".join([str(x) for x in (subprotocol_type,subprotocol_number,property)])
            self.source_data.setdefault(source_id,{})[full_property_type] = value
            self.all_features.add(full_property_type)

    def get_source_epoch_properties(self,experiment_id):
        """Get data from SOURCE_EPOCH_PROPERTY table.

        Like the other "get" methods, this was originally written to be called for all experiment_ids, but
        if (as is often the case) there are a lot, this can use too much memory, so these methods can also be
        run on one experiment_id as a time by passing a value.  If no experiment_id is passed, it will query
        across all self.experiment_ids values at once.
        """

        experiment_ids = self.experiment_ids
        if experiment_id is not None:
            experiment_ids = [experiment_id]
        sql = "select sep.source_id,e.epoch_number,sep.property_value,sept.name,et.name from experiment x join subprotocol sp on sp.protocol_id=x.protocol_id join epoch e on sp.subprotocol_id=e.subprotocol_id join source_epoch_property sep on sep.epoch_id=e.epoch_id join source_epoch_property_type sept on sep.source_epoch_property_type_id = sept.source_epoch_property_type_id join epoch_type et on e.epoch_type_id=et.epoch_type_id where experiment_id in (" + ",".join([str(x) for x in experiment_ids]) + ")"
        all_rows = self.odb.qsm.query(sql)
        for row in all_rows:
            (source_id,epoch_number,value,property,epoch_type) = row
            if epoch_type == 'Ramp':
                full_property_type = "_".join([str(x) for x in (epoch_type,epoch_number,property)])
            elif epoch_type == 'Staircase':
                full_property_type = "_".join([str(x) for x in ('SC',epoch_number,property)])
            elif epoch_type == 'Comb':
                full_property_type = "_".join([str(x) for x in (epoch_type,epoch_number,property)])
            else:
                full_property_type = "_".join([str(x) for x in (epoch_type,property)])
            self.source_data.setdefault(source_id,{})[full_property_type] = value
            self.all_features.add(full_property_type)

    def get_quality_properties(self,experiment_id=None):
        """ Add data from SOURCE_QUALITY_PROPERTY table.

         Like the other "get" methods, this was originally written to be called for all experiment_ids, but
        if (as is often the case) there are a lot, this can use too much memory, so these methods can also be
        run on one experiment_id as a time by passing a value.  If no experiment_id is passed, it will query
        across all self.experiment_ids values at once.
        """

        experiment_ids = self.experiment_ids
        if experiment_id is not None:
            experiment_ids = [experiment_id]
        sql = "select s.source_id,sqpt.name,property_value from analysis a join source s on s.analysis_id=a.analysis_id join source_quality_property sqp on s.source_id=sqp.source_id join source_quality_property_type sqpt on sqp.source_quality_property_type_id=sqpt.source_quality_property_type_id where a.experiment_id in (" + ",".join([str(x) for x in experiment_ids]) + ")"
        all_rows = self.odb.qsm.query(sql)
        for row in all_rows:
            (source_id,property,value) = row
            self.source_data.setdefault(source_id,{})[property] = value
            self.all_features.add(property)


    def get_qsp_compound_data(self,experiment_id=None):
        """ Add QSP-derived compound data if existing metadata includes a barcode and well location
        """
        experiment_ids = self.experiment_ids
        if experiment_id is not None:
            experiment_ids = [experiment_id]
        # look for barcode and wellId in the metadata
        sql = "select experiment_id,xpt.name,parameter_value from experiment_parameter xp join experiment_parameter_type xpt on xpt.experiment_parameter_type_id=xp.experiment_parameter_type_id where xpt.name in ('compoundPlateBarcode','wellId') and experiment_id in (" + ",".join([str(x) for x in experiment_ids]) + ")"
        all_rows = self.odb.qsm.query(sql)
        experiment_data = {}
        for row in all_rows:
            (experiment_id,type,value) = row
            experiment_data.setdefault(experiment_id,{})[type] = value

        # for each experiment_id, add any available drug information
        for experiment_id,experiment in experiment_data.items():
            # get drug information for this barcode and well
            compound_data = self.get_compound_data(experiment.get('compoundPlateBarcode',None),experiment.get('wellId',None))
            # if there is data, fold it into the other metadata
            if compound_data:
                for k,v in compound_data.items():
                    experiment[k] = v
                # now add results to every source for this experiment
                sql = "select experiment_id,source_id from analysis a join source so on so.analysis_id=a.analysis_id where experiment_id in (" + ",".join([str(x) for x in experiment_ids]) + ")"
                all_rows = self.odb.qsm.query(sql)
                for row in all_rows:
                    (experiment_id,source_id) = row
                    for parameter_type,value in experiment.items():
                        self.source_data.setdefault(source_id,{})[parameter_type] = value
                        self.all_features.add(parameter_type)

    def get_compound_data(self,input_barcode,input_well_location):
        """ Given a barcode and well location (e.g. 'A01'), look up compound info in QSP
        """
        # if either is missing, return nothing
        if not input_barcode and input_well_location:
            return None
        # if cached data includes this barcode, send cached result
        if input_barcode in self.qsp_compound_data:
            return self.qsp_compound_data[input_barcode].get(input_well_location,{})
        else:
        # otherwise, look it up (caching all data for the plate in question)
            sql = "select barcode,well_number,compound_id,batch_id,concentration,concentration_units,well_count,assay_dilution_factor from compound_plate cp join compound_plate_contents cpc on cp.compound_plate_id=cpc.compound_plate_id where barcode = %s and (deprecated is null or deprecated = 0)"
            qsp = self._connect_to_qsp()
            all_rows = qsp.query(query_string=sql,parameters=(input_barcode,))
            for row in all_rows:
                (barcode,well_number,compound_id,batch_id,concentration,units,well_count,assay_dilution_factor) = row
                if batch_id:
                    compound_id = compound_id +  ":" + str(batch_id)
                well_location = self.get_well_location(well_count,well_number)
                if assay_dilution_factor:
                    concentration = concentration/assay_dilution_factor
                drug_info = {'drug1':compound_id,
                             'drug1Concentration':concentration,
                             'drug1ConcentrationUnits':units}
                self.qsp_compound_data.setdefault(barcode,{})[well_location] = drug_info
            return self.qsp_compound_data.get(input_barcode,{}).get(input_well_location,{})

    def get_well_location(self,well_count,well_number):
        # convert 1-indexed well number to well location ("A01") based on number of wells
        if well_count == 96:
            rows = 8
            columns = 12
        elif well_count == 384:
            rows = 16
            columns = 24
        else:
            raise ValueError("Invalid well count: {}".format(well_count))
        row_index = int((well_number-1)/(columns))
        row_letter = chr(65 + row_index)
        col_index = (well_number - 1) % columns
        col_number = col_index + 1
        well_location = "{}{:02d}".format(row_letter,col_number)
        return well_location

    def _connect_to_qsp(self):
        """ Get a connection to phtsp, which is where the QSP data live
        """
        instance = self.instance or 'prod'
        qsm = get_qsmysql(schema='phtsp',instance = instance)
        return qsm

    def get_supplemental_metadata(self,experiment_id=None):
        """ For every experiment_parameter_type name listed in supplemental_metadata, add a column with
        the (per-experiment) value to every source
        """

        lower_supplemental_metadata = [x.lower() for x in self.supplemental_metadata];
        if not len(self.supplemental_metadata):
            return

        experiment_ids = self.experiment_ids
        if experiment_id is not None:
            experiment_ids = [experiment_id]
        # run the query
        sql = "select experiment_id,xpt.name,parameter_value from experiment_parameter xp join experiment_parameter_type xpt on xpt.experiment_parameter_type_id=xp.experiment_parameter_type_id where experiment_id in (" + ",".join([str(x) for x in experiment_ids]) + ")"
        parameter_data = {}
        all_rows = self.odb.qsm.query(sql)
        for row in all_rows:
            (experiment_id,parameter_type,value) = row
            if parameter_type.lower() in lower_supplemental_metadata:
                parameter_data.setdefault(experiment_id,{})[parameter_type.lower()] = value
        sql = "select experiment_id,source_id from analysis a join source so on so.analysis_id=a.analysis_id where experiment_id in (" + ",".join([str(x) for x in experiment_ids]) + ")"
        all_rows = self.odb.qsm.query(sql)
        for row in all_rows:
            (experiment_id,source_id) = row
            for parameter_type in self.supplemental_metadata:
                value = parameter_data.get(experiment_id,{}).get(parameter_type.lower(),"")
                self.source_data.setdefault(source_id,{})[parameter_type] = value
                self.all_features.add(parameter_type)

    def get_experiment_parameter_data(self,experiment_id=None):
        """ Get some fields from experiment_parameter (that used to come from well and plate tables)
        """
        experiment_ids = self.experiment_ids
        if experiment_id is not None:
            experiment_ids = [experiment_id]
        c  = self.odb.qsm.cursor
        experiment_parameter_data = {}
        column_name = {'well':'WellNumber',
                       'cellid':'CellId',
                       'wellid':'WellDescription',
                       'celltype':'CellType',
                       'genotype':'Genotype',
                       'dishid':'DishId',
                       'plateid':'PlateId',
                       'platenumber':'PlateNumber',
                       'platetype':'PlateType',
                       'dishtype':'DishType'}
        fields = list(column_name.keys())
        columns = list(column_name.values())
        instring1 = "('" + "','".join(fields) + "')"
        instring2 = "(" + ",".join([str(x) for x in experiment_ids]) + ")"
        for experiment_id in experiment_ids:
            for column in columns:
                experiment_parameter_data.setdefault(experiment_id,{})[column] = None
        sql = "select xp.experiment_id,xpt.name,xp.parameter_value from experiment_parameter xp join experiment_parameter_type xpt on xpt.experiment_parameter_type_id=xp.experiment_parameter_type_id where xpt.name in {} and xp.experiment_id in {}".format(instring1,instring2)
        all_rows = self.odb.qsm.query(sql)
        for row in all_rows:
            (experiment_id,parameter_name,value) = row
            column = column_name[parameter_name.lower()]
            experiment_parameter_data.setdefault(experiment_id,{})[column] = value
        return experiment_parameter_data

    def get_source_properties(self,experiment_id=None):
        """ Get data from SOURCE_PROPERTIES table, and also metadata from the experiment, plate, and well tables
        """

        experiment_ids = self.experiment_ids
        if experiment_id is not None:
            experiment_ids = [experiment_id]
        experiment_data = {}

        # run the query
        sql = "select x.experiment_id,imaging_start as ImagingStart,prj.name as Project,per.email as Operator,sc.name as Scope,w.well_number as WellNumber,w.cell_id as CellId,w.description as WellDescription,w.cell_type as CellType,w.genotype as Genotype,p.dish_id as DishId,p.plate_identifier as PlateId,p.plate_number as PlateNumber,p.plate_type as PlateType,f.fov_number as FOVNumber from experiment x left join plate p on p.plate_id=x.plate_id left join well w on x.well_id=w.well_id left join fov f on x.fov_id=f.fov_id left join person per on per.person_id=x.operator_id left join project prj on prj.project_id=x.project_id left join scope sc on sc.scope_id=x.scope_id where x.experiment_id in (" + ",".join([str(x) for x in experiment_ids]) + ")";

        sql = "select x.experiment_id,imaging_start as ImagingStart,prj.name as Project,per.email as Operator,sc.name as Scope,f.fov_number as FOVNumber from experiment x left join fov f on x.fov_id=f.fov_id left join person per on per.person_id=x.operator_id left join project prj on prj.project_id=x.project_id left join scope sc on sc.scope_id=x.scope_id where x.experiment_id in (" + ",".join([str(x) for x in experiment_ids]) + ")";
        all_rows = self.odb.qsm.query(sql, use_dict_cursor=True)
        for row in all_rows:
            expt_id = row['experiment_id']
            for field,val in row.items():
                experiment_data.setdefault(expt_id,{})[field] = val

        experiment_parameter_data = self.get_experiment_parameter_data(experiment_id)
        for expt_id in experiment_parameter_data:
            for field in experiment_parameter_data[expt_id]:
                logging.debug("{} = {}".format(field,experiment_parameter_data[expt_id][field]))
                experiment_data[expt_id][field] = experiment_parameter_data[expt_id][field]

        sql = "select experiment_id,source_id,source_number,a.analysis_id from analysis a join source s on s.analysis_id=a.analysis_id where experiment_id in (" + ",".join([str(x) for x in experiment_ids]) + ")"
        all_rows = self.odb.qsm.query(sql)
        for row in all_rows:
            experiment_id,source_id,source_number,analysis_id = row
            self.source_data.setdefault(source_id,{})['ExperimentID'] = experiment_id
            self.source_data.setdefault(source_id,{})['AnalysisID'] = analysis_id
            self.source_data.setdefault(source_id,{})['SourceID'] = source_id
            self.source_data.setdefault(source_id,{})['SourceNumber'] = source_number
            self.all_features.add('ExperimentID')
            self.all_features.add('AnalysisID')
            self.all_features.add('SourceID')
            self.all_features.add('SourceNumber')
            for field,val in experiment_data[experiment_id].items():
                self.source_data[source_id][field] = val
                self.all_features.add(field)

    def combine_csvs(self):
        """ Combine individual per-experiment .csv files (which are named by experiment_id) into one big output
        table containing data for all requested experiments
        """
        logging.info("Pooling individual experiment files.")
        # first, delete any existing file with the output file name
        try:
            os.remove(os.path.join(self.output_dir,self.output_file))
        except OSError:
            pass
        # find all .csv files in output_dir
        all_files = self.experiment_files
        all_features = set()
        for file in all_files:
            if file.endswith(".csv"):
                # open the file and read with dict_reader
                with open(os.path.join(self.output_dir,file),"r") as input_file:
                    dict_reader = csv.DictReader(input_file)
                    for feature in dict_reader.fieldnames:
                        all_features.add(feature)

        # Some fields are "prime" in that they should appear first...
        prime = ['Project','Operator','Scope','WellNumber','CellId','WellDescription','CellType','Genotype','DishId','PlateId','PlateNumber','PlateType','FOVNumber']
        # It is easiest to add these sequentially to the beginning, so reverse sort so that the one added last will end up at the beginning...
        prime = list(prime)
        prime.sort(reverse=True)

        # After the primes, add the requested supplemental metadata fields if any
        # for some reason when run from matlab this ends up being a tuple...
        sm = list(self.supplemental_metadata)
        sm.sort(reverse=True)

        prime =  sm + prime
        # I want SourceID and ExperimentID fields in the first two rows, so delete them and then add them at the
        # beginning

        if 'SourceID' in all_features:
            all_features.remove('SourceID')
        if 'ExperimentID' in all_features:
            all_features.remove('ExperimentID')
        if 'AnalysisID' in all_features:
            all_features.remove('AnalysisID')
        for field in prime:
            if field in all_features:
                all_features.remove(field)
        all_features = list(all_features)
        all_features.sort()
        for field in prime:
            all_features.insert(0,field)
        all_features.insert(0,'AnalysisID')
        all_features.insert(0,'ExperimentID')
        all_features.insert(0,'SourceID');
        # headers = [x.replace('1','',1) for x in all_features if x.startswith('1')];
        # write the big file
        output_full_path = os.path.join(self.output_dir,self.output_file)
        with open(output_full_path,self.csv_write_mode) as output_file:
            dict_writer = csv.DictWriter(output_file,all_features)
            dict_writer.writeheader()
            for file in all_files:
                if file.endswith(".csv"):
                    with open(os.path.join(self.output_dir,file),"r") as input_file:
                        dict_reader = csv.DictReader(input_file)
                        for row in dict_reader:
                            if not row['ExperimentID']:
                                raise Exception("No experiment_id for {}".format(file))
                            dict_writer.writerow(row)
            logging.info("Pooled output file is {}".format(output_file.name));
        self.clean_up()
        return output_full_path

    def load_sft(self):
        """Load current source_data into the database
        """
        for source_id,datum in self.source_data.items():
            sql = "delete from source_feature where source_id = %s"
            self.odb.qsm.query(sql,attempts=10,parameters=(source_id,))
            for feature_type in self.all_features:
                value = datum.get(feature_type,None)
                if isinstance(value,(float,int)):
                    feature_type_id = self.feature_type_id.get(feature_type,self.odb.qsm.get_object_id('feature_type',feature_type))
                    self.feature_type_id[feature_type] = feature_type_id
                    self.odb.qsm.insert('source_feature',{'source_id':source_id,'feature_type_id':feature_type_id,'value':value})

    def write_csv(self,experiment_id,output_file=None,output_dir=None):
        """ write individual per-experiment_id csv file for current experiment_id
        """
        source_ids = list(self.source_data.keys())
        source_count = len(source_ids)
        if output_file is None:
            output_file = "{}.csv".format(experiment_id)
        if output_dir is None:
            output_dir = self.output_dir
        if not os.path.exists(output_dir):
            os.makedirs(self.output_dir)
        features = list(self.all_features)
        feature_count = len(features)
        temp_file = output_file + ".tmp"
        temp_path = os.path.join(output_dir,temp_file)
        output_path = os.path.join(output_dir,output_file)
        with open(temp_path, self.csv_write_mode) as out_file:
            dict_writer = csv.DictWriter(out_file, features)
            dict_writer.writeheader()
            for source_id in source_ids:
                dict_writer.writerow(self.source_data[source_id])
            if os.path.isfile(output_path):
                os.remove(output_path)
        os.rename(temp_path,output_path)
        logging.info("Wrote {} sources x {} features to {} for experiment {}.".format(source_count,feature_count,output_path,experiment_id))
        return output_file

    def clean_up(self):
        """ Clean up directory by deleting individual experiment_id named
        .csv files.
        """
        logging.info("Cleaning up build directory.")
        for file in self.experiment_files:
            full_path = os.path.join(self.output_dir,file);
            logging.debug(" Deleting {}".format(full_path))
            try:
                os.remove(full_path)
            except OSError:
                pass
