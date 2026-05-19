import json
import struct
import re
import binascii
import array
import sys
import warnings
import datetime
import math
from qsmysql import QSMySQL
from qsmysql import get_qsmysql
from supplemental_image import SupplementalImage
import pytz
import boto3
import botocore
import os
import ntpath
import time
import hashlib
import traceback
import logging
import subprocess
import gzip
import time
import data_processing as dp
import numpy as np
import multiprocessing


if os.name == 'nt':
    # We redefine timeout_decorator on windows
    class timeout_decorator:
        @staticmethod
        def timeout(*args, **kwargs):
            return lambda f: f  # return a no-op decorator
else:
    import timeout_decorator



def linux_path(windows_path):
    return windows_path.replace("\\", "/").replace("U:", "/mnt/storage/analytics").replace("S:",
                                                                                           "/mnt/storage/productionData").replace(
        "T:", "/mnt/storage/internalData")


def windows_path(linux_path):
    return linux_path.replace("/mnt/storage/analytics", "U:").replace("/mnt/storage/productionData", "S:").replace(
        "/mnt/storage/internalData", "T:").replace("/", "\\")


class OptoDB:
    """ Class for accessing the Optodb database of optopatch data; also includes some
    methods for accessing optopatch data on S3
    """

    def __init__(self):
        # Don't provide db connection defaults
        # instead, default to using global config file and per user credentials file
        self.schema = None
        self.instance = None
        self.db = None
        self.host = None
        self.user = None
        self.password = None
        self.port = None
        self.testing = False
        self.verbose = False
        self.qsm = None
        self.dbh = None
        self.sim = None
        self.cursor = None
        self.staging_dir = "/home/ec2-user/staging/optodb_staging"
        self.s3_bucket = "qstatebio-volatile"
        logging.basicConfig(level=logging.INFO, format='%(process)s    %(asctime)s    %(levelname)s    %(message)s')

    def connect(self):
        """Connect to the optodb database and obtain a cursor object.
        """
        qsm = get_qsmysql(schema=self.schema,
                          instance=self.instance,
                          db=self.db,
                          host=self.host,
                          user=self.user,
                          password=self.password,
                          port=self.port)
        qsm.testing = self.testing
        qsm.verbose = self.verbose
        qsm.raise_query_method_errors = True
        self.dbh = qsm.dbh
        self.cursor = qsm.cursor
        self.qsm = qsm
        self.db = self.db or qsm.db
        self.host = self.host or qsm.host
        self.port = self.port or qsm.port
        self.user = self.user or qsm.user

    def get_experiment_parameter_types(self):
        """Get a list of all current experiment_parameter_types
        """
        all_rows = self.qsm.select(['experiment_parameter_type_id', 'name'], ['experiment_parameter_type'], None, None,
                                   None)
        all_types = {}
        for row in all_rows:
            all_types[row[1]] = row[0]
        return all_types

    def get_experiment_parameter_type_id(self, source, type):
        """Similar to get_object_id but experiment_parameter_type now has a source value ('metadata','experiment','hardwareInfo',
        so just the name is not sufficient for a unique ID.  Also this will now return additional informating for checking
        type violations and the us of unapproved fields
        """
        field = "ept.experiment_parameter_type_id,ept.name,dt.name,ept.approved"
        select_table = "experiment_parameter_type ept left join data_type dt on ept.data_type_id=dt.data_type_id"

        sql = "select {} from {} where ept.name=%s and ept.source=%s".format(field, select_table)
        results = self.qsm.query(query_string=sql, parameters=(type, source,))
        result = (results[0] if results else 0)
        object_id = None
        (object_id, canonical_name, data_type, approved) = (None, None, None, None)
        if (not result):
            insert_table = "experiment_parameter_type"
            data = {'name': type,
                    'source': source}
            object_id = self.qsm.insert(insert_table, data, attempts=10)
            canonical_name = type
        else:
            (object_id, canonical_name, data_type, approved) = result
        return object_id, canonical_name, data_type, approved

    def add_experiment_parameter(self, experiment_id, source, type, value):
        """ For a given experiment_id, delete parameter values of type "type" (if any) and save new ones
        """
        (type_id, canonical_name, data_type, approved) = self.get_experiment_parameter_type_id(source, type)
        case_violation = int(canonical_name != type)
        if data_type is not None:
            type_violation = int(dp.invalid_type(str(value), data_type, type))
        else:
            type_violation = 0
        unapproved = 1
        if approved == 1:
            unapproved = 0
        sql = "delete from experiment_parameter where experiment_id=%s and experiment_parameter_type_id=%s"
        self.qsm.query(sql, attempts=10, parameters=(experiment_id, type_id))
        if u'\ufffd' in str(value):
            logging.warning(
                "Parameter of type {} has value {}, which contains the unicode replacement character (\\uffd), which will be replaced with a space.".format(
                    type, str(value)))
        data = {'experiment_id': experiment_id,
                'experiment_parameter_type_id': type_id,
                'type_violation': type_violation,
                'case_violation': case_violation,
                'parameter_type_text': type,
                'parameter_value': str(value).replace(u'\ufffd', ' ')

                }
        return self.qsm.insert('experiment_parameter', data, attempts=10)

    def prepare_fixed(self, fix):
        """for a value that is table.name, convert it to table.table_id
        """
        for k, v in fix.items():
            if ((v == '') or (v is None)):
                fix[k] = None
            else:
                table = k
                table = re.sub(r'_id', '', table, flags=re.IGNORECASE)
                fix[k] = self.qsm.get_object_id(table.lower(), v)

    def get_event_info(self, epoch_id, event_number):
        """Look up event corresonding to epoch_id and event_number and return info.
        """
        fields = ['se.stimulus_event_id', 'st.name']
        tables = ['epoch ep', 'stimulus_event se', 'stimulus_event_type st']
        joins = ['ep.epoch_id = se.epoch_id', 'se.stimulus_event_type_id = st.stimulus_event_type_id']
        where_data = {'ep.epoch_id': epoch_id,
                      'stimulus_event_number': event_number}
        all_rows = self.qsm.select(fields=fields, tables=tables, joins=joins, where_data=where_data)
        result = {}
        for row in (all_rows):
            id, type = row
            result['stimulus_event_id'] = id
            result['stimulus_event_type'] = type
            break
        return result

    def get_epoch_info(self, subprotocol_id, epoch_number):
        """ Look up the corresonding epoch from the db and provide info in a dictionary
        """
        fields = ['ep.epoch_id', 'ept.name']
        tables = ['subprotocol sp', 'epoch ep', 'epoch_type ept']
        joins = ['sp.subprotocol_id = ep.subprotocol_id',
                 'ep.epoch_type_id = ept.epoch_type_id']
        where_data = {'sp.subprotocol_id': subprotocol_id,
                      'epoch_number': epoch_number}
        all_rows = self.qsm.select(fields=fields, tables=tables, joins=joins, where_data=where_data)
        result = {}
        for row in (all_rows):
            id, type = row
            result['epoch_id'] = id
            result['epoch_type'] = type
            break
        return result

    def get_spike_info(self, source_id, spike_number):
        """Look up the corresonding spike and return its ID
        """
        fields = ['spike_id', 'spike_number']
        tables = ['spike']
        where_data = {'source_id': source_id,
                      'spike_number': spike_number}
        all_rows = self.qsm.select(fields=fields, tables=tables, where_data=where_data)
        result = {}
        for row in (all_rows):
            id, number = row
            result['spike_id'] = id
            result['spike_number'] = type
            break
        return result

    def get_subprotocol_info(self, experiment_id, subprotocol_number):
        """ Look up the corresonding subprotocol from the db and provide info in a dictionary
        """
        fields = ['sp.subprotocol_id', 'spt.name']
        tables = ['experiment e', 'protocol p', 'subprotocol sp', 'subprotocol_type spt']
        joins = ['e.protocol_id = p.protocol_id',
                 'p.protocol_id = sp.protocol_id',
                 'sp.subprotocol_type_id = spt.subprotocol_type_id']
        where_data = {'experiment_id': experiment_id,
                      'subprotocol_number': subprotocol_number}
        all_rows = self.qsm.select(fields=fields, tables=tables, joins=joins, where_data=where_data)
        result = {}
        for row in (all_rows):
            id, type = row
            result['subprotocol_id'] = id
            result['subprotocol_type'] = type
            break
        return result

    def unmerge_all_fi_values(self, subprotocol_id, input_list, input_powers):
        """ When fi value are calculated, epochs with the same power value are merged. This
        means that the number of epochs in analysis.source.properties.protocol and the number in
        metadata.protocol will not match. To address this, duplicate the values from analysis.source.properties.protocol.
        They will have to be averaged on querying to yield the expected merged status.
        NOTE: this version merges all same-power epochs and does not require they be contiguous.
        """
        input_powers = dp.parse_list(input_powers, 'f')
        power_to_value = {}
        try:
            assert len(input_list) == len(input_powers)
        except AssertionError:
            raise ValueError("Attempt to use unequal values and powers to unmerge fi values")
        for i in range(0, len(input_list)):
            power_to_value[input_powers[i]] = input_list[i]
        fields = ['parameter_value']
        tables = ['epoch e', 'stimulus_event se', 'stimulus_event_parameter sep', 'stimulus_event_parameter_type sept']
        joins = ['e.epoch_id = se.epoch_id', 'se.stimulus_event_id = sep.stimulus_event_id',
                 'sep.stimulus_event_parameter_type_id=sept.stimulus_event_parameter_type_id']
        where_data = {'sept.name': 'StimulusPower',
                      'subprotocol_id': subprotocol_id}
        order_data = {
            'e.epoch_number': 'ASC'}  # this ensures the epoch and source_epoch_property tables equally ordered
        all_rows = self.qsm.select(fields=fields, tables=tables, joins=joins, where_data=where_data,
                                   order_data=order_data)
        output_list = []
        for row in all_rows:
            (power,) = row
            output_list.append(power_to_value[power])
        return output_list

    def get_spike_type_info_deprecated(self, experiment_id):
        """Return a data structure containing information about epoch and stimulus timing and power.  This information is used
        by update_spike_types() to designate spikes as evoked/spontaneous and first/follow.  I came up with a simpler
        all-SQL way of doing this
        """
        # for the given experiment, get all stimulus events
        sql = "select se.epoch_id,se.stimulus_event_number,e.start_index,e.end_index,se.start_index,se.end_index,se.stimulus_power from stimulus_event se, epoch e, subprotocol sp,experiment x where  x.protocol_id=sp.protocol_id and sp.subprotocol_id=e.subprotocol_id and e.epoch_id=se.epoch_id and x.experiment_id=%s order by epoch_id,stimulus_event_number"
        all_rows = self.qsm.query(query_string=sql, parameters=(experiment_id,))
        stimulus_start_by_epoch = {}
        stimulus_end_by_epoch = {}
        epoch_start_by_epoch = {}
        epoch_end_by_epoch = {}
        power_by_epoch = {}
        for row in all_rows:
            epoch_id, stimulus_event_number, epoch_start_index, epoch_end_index, stimulus_event_start_index, stimulus_event_end_index, stimulus_power = row
            power_by_epoch[epoch_id] = stimulus_power
            if (not epoch_id in epoch_start_by_epoch) or (epoch_start_index < epoch_start_by_epoch[epoch_id]):
                epoch_start_by_epoch[epoch_id] = epoch_start_index
            if (not epoch_id in epoch_end_by_epoch) or (epoch_end_index > epoch_end_by_epoch[epoch_id]):
                epoch_end_by_epoch[epoch_id] = epoch_end_index

            if (not epoch_id in stimulus_start_by_epoch) or (
                    stimulus_event_start_index < stimulus_start_by_epoch[epoch_id]):
                stimulus_start_by_epoch[epoch_id] = stimulus_event_start_index
            if (not epoch_id in stimulus_end_by_epoch) or (stimulus_event_end_index > stimulus_end_by_epoch[epoch_id]):
                stimulus_end_by_epoch[epoch_id] = stimulus_event_end_index
        output = []
        for epoch_id, stimulus_power in power_by_epoch.items():
            datum = [epoch_id, epoch_start_by_epoch[epoch_id], epoch_end_by_epoch[epoch_id],
                     stimulus_start_by_epoch[epoch_id], stimulus_end_by_epoch[epoch_id], stimulus_power]
            output.append(datum)
        return output

    def get_spike_type_info(self, experiment_id):
        """Return a data structure containing information about epoch and stimulus timing and power. The stim event start
        and end reported are the start of the first event and the end of the last event for each epoch. This information is used
        by update_spike_types() to designate spikes as evoked/spontaneous and first/follow
        """
        sql = "select se.epoch_id,e.start_index,e.end_index,min(se.start_index),max(se.end_index),se.stimulus_power from stimulus_event se, epoch e, subprotocol sp,experiment x where  x.protocol_id=sp.protocol_id and sp.subprotocol_id=e.subprotocol_id and e.epoch_id=se.epoch_id and x.experiment_id=%s group by epoch_id order by epoch_number,stimulus_event_number"
        # self.cursor.execute(sql,(experiment_id,))
        all_rows = self.qsm.query(query_string=sql, parameters=(experiment_id,))
        return all_rows

    #    @profile
    def update_spike_types(self, experiment_id, project_id):
        """any time you load metadata or analysis, you have to update spike type (evoked/spontaneous and first/follow) because it may have changed either because spikes changed or epoch info changed.
        """
        table_string = "analysis a join source so on a.analysis_id=so.analysis_id join spike sp on so.source_id=sp.source_id"
        where_data = {'experiment_id': experiment_id}
        update_data = {'epoch_id': None,
                       'sp.project_id': project_id,
                       'first': 0,
                       'evoked': 0}
        self.qsm.update(table_string, where_data, update_data, attempts=10)
        # get epoch characteristics that will allow identification of spikes belonging to the epoch
        all_rows = self.get_spike_type_info(experiment_id)
        for row in all_rows:
            epoch_id, epoch_start_index, epoch_end_index, stimulus_start_index, stimulus_end_index, stimulus_power = row
            if stimulus_start_index is None or stimulus_end_index is None:
                # this will happen currently for spontaneous epochs because there is no stim start or end at 0 power. I
                # still want to save epoch information for these, they should just not be marked as evoked. So, in this case,
                # just assign the epoch start and end as the stim start and end
                stimulus_start_index = stimulus_start_index or epoch_start_index
                stimulus_end_index = stimulus_end_index or epoch_end_index
                if stimulus_power:
                    logging.warning("Null stimulus start or end index for power > 0 epoch {} ({}->{})".format(epoch_id,
                                                                                                              stimulus_start_index,
                                                                                                              stimulus_end_index))
            # a spike is evoked if power > 0 and it is during STIMULUS
            evoked = 0
            if stimulus_power is None:
                print("WARNING: Stimulus power is None for epoch_id {} in update_spike_types.".format(epoch_id))
            if stimulus_power:
                evoked = 1
            # whether evoked or not, save evoked value and epoch_id for any spike with a peak in this epoch
            sql = "update analysis a, source so, spike sp set sp.epoch_id=%s,evoked=%s where a.experiment_id=%s and a.analysis_id=so.analysis_id and so.source_id=sp.source_id and sp.project_id=%s and sp.peak_index >= %s and sp.peak_index <= %s"
            #            logging.info(sql % (epoch_id,evoked,experiment_id,project_id,stimulus_start_index,stimulus_end_index))
            self.qsm.query(sql, attempts=10, parameters=(
            epoch_id, evoked, experiment_id, project_id, stimulus_start_index, stimulus_end_index))
            #            logging.info('done')
            # now get the first spike for each source this epoch and mark it first (right now this will be the first during stimulation, or the first spike of the whole epoch
            # if power = 0
            # I used to restrict this to epoch with non-zero stimulus power, but I am giong to change that:
            # if evoked:
            sql = "select source_id,min(spike_number) from spike where project_id= %s and epoch_id = %s group by source_id"
            # self.cursor.execute(sql,(project_id,epoch_id))
            all_rows = self.qsm.query(query_string=sql, parameters=(project_id, epoch_id))
            for row in all_rows:
                source_id, spike_number = row
                sql = "update spike set first=1 where project_id = %s and source_id=%s and spike_number=%s"
                #                    logging.info(sql)
                self.qsm.query(sql, attempts=10, parameters=(project_id, source_id, spike_number))
            # finally, also add to this epoch spikes that are during the epoch but not during the stimulus interval (marking them as spontaneous)
            sql = "update analysis a, source so, spike sp set sp.epoch_id=%s where a.experiment_id=%s and a.analysis_id=so.analysis_id and so.source_id=sp.source_id and sp.project_id = %s and sp.peak_index >= %s and sp.peak_index <= %s and epoch_id is null"
            #            logging.info(sql)
            self.qsm.query(sql, attempts=10,
                           parameters=(epoch_id, experiment_id, project_id, epoch_start_index, epoch_end_index))

    def check_blob_conversion(self, list, blob, format):
        """This method compares a list and blob derived from it, and reports an error if any element fails
        math.isclose with a rel_tol of 1e-5 (necessary because of rounding errors).  For debugging only.
        """
        list_length = len(list)
        new_list = dp.get_list_from_hex(blob, format)
        for index, original_val in enumerate(list):
            if math.isnan(original_val) and math.isnan(new_list[index]):
                continue
            if not math.isclose(list[index], new_list[index], rel_tol=1e-5):
                raise ValueError(
                    "List difference ({} vs {}) for item {} in list of {}".format(original_val, new_list[index], index,
                                                                                  list_length))

    def manage_timer(self, t, step_name, total_elapsed):
        """Return elapsed time information for use by line_profiler
        """
        total_elapsed += t.secs
        print("=> elapsed {}: {} s, total {} s".format(step_name, t.secs, total_elapsed))
        return (total_elapsed,)

    def get_corresponding_supplemental_image_id(supplemental_images, image):
        """ Compare image to supplemental_images and return"""

    def get_spike_property_units(self, source):
        """Spike property units are not where they should be (sources.spikes.units), but instead are only stored in
        an incomplete form in source.properties.protocol.spikeWaveform.All_spikes.units.  This is dumb but must
        be dealt with.  I will assume units are the same for a given property type across all sources and protocol
        steps in a given analysis.  (In fact, units have never changed across all movies in the database, so this more
        modest assumption seems pretty safe.  Look for units in this location, do a little translation to proper
        spike_property_type.names, and return it.
        """
        units = None
        protocols = source.get('properties', {}).get('protocol', {})
        if isinstance(protocols, dict):
            protocols = [protocols]
        for protocol in protocols:
            units = protocol.get('spikeWaveform', {}).get('All_spikes', {}).get('units', None)
            if units is not None:
                units['ahp'] = units.get('afterhyperpolarization', None)
                return units
        # if no units were found, return empty dict
        return {}

    def write_protocol_json(self, analysis_id, source_id, protocol_json):
        analysis_string = "{:07}".format(analysis_id)
        source_string = "{:09}".format(source_id)
        sub_string = analysis_string[-2:]
        # it is preferable to write it to internal data on the synology, but that isn't always mounted.
        # so, use MantraArchive as a fallback
        file_name = None

        root_dir_internal = "/mnt/storage/internalData"
        root_dir_mantra = "/Volumes/MantraArchive/ProtocolJSON"
        if os.name == 'nt':
            root_dir_internal = windows_path(root_dir_internal)
            root_dir_mantra = windows_path(root_dir_mantra)

        for root_dir in (root_dir_internal, root_dir_mantra):
            if os.path.exists(root_dir):
                download_dir = os.path.join(root_dir, "ProtocolJSON", self.db, sub_string, analysis_string)
                if not os.path.exists(download_dir):
                    os.makedirs(download_dir)
                file_name = os.path.join(download_dir, "{}.json.gz".format(source_string))
                with gzip.open(file_name, 'wb') as f:
                    f.write(protocol_json.encode())
                if os.name != 'nt':
                    os.chown(file_name, 1000, 1000)
                break
        if file_name is None or not os.path.exists(file_name) or not os.path.getsize(file_name):
            raise IOError("Apparently failed to write protocol json file {}".format(file_name))
        else:
            logging.debug("Wrote protocol json file {} of size {}".format(file_name, os.path.getsize(file_name)))

    def get_spike_property_columns(self):
        sql = "select column_name from information_schema.columns where table_schema = '{}' and table_name='spike' and (column_name like '%_VALUE' or column_name like '%_UNITS' or column_name like '%_TIME' or column_name like '%_IND')".format(
            self.db);
        all_rows = self.qsm.query(query_string=sql)
        output = []
        for row in all_rows:
            (column_name,) = row
            output.append(column_name)
        return output

    def get_spiking_hek_data(self, source):
        """ Take a source as input, and return two hashes that contain spiking hek source_subprotocol_properties and
        stimulus_event_properties, keyed by subprotocol_number and stimulus_event_number respectively.
        """
        shv = source.get('spikingHekValues', None)
        roots = ['tp', 'spikeArea']
        # for now, assume a single subprotocol and epoch for this data
        sph_source_stimulus_event_data = {1: {1: {}}}
        sph_source_subprotocol_data = {}
        if shv:
            for index in range(10):
                stimulus_event_number = index + 1
                for root in roots:
                    for suffix in ('', '_Normalised'):
                        key = "{}{}{}".format(root, stimulus_event_number, suffix)
                        value = shv.get(key, None)
                        #                        logging.warning("key {} val {}".format(key,value))
                        if value is not None:
                            sph_source_stimulus_event_data[1][1].setdefault(stimulus_event_number, {})[key] = value

            dscore = shv.get('dScore', None)
            if dscore is not None:
                sph_source_subprotocol_data.setdefault(1, {})['dScore'] = dscore
        return sph_source_subprotocol_data, sph_source_stimulus_event_data

    def prepare_property_value_list(self, value_list, expected_epoch_count, subprotocol_id, stimulus_power):
        """This function pre-processes value lists from fi object. It achieves the following:
        - Convert list of lists to list of numbers
        - Unmerge all duplicated fi values to match number of epochs
        - Order list of values by epoch number to match the way 'epoch' table is loaded
        Note: stimulus_power and value_list must be passed in in the same order (stimPower, epoch_number etc)"""

        # values are conceptually lists (I think) but can show up as scalars or as list of arrays of length one, so convert to simple list
        value_list = dp.parse_list(value_list, 'd')
        epoch_count = len(value_list)
        if not len(value_list) == expected_epoch_count:
            # the list of fi parameters can have fewer members than there are epochs, because epochs with the same stimulusPower are merged
            # during analysis.  For now, address this by duplicating values that result from a merge for each merged epoch.
            value_list = self.unmerge_all_fi_values(subprotocol_id, value_list, stimulus_power)
            if not len(value_list) == expected_epoch_count:
                raise ValueError(
                    "Unexpected fi epoch_count for {}.  ({} instead of {}), even after merge attempt".format(
                        property_type, str(epoch_count), str(expected_epoch_count)))
        else:
            value_list = self.unmerge_all_fi_values(subprotocol_id, value_list, stimulus_power)
        return value_list

    #    @profile
    def load_analysis_json(self, analysis_json_string, json_file_e_tag=None, json_file_last_mod=None):
        """Load an  analysis  JSON string into the database
        Makes endless assumptions about the structure of the JSON string.
        """
        total_elapsed = 0
        json_object = json.loads(analysis_json_string)
        logging.info("Starting now");
        analysis = json_object['analysis']
        try:
            assert isinstance(analysis, dict)
        except AssertionError:
            logging.error("The analysis object is not a dict. As a result, it is not loadable.")
            return
        data_hash = analysis.get('dataHash', None)

        metadata = analysis.get('metadata', {})

        file_name = metadata.get('fileName', None)
        metadata_string = json.dumps(metadata)
        # the metadata will contain uniquely identifying information (scope name and datetime)
        # to find the experiment_id of any existing metadata. Any metadata will be replaced by that in
        # the analysis JSON.
        experiment_id = self.load_metadata_json(metadata_string, json_file_e_tag, json_file_last_mod)
        project_id = None
        sql = "select project_id from experiment where experiment_id=%s"
        rows = self.qsm.query(query_string=sql, parameters=(experiment_id,))
        row = (rows[0] if rows else 0)
        if row:
            (project_id,) = row

        # spike and spike property data must now be deleted manually (since the new partitioned tables do not
        # support foreign keys or (therefore) cascading deletes

        sql = "select analysis_id from experiment x join analysis a on x.experiment_id=a.experiment_id where x.experiment_id = %s"
        rows = self.qsm.query(query_string=sql, parameters=(experiment_id,))
        row = (rows[0] if rows else 0)
        if row:
            (analysis_id,) = row
            sql = "delete sp from source so join spike sp on so.source_id=sp.source_id where analysis_id = %s and project_id  = %s"
            self.qsm.query(sql, attempts=10, parameters=(analysis_id, project_id))

        # delete any analysis associated with this experiment.  Cascades should take care of deleting
        # dependent data
        sql = "delete from analysis where experiment_id = %s"
        self.qsm.query(sql, attempts=10, parameters=(experiment_id,))

        # create entry in ANALYSIS
        git_string = analysis.get('git', '')
        data = {'experiment_id': experiment_id,
                'data_hash': data_hash,
                'json_file_last_mod': json_file_last_mod,
                'json_file_e_tag': json_file_e_tag,
                'loading_completed': 0,
                'git': git_string
                }
        analysis_id = self.qsm.insert('analysis', data, attempts=10)
        # set date value in a separate query because you can't provide a mysql
        # function (e.g. now()) as a query parameter
        sql = "update analysis set date=now(),load_datetime=now() where analysis_id=%s"
        self.qsm.query(sql, attempts=10, parameters=(analysis_id,))

        # load analysis options/parameters if any
        segment_image_json = None
        analysis_parameters = analysis.get('options', None)
        if (analysis_parameters):
            for parameter_type, value in analysis_parameters.items():
                if isinstance(value, list):
                    continue
                analysis_parameter_type_id = self.qsm.get_object_id('analysis_parameter_type', parameter_type)
                sql = "delete from analysis_parameter where analysis_id=analysis_id and analysis_parameter_type_id=%s and analysis_id=%s"
                self.qsm.query(sql, attempts=10, parameters=(analysis_parameter_type_id, analysis_id))
                data = {'analysis_id': analysis_id,
                        'analysis_parameter_type_id': analysis_parameter_type_id,
                        'parameter_value': value}
                analysis_parameter_id = self.qsm.insert('analysis_parameter', data, attempts=10)

            # get the segment_image, which will later be compared to supplemental images...
            segment_image = analysis_parameters.get('segmentImage', None)
            if segment_image:
                segment_image_json = json.dumps(segment_image)
            else:
                segment_image_json = None

        # load random seed
        random_seed = analysis.get('randSeed', None)
        if (random_seed):
            seed = random_seed.get('Seed', None)
            state = random_seed.get('State', [])
            state = dp.parse_list(state, 'l')
            state_blob = dp.get_hex_from_list(state, 'q')
            type = random_seed.get('Type', None)
            data = {'seed': seed,
                    'state': state_blob,
                    'analysis_id': analysis_id,
                    'type': type}
            random_seed_id = self.qsm.insert('random_seed', data, attempts=10)

        # get sources, which are sometimes a list of dicts and sometimes a single dict
        sources = analysis['sources']
        if isinstance(sources, dict):
            if '_ArrayData_' in (sources):
                # this means there are no sources, so make sources an empty array
                sources = []
            else:
                # otherwise, there is just once source, so make a list of length one.
                sources = [sources]

                # get supplemental images and traces
        supplemental_images = analysis.get('supplementalImages', {})
        supplemental_traces = analysis.get('supplementalTraces', {})

        # sometimes supplemental images seems to be a list, not a dictionary
        if isinstance(supplemental_images, list):
            si_length = len(supplemental_images)
            if (si_length > 1):
                raise ValueError("Supplemental images is a list of length {}, not sure what to do about that.".format(
                    str(si_length)))
            else:
                supplemental_images = supplemental_images[0]
                if isinstance(supplemental_images, list):
                    print("WARNING: SI is STILL a list, this time of length {}".format(str(len(supplemental_images))))
                    supplemental_images = supplemental_images[0]

        # create blob from image and insert it.
        segment_image_title = None
        bulk_si_insert_data = []
        for image_title, rows in supplemental_images.items():
            image_json = json.dumps(rows)
            if image_json == segment_image_json:
                segment_image_title = image_title
            if image_title == 'addedPostHoc':
                # this is not an image; ignore it.
                continue
            if isinstance(rows, (str)):
                print("WARNING: rows is a string ({}) for image_title {} in {}".format(rows, image_title, file_name))
                continue
            height = len(rows)
            image_list = []
            width = len(rows[0])
            for row in rows:
                image_list += row
            blob = dp.get_hex_from_list(image_list, 'f')
            # output the blob to a file
            if not self.sim:
                self.sim = SupplementalImage(qsms=self.qsm)
            if os.name != 'nt':
                self.sim.write_supplemental_image(blob=blob, experiment_id=experiment_id, image_title=image_title,
                                                  width=width, height=height)
            blobSize = len(blob)
            if (len(blob) > 17000000):
                raise ValueError("Supplemental Image exceeds MEDIUMBLOB size ({}, >16M).  Quitting".format(blobSize))
            data = {'analysis_id': analysis_id,
                    'image_title': image_title,
                    'width': width,
                    'height': height,
                    'image': blob}

            # Adding insert values to bulk insert list for batch operation
            bulk_si_insert_data.append(data)

        # Perform the bulk insert
        self.qsm.insert('supplemental_image', bulk_si_insert_data)

        if segment_image_title:
            # update segment_image_title
            segment_image_title_type_id = self.qsm.get_object_id('analysis_parameter_type', 'segmentImageTitle')
            segment_image_data = {'analysis_id': analysis_id,
                                  'analysis_parameter_type_id': segment_image_title_type_id,
                                  'parameter_value': segment_image_title
                                  }
            self.qsm.insert('analysis_parameter', segment_image_data, attempts=10)

        # convert supplemental traces to a blob and insert it
        if (supplemental_traces):
            bulk_st_insert_data = []
            for trace_type, trace_raw_list in supplemental_traces.items():
                trace_type_id = self.qsm.get_object_id('supplemental_trace_type', trace_type)

                trace = dp.parse_list(trace_raw_list, 'd')
                trace_blob = dp.get_hex_from_list(trace, 'd')
                data = {'analysis_id': analysis_id,
                        'supplemental_trace_type_id': trace_type_id,
                        'trace': trace_blob}

                # Adding insert values to bulk insert list for batch operation
                bulk_st_insert_data.append(data)

            # Perform the bulk insert
            self.qsm.insert('supplemental_trace', bulk_st_insert_data)

        # for each source, get values associated with it and store them by type, because
        # different types need to be preprocessed in slightly different ways.  This is less
        # necessary than it was in perl because mysqldb handles a lot of the formatting when
        # you use parameterized inserts, but still useful I think
        if (sources):
            source_count = len(sources)
        else:
            source_count = 0

        spike_property_data = {}
        spike_property_columns = self.get_spike_property_columns()

        # yzhu added
        to_comb_epoch_id_presentation = None  # this map is common for all sources, calculated once
        comb_epoch_id_mapping_required = True  # this can be set based on a metadata field yet to define

        for i in range(0, source_count):
            source = sources[i]
            source_number = i + 1

            spike_property_units = self.get_spike_property_units(source)

            fix = {}
            num = {}
            st = {}

            st['GIT'] = source.get('git', '')
            st['ORIGINAL_FILE'] = source.get('originalFile', '')

            fix['SEGMENT_METHOD_ID'] = source.get('segmentMethod', '')
            fix['SELECT_METHOD_ID'] = source.get('selectMethod', '')

            num['USER_SELECTED'] = source.get('userSelected', None)
            properties = source.get('properties', {})

            # prepare numeric and 'fixed' values (fixed means the value will be inserted as an ID from
            # a lookup table).

            dp.prepare_numeric(num)
            self.prepare_fixed(fix)

            # convert some array values to blobs for insertion

            qInfo = properties.get('quality', {})
            if qInfo is None:
                qInfo = {}
            #            logging.warning(qInfo)
            qUnits = qInfo.get('units', {})
            source_image_list = dp.parse_list(source.get('sourceImage', []), 'f')

            for index, val in enumerate(source_image_list):
                if (val == '_NaN_'):
                    source_image_list[index] = 'nan'
                source_image_list[index] = float(source_image_list[index])
            source_image_blob = dp.get_hex_from_list(source_image_list, 'd')
            # the source_image field is a blob, with a maximum size of 65kb
            # If the source image is bigger than this (which to date only seems to be true)
            # for movies affected by the "red laser power bug", which are problematic anyway,
            # the loader will crash.  The cutoff is a source_image_list length of 8191
            inflated_image = False
            if len(source_image_list) > 8191:
                logging.warning("Source image (length = {},size={}) exceeds field size and will be set to None.".format(
                    len(source_image_list), len(source_image_blob)))
                source_image_blob = None
                inflated_image = True
            protocol_json = json.dumps(source['properties'].get('protocol', None))
            soma_pixels = dp.parse_list(qInfo.get('somaPixels', []), 'i')
            soma_pixel_blob = dp.get_hex_from_list(soma_pixels, 'i')
            pixel_indices = dp.parse_list(source.get('PixelIdxList', []), 'i')
            pixel_indices_blob = dp.get_hex_from_list(pixel_indices, 'i')
            pixel_weights = dp.parse_list(source.get('pixelWeights', []), 'f')
            pixel_weights_blob = dp.get_hex_from_list(pixel_weights, 'f')
            # if images is too big, pixel_indices and weights will be, too, so make them null
            if inflated_image:
                logging.warning("Also none-ing pixel weights and indices.")
                pixel_indices_blob = None
                pixel_weights_blob = None
            # for now, do not write any traces to the db.  Going foward this can be made opt-in
            if False:
                raw_trace = dp.parse_list(source.get('rawTrace', []), 'f')
                raw_trace_blob = dp.get_hex_from_list(raw_trace, 'f')
                trace = dp.parse_list(source.get('trace', []), 'f')
                trace_blob = dp.get_hex_from_list(trace, 'f')
            else:
                raw_trace_blob = None
                trace_blob = None

            # now do big insert.  This is where self.qsm.insert helps a lot with making the insert
            # readable, otherwise you have terrible long string with python's terrible string 'interpolation'
            data = {'analysis_id': analysis_id,
                    'source_number': source_number,
                    'soma_pixels': soma_pixel_blob,
                    'soma_pixels': soma_pixel_blob,
                    'pixel_indices': pixel_indices_blob,
                    'pixel_weights': pixel_weights_blob,
                    'source_image': source_image_blob,
                    'raw_trace': raw_trace_blob,
                    #                    'protocol_json': protocol_json,
                    'trace': trace_blob

                    }

            # fill in other insert values from prepared arrays
            for k, v in num.items():
                data[k] = v
            for k, v in fix.items():
                data[k] = v
            for k, v in st.items():
                data[k] = v

            # do insert and get source_id
            source_id = self.qsm.insert('source', data, attempts=10)

            # quality info now goes in source_quality_property
            bulk_sqp_insert_data = []
            for property, value in qInfo.items():
                if property == 'units' or property == 'git' or property == 'somaPixels':
                    continue
                if (value == '_NaN_'):
                    value = None
                if (property == 'somaCenter'):
                    somaCenterX, somaCenterY = value
                    if somaCenterX == '_NaN_':
                        somaCenterX = None
                    if somaCenterY == '_NaN_':
                        somaCenterY = None
                    soma_center_x_property_type_id = self.qsm.get_object_id('source_quality_property_type',
                                                                            'somaCenterX')
                    soma_center_y_property_type_id = self.qsm.get_object_id('source_quality_property_type',
                                                                            'somaCenterY')

                    bulk_sqp_insert_data.append({
                        'source_id': source_id,
                        'property_units': None,
                        'property_value': somaCenterX,
                        'source_quality_property_type_id': soma_center_x_property_type_id
                    })
                    bulk_sqp_insert_data.append({
                        'source_id': source_id,
                        'property_units': None,
                        'property_value': somaCenterY,
                        'source_quality_property_type_id': soma_center_y_property_type_id
                    })
                else:
                    source_quality_property_type_id = self.qsm.get_object_id('source_quality_property_type', property)
                    source_quality_property_units = qUnits.get(property, None)

                    bulk_sqp_insert_data.append({
                        'source_id': source_id,
                        'source_quality_property_type_id': source_quality_property_type_id,
                        'property_units': source_quality_property_units,
                        'property_value': value
                    })

            # Perform the bulk insert for 'source_quality_property'
            if bulk_sqp_insert_data:
                self.qsm.insert('source_quality_property', bulk_sqp_insert_data)



            source_region = source.get('region', {})
            source_region = source_region.get('name', '')
            data = {'source_id': source_id,
                    'region_name': source_region}
            self.qsm.insert('source_region', data)

            # insert source crosstalk parameters
            crosstalk = source.get('crosstalk', {})
            crosstalk_parameters = crosstalk.get('parameters', [])
            cp_file = "/compbio/prod/data/crosstalk_parameters.txt"
            bulk_xtp_insert_data = []
            for index, value in enumerate(crosstalk_parameters):
                if (value == '_NaN_'):
                    value = None
                data = {'source_id': source_id,
                        'parameter_index': index,
                        'parameter_value': value}

                # Adding insert values to bulk insert list for batch operation
                bulk_xtp_insert_data.append(data)

            # Perform the bulk insert
            self.qsm.insert('crosstalk_parameter2', bulk_xtp_insert_data)


            # now create spikes and insert spike parameters
            spike_info = source.get('spikes', [])
            # coerce all spikes to have the same data structure, whether there are
            # 0, 1, or >1 spikes
            spike_info = dp.standardize_spike_info(spike_info)

            # some spike parameters are simple, some complex.  This will handle either:
            times = spike_info.get('times', [])
            indices = spike_info.get('inds', [])
            starts = spike_info.get('n1List', [])
            ends = spike_info.get('n2List', [])
            spike_index_to_spike_id = {}

            # iterate over times to get spike indices.  Collect spike and spike_parameter for each index.
            for index, value in enumerate(times):
                peak_time = value
                peak_index = indices[index]
                start_index = starts[index]
                end_index = ends[index]
                spike_number = index + 1
                # insert spike table data
                data = {'source_id': source_id,
                        'project_id': project_id,
                        'spike_number': spike_number,
                        'peak_index': peak_index,
                        'start_index': start_index,
                        'end_index': end_index,
                        'peak_time': peak_time}
                spike_id = self.qsm.insert('spike', data)
                spike_index_to_spike_id[index] = spike_id
            for property_name, property_info in spike_info.items():
                # ignore properties already stored in spike table
                if ((property_name == 'times') or (property_name == 'inds') or (property_name == 'n1List') or (
                        property_name == 'n2List')):
                    continue
                unit_value = spike_property_units.get(property_name, None)
                # This is a simple property type; it just has VALUES
                value_column_name = "_".join([property_name, 'VALUE'])
                units_column_name = "_".join([property_name, 'UNITS'])
                if isinstance(property_info, list):
                    for index, value in enumerate(property_info):
                        spike_id = spike_index_to_spike_id[index]
                        spike_property_data.setdefault(spike_id, {})[value_column_name] = value
                        spike_property_data.setdefault(spike_id, {})[units_column_name] = unit_value
                # for complex property types, collect different data types
                elif isinstance(property_info, dict):
                    time_list = []
                    index_list = []
                    trace_value_list = []
                    value_list = []
                    for key, value in property_info.items():
                        if (key == 't'):
                            time_list = property_info.get(key, [])
                        elif (key == 'ind'):
                            index_list = property_info.get(key, [])
                        elif (key == 'v'):
                            trace_value_list = property_info.get(key, [])
                        # whatever is not t,ind,or v is the "value", but has different names for different types
                        else:
                            value_list = property_info.get(key, [])
                    # for some types, e.g. preMinV, postMinV, maxV, there is no fourth value and v is the value
                    if len(value_list) == 0:
                        value_list = trace_value_list
                    for index, index_value in enumerate(index_list):
                        spike_id = spike_index_to_spike_id[index]
                        try:
                            value = value_list[index]
                        except IndexError:
                            value = None
                        trace_value = trace_value_list[index]
                        time = time_list[index]
                        if value == '_NaN_':
                            value = None
                        spike_property_data.setdefault(spike_id, {})[property_name + "_VALUE"] = value
                        spike_property_data.setdefault(spike_id, {})[property_name + "_UNITS"] = unit_value
                        spike_property_data.setdefault(spike_id, {})[property_name + "_TRACE_VALUE"] = trace_value
                        spike_property_data.setdefault(spike_id, {})[property_name + "_IND"] = index_value
                        spike_property_data.setdefault(spike_id, {})[property_name + "_TIME"] = time

            # load protocol properties
            protocol_properties = properties.get('protocol', [])
            # protocol_properties should be a list with one element for each subprotocol
            # unless there is only one, so fix that
            if not isinstance(protocol_properties, list):
                protocol_properties = [protocol_properties]
            for subprotocol_index in range(0, len(protocol_properties)):
                subprotocol = protocol_properties[subprotocol_index]
                subprotocol_number = subprotocol_index + 1
                # load spike waveforms, which live here.
                spike_waveforms = subprotocol.get('spikeWaveform', {})
                all_spike_waveforms = spike_waveforms.get('All_spikes', {})
                spike_indices = all_spike_waveforms.get('spikeIndex', [])
                waveforms = all_spike_waveforms.get('allWaveforms', [])
                if not isinstance(spike_indices, list):
                    if isinstance(spike_indices, dict) and ('_ArrayData_' in spike_indices):
                        # this happens when there are no spikes.  So convert to empty array
                        spike_indices = []
                        waveforms = []
                    elif isinstance(spike_indices, int):
                        # this happens if there is only one spike (scalar instead of array of 1), and also only one waveform?
                        spike_indices = [spike_indices]
                        waveforms = [waveforms]
                    elif spike_indices is None:
                        # don't fully understand why this happens, but when it does it appears there are no waveforms, either, so treat it like there  are no indices
                        spike_indices = []
                        waveforms = []
                    else:
                        # Havent seen this happen; if it does,  I don't know what to do with it.
                        raise ValueError(
                            "Unanticipated structure for subprotocol number {}  source number {} spike_indices: {} ".format(
                                str(subprotocol_number), str(source_number), str(spike_indices)))

                # normaly, waveforms is a list of lists.  But, if there is only one waveform (I guess) it can just be a
                # list of scalars. I'm also guessing that if waveforms is a float, it means there is only one
                # waveform and it has length 1, though I haven't seen that. So, convert it to the standard form
                if not isinstance(spike_indices, list):
                    print("WARNING: spike_indices for subprotocol {} in source {} is not a list".format(
                        str(subprotocol_number), str(source_number)))
                try:
                    assert len(spike_indices) == len(waveforms)
                except AssertionError:
                    logging.warning(
                        "length of spike_indices {} does not match waveform count {} for subprotocol number {} source number {}".format(
                            len(spike_indices), len(waveforms), subprotocol_number, source_number))
                    raise
                except:
                    print("{} {}".format(spike_indices, waveforms))
                    raise
                for i in range(0, len(spike_indices)):
                    if (len(spike_indices) > i):
                        spike_index = spike_indices[i]
                    else:
                        print("WARNING: fewer spike indices than needed ({} vs {}).".format(str(len(spike_indices)),
                                                                                            str(i)))
                        continue
                    if isinstance(spike_index, list) and len(spike_index) == 1:
                        spike_index = spike_index[0]
                    # below was a bug pre 2017-09-28, was adding 1 thinking spike_index was 0-based; it isn't
                    spike_number = spike_index
                    spike_info = self.get_spike_info(source_id, spike_number)
                    spike_id = spike_info.get('spike_id', None)
                    waveform = waveforms[i]
                    if not isinstance(waveform, list):
                        waveform = [waveform]
                    waveform = dp.parse_list(waveform, 'd')
                    #                    logging.info("source {} spike_index {} spike number {} has length {}".format(source_id,spike_index,spike_number,len(waveform)))
                    waveform_blob = dp.get_hex_from_list(waveform, 'd')
                    data = {'spike_waveform': waveform_blob}
                    self.qsm.update(table='spike', where_data={'spike_id': spike_id}, update_data=data, attempts=10)
                subprotocol_number = subprotocol_index + 1
                subprotocol_type = subprotocol.get('protocolType', None)

                # get saved information from metdata.protocol for comparison
                subprotocol_info = self.get_subprotocol_info(experiment_id, subprotocol_number)
                expected_subprotocol_type = subprotocol_info.get('subprotocol_type', None)
                subprotocol_id = subprotocol_info.get('subprotocol_id', None)
                sql = "select count(epoch_id) from epoch where subprotocol_id=%s"
                results = self.qsm.query(query_string=sql, parameters=(subprotocol_id,))
                result = (results[0] if results else 0)

                expected_epoch_count = result[0]
                # expected_epoch_count = self.qsm.cursor.fetchone()[0]
                if not subprotocol_type == expected_subprotocol_type:
                    raise ValueError(
                        "Unexpected subprotocol type for subprotocol number {} in {}; expected {} based on metadata, but got {}".format(
                            subprotocol_number, file_name, expected_subprotocol_type, subprotocol_type))
                if subprotocol_type is None:
                    raise ValueError(
                        "Did not find a protocol type for subprotocol number {} in {}, which is odd.".format(
                            str(subprotocol_number), file_name))
                elif (subprotocol_type == 'Staircase'):
                    burst_data = subprotocol.get('burst', None)
                    fi = subprotocol.get('fi', None)
                    per_burst_fields = ['burstDuration', 'burstFrequency', 'burstSpikeFrequency', 'n1List', 'n2List',
                                        'spikesPerBurst', 'burstSurprise']
                    if burst_data:
                        burst_units = burst_data.get('units', {})
                        # simple burst properties are per-subprotocol, so will be stored in source_subprotocol_property. But there are also per-burst properties (I think only if isBursting is true, but won't rely on that.
                        bursts = []
                        bulk_ssp_insert_data = []
                        for property_type, value in burst_data.items():
                            # units is a key but not a true property type (see below)
                            if property_type == 'units':
                                continue
                            # if value is a list, this is a per-burst property so store it for later insertion
                            if property_type in per_burst_fields:
                                if value is None:
                                    continue
                                if not isinstance(value, list):
                                    value = [value]
                                for burst_index, val in enumerate(value):
                                    if len(bursts) < burst_index + 1:
                                        bursts.append({})
                                    if val == '_NaN_':
                                        val = None
                                    bursts[burst_index][property_type] = val
                                continue
                            if value == '_NaN_':
                                value = None
                            units = burst_units.get(property_type, None)
                            property_type_id = self.qsm.get_object_id('source_subprotocol_property_type', property_type)
                            data = {'source_id': source_id,
                                    'subprotocol_id': subprotocol_id,
                                    'source_subprotocol_property_type_id': property_type_id,
                                    'units': units,
                                    'property_value': value}

                            # Adding insert values to bulk insert list for batch operation
                            bulk_ssp_insert_data.append(data)

                        # Perform the bulk insert
                        self.qsm.insert('source_subprotocol_property', bulk_ssp_insert_data)

                        if len(bursts) > 0:
                            bulk_b_insert_data = []
                            for burst_index, burst in enumerate(bursts):
                                burst_number = burst_index + 1
                                burst_data = {'start_index': burst.get('n1List', None),
                                              'end_index': burst.get('n2List', None),
                                              'source_id': source_id,
                                              'subprotocol_id': subprotocol_id,
                                              'burst_number': burst_number,
                                              'burst_surprise': burst.get('burstSurprise', None),
                                              'duration': burst.get('burstDuration'),
                                              'burst_frequency': burst.get('burstFrequency'),
                                              'spike_frequency': burst.get('burstSpikeFrequency'),
                                              'spike_count': burst.get('spikesPerBurst'),
                                              'duration_units': burst_units.get('burstDuration'),
                                              'burst_frequency_units': burst_units.get('burstFrequency'),
                                              'spike_frequency_units': burst_units.get('burstSpikeFrequency')}

                                # Adding insert values to bulk insert list for batch operation
                                bulk_b_insert_data.append(burst_data)

                            # Perform the bulk insert
                            self.qsm.insert('burst', bulk_b_insert_data)

                    if (fi):
                        # fi properties are per-epoch, so will be stored in source_epoch_property
                        fi_units = fi.get('units', {})

                        # map index of incoming data list to the correct epoch_id based on querying the existing table
                        index_to_epoch_id = {}
                        stimulus_powers = []
                        epoch_ids_in_epoch = {}
                        for property_type, value_list in fi.items():
                            if property_type == 'stimulusPower':
                                # sort the epoch stim powers asc making the index 0,1,2,... track the asc stim power values.
                                # now map them to the epoch_id.  Use this for the SEP table loop.
                                sql = "select stimulus_power,epoch_id from epoch where subprotocol_id = {} order by epoch_number".format(
                                    subprotocol_id)
                                all_rows = self.qsm.query(query_string=sql)
                                for row_num, row in enumerate(all_rows):
                                    (stimulus_power, epoch_id) = row
                                    epoch_ids_in_epoch[row_num] = epoch_id
                                    stimulus_powers.append(
                                        stimulus_power)  # from 'epoch'; ordered by stimulusPower; before padding
                        stimulus_powers = sorted(stimulus_powers)
                        for property_type, value_list in fi.items():
                            if property_type == 'units' or property_type == 'protocolType':
                                continue
                            property_type_id = self.qsm.get_object_id('source_epoch_property_type', property_type)

                            # Convert list of lists (size 1) to list of numbers
                            # the list of fi parameters can have fewer members than there are epochs, because epochs with the same stimulusPower are merged
                            # during analysis.  For now, address this by duplicating values that result from a merge for each merged epoch.
                            # The resulting list is ordered by 'epoch_number' to be in sync with how the 'epoch' table is loaded
                            value_list = self.prepare_property_value_list(value_list, expected_epoch_count,
                                                                          subprotocol_id, stimulus_powers)

                            units = fi_units.get(property_type, None)
                            bulk_sep_insert_data = []
                            for index, value in enumerate(value_list):
                                epoch_id = epoch_ids_in_epoch[index]
                                if (math.isnan(value)):
                                    value = None
                                data = {'source_id': source_id,
                                        'epoch_id': epoch_id,
                                        'source_epoch_property_type_id': property_type_id,
                                        'units': units,
                                        'property_value': value}

                                # Adding insert values to bulk insert list for batch operation
                                bulk_sep_insert_data.append(data)

                            # Perform the bulk insert
                            self.qsm.insert('source_epoch_property', bulk_sep_insert_data)

                elif (subprotocol_type == 'Comb'):
                    comb = subprotocol.get('comb', None)

                    if (comb):
                        comb_frequency = comb['frequency'][1:]
                        # yzhu added
                        if comb_epoch_id_mapping_required and to_comb_epoch_id_presentation is None:
                            to_comb_epoch_id_presentation = self.get_comb_index_map(subprotocol_id, experiment_id,
                                                                                    comb_frequency)
                            # if no mapping or a trivial one, don't map
                            if to_comb_epoch_id_presentation is None or len(to_comb_epoch_id_presentation) < 2:
                                comb_epoch_id_mapping_required = False

                        comb_units = comb.get('units', {})
                        bulk_ssp_insert_data = []
                        for property_type, value in comb.items():
                            if (value == '_NaN_'):
                                value = None
                            if property_type == 'units' or property_type == 'protocolType':
                                continue
                            units = comb_units.get(property_type, None)
                            if (property_type == 'numCombSpikes'):
                                # this is a per-subprotocol thing
                                property_type_id = self.qsm.get_object_id('source_subprotocol_property_type',
                                                                          property_type)
                                data = {'source_id': source_id,
                                        'subprotocol_id': subprotocol_id,
                                        'source_subprotocol_property_type_id': property_type_id,
                                        'property_value': value,
                                        'units': units}
                                bulk_ssp_insert_data.append(data)

                            elif (property_type == 'numResponseSpikes'):
                                # first, make sure that it is an array of arrays
                                if not isinstance(value, list):
                                    value = [value]
                                if not isinstance(value[0], list):
                                    value = [value]

                                # this property is per-stimulus event.  So, iterate over epochs and events
                                property_type_id = self.qsm.get_object_id('source_stimulus_event_property_type',
                                                                          property_type)
                                epoch_count = len(value)
                                # it is normal for epoch_count to be 1 less than expected_epoch_count for combs because
                                # the 0th epoch does not correspond to an epoch but is instead 0 frequency data. For now, I
                                # have decided not to load the 0th item, because Ted says it is "basically never [used]"
                                if not epoch_count == expected_epoch_count and epoch_count - expected_epoch_count != 1:
                                    raise ValueError(
                                        "Unexpected comb epoch_count for {} ({} instead of {})".format(property_type,
                                                                                                       str(epoch_count),
                                                                                                       str(
                                                                                                           expected_epoch_count)))
                                for epoch_index, epoch_value in enumerate(value):
                                    # yzhu modified
                                    if comb_epoch_id_mapping_required:
                                        epoch_number = to_comb_epoch_id_presentation[epoch_index + 1]
                                    else:
                                        epoch_number = epoch_index + 1
                                    epoch_info = self.get_epoch_info(subprotocol_id, epoch_number)
                                    epoch_id = epoch_info.get('epoch_id', None)

                                    bulk_ssep_insert_data = []
                                    for event_index, event_value in enumerate(epoch_value):
                                        event_number = event_value + 1
                                        event_info = self.get_event_info(epoch_id, event_number)
                                        event_id = event_info.get('stimulus_event_id', None)
                                        data = {'source_id': source_id,
                                                'stimulus_event_id': event_id,
                                                'source_stimulus_event_property_type_id': property_type_id,
                                                'property_value': event_value,
                                                'units': units}

                                        # Adding insert values to bulk insert list for batch operation
                                        bulk_ssep_insert_data.append(data)

                                        # Perform the bulk insert
                                    self.qsm.insert('source_stimulus_event_property', bulk_ssep_insert_data)

                            else:
                                bulk_sep_insert_data = []

                                # all other properties are per-epoch
                                epoch_count = len(value)
                                if not epoch_count == expected_epoch_count and epoch_count - expected_epoch_count != 1:
                                    print("WARNING: Unexpected comb epoch_count for {} ({} instead of {})".format(
                                        property_type, str(epoch_count), str(expected_epoch_count)))
                                property_type_id = self.qsm.get_object_id('source_epoch_property_type', property_type)
                                for epoch_index, epoch_value in enumerate(value):
                                    # Note: these indexes are funny.  The 0th entry is actually not associated with an epoch, it is a separate value for zero frequency.
                                    # For now, I am going to just not store this value.  So, skip the 0th, and all others use the index as the epoch_number
                                    if epoch_index == 0:
                                        continue
                                    if isinstance(epoch_value, list):
                                        if len(epoch_value) == 1:
                                            epoch_value = epoch_value[0]
                                        else:
                                            raise ValueError(
                                                "Epoch value is a list of length greater than one, which makes me very sad.")
                                    if epoch_value == '_NaN_':
                                        epoch_value = None
                                    # use the index as the number (no +1, because first entry is not actually an epoch-associated value
                                    # yzhu modified
                                    if comb_epoch_id_mapping_required:
                                        epoch_number = to_comb_epoch_id_presentation[epoch_index]
                                    else:
                                        epoch_number = epoch_index
                                    epoch_info = self.get_epoch_info(subprotocol_id, epoch_number)
                                    epoch_id = epoch_info.get('epoch_id', None)
                                    data = {'source_id': source_id,
                                            'epoch_id': epoch_id,
                                            'source_epoch_property_type_id': property_type_id,
                                            'units': units,
                                            'property_value': epoch_value}

                                    # Adding insert values to bulk insert list for batch operation
                                    bulk_sep_insert_data.append(data)

                                # Perform the bulk insert
                                self.qsm.insert('source_epoch_property', bulk_sep_insert_data)

                            if bulk_ssp_insert_data:
                                self.qsm.insert('source_subprotocol_property', bulk_ssp_insert_data)

                elif (subprotocol_type == 'Ramp'):
                    ramp = subprotocol.get('ramp', None)
                    if (ramp):
                        ramp_units = ramp.get('units', {})
                        for property_type, value in ramp.items():
                            if (value == '_NaN_'):
                                value = None
                            if property_type == 'units' or property_type == 'protocolType':
                                continue
                            units = ramp_units.get(property_type, None)
                            if False:  # property_type == 'RampTime':
                                # I initially believed this was per-subprotocol.  But, it is actually per-epoch, but
                                # sometimes a single value is stored; in this case, that value should be applied to all
                                # epochs. Anyway, never execute this anymore, and modify the next block to accommodate
                                # the single values
                                property_type_id = self.qsm.get_object_id('source_subprotocol_property_type',
                                                                          property_type)
                                data = {'source_id': source_id,
                                        'subprotocol_id': subprotocol_id,
                                        'source_subprotocol_property_type_id': property_type_id,
                                        'property_value': value,
                                        'units': units}
                                self.qsm.insert('source_subprotocol_property', data)
                            else:

                                # ramp_time is per-epoch, but is sometimes represented as a single value,
                                # which should be applied to all epochs
                                # if it is a list, just leave it
                                if property_type == 'RampTime' and not isinstance(value, list):
                                    # convert to a list with same length as stimulusPower
                                    ramp_time_list = []
                                    stimulus_power_list = ramp.get('stimulusPower', [])
                                    if isinstance(stimulus_power_list, list):
                                        for sp_index in range(0, len(stimulus_power_list)):
                                            ramp_time_list.append(value)
                                        value = ramp_time_list
                                # all other properties are normal per-epoch properties
                                # if value is a scalar, make it a list of length 1
                                if not isinstance(value, list):
                                    value = [value]
                                property_type_id = self.qsm.get_object_id('source_epoch_property_type', property_type)
                                epoch_count = len(value)
                                if not epoch_count == expected_epoch_count:
                                    raise ValueError(
                                        "Unexpected ramp epoch_count for {} ({} instead of {} for {})".format(
                                            property_type, str(epoch_count), str(expected_epoch_count),
                                            str(experiment_id)))

                                bulk_sep_insert_data = []
                                for epoch_index, epoch_value in enumerate(value):
                                    if epoch_value == '_NaN_':
                                        epoch_value = None
                                    epoch_number = epoch_index + 1
                                    epoch_info = self.get_epoch_info(subprotocol_id, epoch_number)
                                    epoch_id = epoch_info.get('epoch_id', None)
                                    if (epoch_id is None):
                                        raise ValueError(
                                            "Failed to get epoch_id for index {} number {} subprotocol {} value {}".format(
                                                epoch_index, epoch_value, subprotocol_id, epoch_value))
                                    data = {'source_id': source_id,
                                            'epoch_id': epoch_id,
                                            'source_epoch_property_type_id': property_type_id,
                                            'units': units,
                                            'property_value': epoch_value}

                                    # Adding insert values to bulk insert list for batch operation
                                    bulk_sep_insert_data.append(data)

                                # Perform the bulk insert
                                self.qsm.insert('source_epoch_property', bulk_sep_insert_data)


                elif subprotocol_type == 'Supplemental Images':
                    # this just has a bunch of per-subprotocol things with scalar values (and units)
                    supplemental_image_units = subprotocol.get('units', {})
                    bulk_ssp_insert_data = []
                    for property_type, value in subprotocol.items():
                        if property_type == 'units' or property_type == 'protocolType':
                            continue
                        if value == '_NaN_' or (isinstance(value, dict) and ('_ArrayData_' in value)):
                            value = None
                        units = supplemental_image_units.get(property_type, None)
                        property_type_id = self.qsm.get_object_id('source_subprotocol_property_type', property_type)
                        data = {'source_id': source_id,
                                'subprotocol_id': subprotocol_id,
                                'source_subprotocol_property_type_id': property_type_id,
                                'units': units,
                                'property_value': value}

                        # Adding insert values to bulk insert list for batch operation
                        bulk_ssp_insert_data.append(data)

                    # Perform the bulk insert
                    self.qsm.insert('source_subprotocol_property', bulk_ssp_insert_data)

                else:
                    raise ValueError("Unrecognized subprotocol type:{}".format(subprotocol_type))
            # now load sph data if any
            sph_source_subprotocol_data, sph_source_stimulus_event_data = self.get_spiking_hek_data(source)
            if len(sph_source_subprotocol_data):
                for subprotocol_number, property_dict in sph_source_subprotocol_data.items():
                    subprotocol_info = self.get_subprotocol_info(experiment_id, subprotocol_number)
                    subprotocol_id = subprotocol_info.get('subprotocol_id', None)
                    bulk_ssp_insert_data = []
                    for property_type in property_dict:
                        property_type_id = self.qsm.get_object_id('source_subprotocol_property_type', property_type)
                        property_value = property_dict[property_type]
                        data = {'source_id': source_id,
                                'subprotocol_id': subprotocol_id,
                                'source_subprotocol_property_type_id': property_type_id,
                                'units': None,
                                'property_value': property_value}

                        # Adding insert values to bulk insert list for batch operation
                        bulk_ssp_insert_data.append(data)

                    # Perform the bulk insert
                    self.qsm.insert('source_subprotocol_property', bulk_ssp_insert_data)



            if len(sph_source_stimulus_event_data):
                for subprotocol_number, epoch_dict in sph_source_stimulus_event_data.items():
                    subprotocol_info = self.get_subprotocol_info(experiment_id, subprotocol_number)
                    subprotocol_id = subprotocol_info.get('subprotocol_id', None)
                    for epoch_number, event_dict in epoch_dict.items():
                        epoch_info = self.get_epoch_info(subprotocol_id, epoch_number)
                        epoch_id = epoch_info.get('epoch_id', None)
                        for stimulus_event_number, property_dict in event_dict.items():
                            stimulus_event_info = self.get_event_info(epoch_id, stimulus_event_number)
                            stimulus_event_id = stimulus_event_info.get('stimulus_event_id', None)
                            bulk_ssep_insert_data = []
                            for property_type in property_dict:
                                property_type_id = self.qsm.get_object_id('source_stimulus_event_property_type',
                                                                          property_type)
                                property_value = property_dict[property_type]
                                data = {'source_id': source_id,
                                        'stimulus_event_id': stimulus_event_id,
                                        'source_stimulus_event_property_type_id': property_type_id,
                                        'units': None,
                                        'property_value': property_value}

                                # Adding insert values to bulk insert list for batch operation
                                bulk_ssep_insert_data.append(data)

                            # Perform the bulk insert
                            self.qsm.insert('source_stimulus_event_property', bulk_ssep_insert_data)

        # do spike_properties query here
        partition_number = min(project_id, 50)
        spike_property_partition = "PRJ{:0>2}".format(partition_number)
        if len(spike_property_data) > 0:
            sql = "insert into spike (spike_id,project_id," + ",".join(spike_property_columns) + ") values ";
            all_values = []
            clauses = []
            for spike_id in spike_property_data:
                placeholders = ["%s", "%s"] + ["%s" for x in spike_property_columns]
                values = [spike_id, project_id] + [spike_property_data[spike_id].get(x, None) for x in
                                                   spike_property_columns]
                clauses.append("(" + ",".join(placeholders) + ")")
                all_values += values
            update_clauses = ["{}=VALUES({})".format(x, x) for x in spike_property_columns]
            sql += ",".join(clauses) + " ON DUPLICATE KEY UPDATE " + ",".join(update_clauses)
            self.qsm.query(sql, attempts=10, parameters=tuple(all_values))
        self.update_spike_types(experiment_id, project_id)
        self.qsm.update('analysis', where_data={'analysis_id': analysis_id}, update_data={'loading_completed': 1})

    def get_comb_index_map(self, subprotocolId, expId, comb_frequency):  # yzhu

        # This query takes a subprotocol ID as an input and
        # retrieves a table of all the epoch IDs and numbers
        # stored in the epoch table
        queryStringForSEPs = """
        SELECT DISTINCT e.epoch_id, e.epoch_number 
          FROM epoch e 
         WHERE e.subprotocol_id = {0};"""

        # For each individual comb epoch, this query extracts
        # all the relevant stimulus events, including the
        # sample index where they started. This information
        # can be used to compute the true stimulus frequency
        queryStringForStimulusEvents = """
        SELECT epoch_id, stimulus_event_number, start_index
          FROM stimulus_event se
         WHERE se.epoch_id = {0};"""

        # Retrieves the sample rate for a specific movie.
        # Used in conjunction with queryStringForStimulusEvents
        # to compute true stimulus frequencies
        querySampleRate = """
        SELECT parameter_value 
          FROM experiment_parameter ep 
         WHERE ep.experiment_id = {0}
           AND ep.experiment_parameter_type_id = 35"""

        sepData = self.qsm.query(queryStringForSEPs.format(subprotocolId), instance_type='r')
        if len(sepData) > 0:  # if 1, only 1 comb?
            sepMatrix = np.hstack((np.array(sepData, dtype=np.int32), np.zeros((len(sepData), 1), dtype=np.int32)))
            sampleRate = self.qsm.query(querySampleRate.format(expId), instance_type='r')
            sampleRate = float(sampleRate[0][0])
            epochIds = [d[0] for d in sepData]
            # Estimate the correct frequencies using the start frame indices and frame rate
            for rowNum, epochId in enumerate(sepMatrix[:, 0]):
                stimEventData = self.qsm.query(queryStringForStimulusEvents.format(epochId), instance_type='r')
                sepMatrix[rowNum, 2] = sampleRate / np.median(np.diff(np.array(stimEventData)[:, 2]))
            """
            At this point, sepMatrix will be like below (example from subprotocolId=3823085):

              EpochID   EpochNum  StimEvent Freq
             [15464227         1             58]
             [15464233         2             39]
             [15464239         3             27]
             [15464253         4             17]

            Where 'SEP Freq' is the frequency stored as a source-epoch-property record
            and 'StimEvent Freq' is the frequency calculated above by looking at 
            individual stimulus events. In this example, the combs are not sorted correctly
            """
            # if sorted differently, create the mapping
            # temporary fix since we don't know if comb_frequencies come as lists nested in a list or as just a list
            if isinstance(comb_frequency[0], list):
                x = [x[0] for x in comb_frequency]
            else:
                x = comb_frequency

            seq = sorted(x)
            sortBySepFrequency = [seq.index(v) for v in x]

            idx_map = {}
            sortByTrueFrequency = sepMatrix[:, 2].argsort(axis=0).tolist()
            for x in range(0, len(sortByTrueFrequency)):
                idx_map[sortBySepFrequency[x] + 1] = sortByTrueFrequency[x] + 1

        return idx_map

    def get_experiment_id(self, scope_name, date_time):
        """Return an experiment ID (existing or new) for specified scope_name and date_time"""
        # if (self.cursor is None):
        #     self.connect()
        try:
            scope_id = self.qsm.get_object_id('scope', scope_name, must_exist=True)
        except:
            raise Exception("Couldn't get scope_id for scope {}".format(scope_name))

        sql = "select experiment_id,file_name from experiment e, scope s where e.scope_id=s.scope_id and imaging_start = %s and s.name = %s"
        results = self.qsm.query(query_string=sql, parameters=(date_time, scope_name))
        result = (results[0] if results else 0)

        if (result):
            experiment_id = result[0]
            file_name = result[1]
            logging.info("Found existing experiment_id ({}) for {},{}. (file_name = {}".format(experiment_id, date_time,
                                                                                               scope_name, file_name))
        else:
            data = {'scope_id': scope_id,
                    'imaging_start': date_time}
            experiment_id = self.qsm.insert('experiment', data)
            logging.info("De novo experiment_id ({}) for {},{}.".format(experiment_id, date_time, scope_name))
        return experiment_id

    def get_operator_id(self, operator_name):
        """operator names are of the form "FirstnameLastname". Try to convert these to person_ids, using person.first_name and person.last_name
        """
        if "CHOOSE" in operator_name:
            operator_name = 'DefaultoperatorName'
        operator_name = operator_name.replace(" ", "")
        sql = "select person_id,first_name,last_name from person"
        results = self.qsm.query(query_string=sql)
        for result in results:
            person_id = result[0]
            first_name = result[1]
            last_name = result[2]
            person_name = first_name + last_name
            #            print(person_name)
            if (operator_name.lower() == person_name.lower()):
                return person_id
        raise ValueError("Failed to find a person called {}".format(operator_name))

    def delete_existing_protocols(self, experiment_id):
        """To make room for reloading protocol information, delete existing protocol information for this experiment
        Note that if we move to named protocols being stored and re-used in the database, this will need to be done differently
        I think I have cascades set up so that just deleting the protocol will result in all child information being deleted as well.
        """
        all_rows = self.qsm.select(fields=['protocol_id', 'experiment_id'], tables=['experiment'],
                                   where_data={'experiment_id': experiment_id})
        if len(all_rows) >= 0:
            protocol_id = all_rows[0][0]
            self.qsm.update('experiment', {'experiment_id': experiment_id}, {'protocol_id': None}, attempts=10)
            sql = "delete from protocol where protocol_id=%s"
            self.qsm.query(sql, attempts=10, parameters=(protocol_id,))

    def delete_existing_wells(self, plate_id):
        """Delete all wells associated with a plate (prior to reloading)
        """
        sql = "delete from well where plate_id = %s"
        self.qsm.query(sql, attempts=10, parameters=(plate_id,))

    def delete_existing_compound_additions(self, experiment_id):
        """Delete any compound additions associated with an experiment (prior to reloading)
        """
        sql = "delete from compound_addition where experiment_id = %s"
        self.qsm.query(sql, attempts=10, parameters=(experiment_id,))

    def delete_existing_experiment_parameters(self, experiment_id):
        """Delete any experiment parameters associated with an experiment (prior to reloading)
        """
        sql = "delete from experiment_parameter where experiment_id= %s"
        self.qsm.query(sql, attempts=10, parameters=(experiment_id,))

    def save_repeated_measures(self, experiment_id, metadata):
        """ repeatedMeasures is a list of timestamps from files that should be considered together.
        Save them to the experiment table
        """
        repeated_measures = metadata.get('repeatedMeasures', None) or metadata.get('experiment', {}).get(
            'repeatedMeasures', None)
        if repeated_measures is None:
            return True
        if not isinstance(repeated_measures, list):
            raise ValueError("repeatedMeasures is not a list.")
        if repeated_measures:
            repeated_measures_json = json.dumps(repeated_measures)
        else:
            repeated_measures = None
        self.qsm.update(table='experiment',
                        attempts=10,
                        update_data={'repeated_measures_json': repeated_measures_json},
                        where_data={'experiment_id': experiment_id})

    def save_good_frames(self, experiment_id, metadata):
        """Save good frames information for this experiment using this metadata. Currently assumes
        that all good frames in an epoch are a continual block, typically with some bad frames at teh
        beginning and the end, but none in the middle.  This seems to hold true except for some very
        messed up movies that typically have no sources and are not useful.   This may need to be revisited
        (i.e. there may be legitimate cases of internal bad frames, and the current data model doesn't support them.
        """

        good_frames = metadata.get('goodFrames', None)
        good = {}
        # good frames should be a list of lists, but if there is only
        # one epoch it could be just a list...
        if good_frames == '_NaN_':
            good_frames = None
        # if there are no goodFrames, do nothing.  This can happen if protocol
        # contains no non-supplemental images subprotocols (and probably for other reasons)
        if good_frames is None:
            print("No good frames for experiment {}".format(str(experiment_id)))
            return
        elif not isinstance(good_frames[0], list):
            good_frames = [good_frames]
        good_frames_count = len(good_frames)
        for pair in good_frames:
            (good_start, good_end) = pair
            for good_index in range(good_start, good_end + 1):
                good[good_index] = True
        # now get start and end index for each epoch (excluding Supplemental Images) and record the first and last good frame
        sql = "select epoch_id,e.start_index,e.end_index from experiment x, subprotocol sp, epoch e, epoch_type et where x.protocol_id=sp.protocol_id and sp.subprotocol_id=e.subprotocol_id and e.epoch_type_id=et.epoch_type_id and et.name != 'Supplemental Images' and  x.experiment_id=%s order by subprotocol_number,epoch_number"
        all_rows = self.qsm.query(query_string=sql, parameters=(experiment_id,))

        # all_rows = self.cursor.fetchall()
        epoch_count = len(all_rows)
        if not epoch_count == good_frames_count:
            print("WARNING: goodFrames count ({}) does not match epoch count ({})!".format(good_frames_count,
                                                                                           epoch_count))
        for row in all_rows:
            (epoch_id, start_index, end_index) = row
            first_good = None
            last_good = None
            for check_index in range(start_index, end_index + 1):
                is_good = good.get(check_index, False)
                if is_good:
                    first_good = check_index
                    break
            for check_index in range(end_index, start_index - 1, -1):
                is_good = good.get(check_index, False)
                if is_good:
                    last_good = check_index
                    break
            self.qsm.update(table='epoch',
                            attempts=10,
                            update_data={'good_start_index': first_good,
                                         'good_end_index': last_good},
                            where_data={'epoch_id': epoch_id})

    def load_metadata_json(self, metadata_json_string, json_file_e_tag=None, json_file_last_mod=None):
        """Parse analysis.metadata object and load its metadata. Again, lots of assumptions about the structure of the JSON
        """
        json_object = json.loads(metadata_json_string)
        # expecting loaded object will be metadata.  Might later try to check whether that is the case and if another object (e.g. the whole analysis object) is loaded, will discover this.
        metadata = json_object

        # a given experiment should be uniquely identifiable by instrument name and time of run
        try:
            experiment = metadata['experiment']
        except KeyError:
            raise ValueError("This metadata object does not have an experiment.  Quitting.")
        try:
            date_time = experiment['datetime']
        except KeyError:
            raise ValueError("There is no datetime associated with this experiment.  Quitting.")
        # note: date_time appears to be formatted correctly for insertion as datetime(6), so no formatting is necessary.
        try:
            scope_name = experiment['scopeName']
            scope_name = scope_name.replace('SN', '')
            scope_name = re.sub(r'\s*1\s*', 'One', scope_name)
            scope_name = re.sub(r'\s*2\s*', 'Two', scope_name)
            scope_name = re.sub(r'\s*3\s*', 'Three', scope_name)
            scope_name = re.sub(r'\s*4\s*', 'Four', scope_name)
            scope_name = re.sub(r'\s+', '', scope_name)
            if scope_name.lower() == 'highmag':
                scope_name = "HighMagTwo"
        except KeyError:
            raise ValueError("There is no scope name associated with this experiment. Quitting.")
        try:
            experiment_id = self.get_experiment_id(scope_name, date_time)
        except:
            raise Exception("Couldn't get experiment_id for scope {} and date_time {}.".format(scope_name, date_time))

        # save json_file information if available (as it will be for auto_loaded data:
        # also set loading_completed to 0
        json_data = {'json_file_e_tag': json_file_e_tag,
                     'json_file_last_mod': json_file_last_mod}
        self.qsm.update(table='experiment', where_data={'experiment_id': experiment_id}, update_data=json_data,
                        attempts=10)
        # separate query required because of now()
        self.qsm.query("update experiment set load_datetime=now(),loading_completed=0 where experiment_id=%s",
                       attempts=10, parameters=(experiment_id,))

        # historically we have not tried to track plates and wells as actual objects, instead creating a new WELL row and a new PLATE row for each movie. This is
        # because previously there were not reliable unique identifiers for either plates or wells. Now there are, but well-level metadata are entered independently for
        # each movie, and there is no mechanism to reconcile differences in metadata for what is the same physical well in two different movies.  So, let's kick this
        # can even further down the road and still don't attempt to map movies to existing plates/wells...

        # use the cell plate barcode as the "barcode" for the plate, because there can be multiple compound plate barcodes...
        plate_barcode = experiment.get('cellPlateBarcode', None)
        dish_id = experiment.get('dishId', None)
        plate_identifier = experiment.get('plateId', None)
        plate_data = {'barcode': plate_barcode,
                      'dish_id': dish_id,
                      'plate_identifier': plate_identifier
                      }
        plate_id = None
        # DON'T See whether plate exists in plate table if there is a barcode.
        if False:  # plate_barcode:
            sql = "select plate_id from plate where barcode  = %s"
            results = self.qsm.query(query_string=sql, parameters=(plate_barcode,))
            result = (result[0] if results else 0)
            # self.cursor.execute(sql,(plate_barcode,))
            if result:
                result = self.qsm.cursor.fetchone()
                plate_id = result[0]

        # if a plate_id has not been found, create a new plate (there won't be, since we didn't look)
        if plate_id is None:
            plate_id = self.qsm.insert('plate', plate_data)

        glia_type = experiment.get('GliaPresent', experiment.get('gliaPresent', None))
        glia_present = 0
        if (glia_type):
            if (glia_type == 'No'):
                glia_type = None
            else:
                glia_present = 1

        dishType = experiment.get('DishType', None) or experiment.get('dishType', None) or experiment.get('plateType',
                                                                                                          None)
        plate_data = {'plate_number': experiment.get('plateNumber', None),
                      'plate_type': dishType,
                      }

        self.qsm.update('plate', {'plate_id': plate_id}, plate_data, attempts=10)

        # well info
        # "Well" can be different for the same row and col across experiments.  So, use row and col values to identify identical well in db.  Well_number, then is pretty meaningless until we get this resolved.
        # many formerly plate-level properties should now be modeled as well level
        # if no well number provided, assume it is well 1, row 1 col 1.
        well_number = experiment.get('Well', None) or experiment.get('well', 1)
        row = experiment.get('row', None) or experiment.get('Row', 1)
        column = experiment.get('column', None) or experiment.get('Column', 1)
        description = experiment.get('wellId', None) or experiment.get('WellId', None)
        well_id = None
        if well_number:
            # does well exist? (It won't because we generate a new plate_id for every movie)
            sql = "select well_id from well where plate_id = %s and well_number = %s and rw = %s and col = %s"
            results = self.qsm.query(query_string=sql, parameters=(plate_id, well_number, row, column))
            result = (result[0] if results else 0)
            # self.cursor.execute(sql,(plate_id,well_number,row,column))
            if (not result):
                # no, so add it
                well_id = self.qsm.insert('well', {'plate_id': plate_id,
                                                   'well_number': well_number,
                                                   'rw': row,
                                                   'col': column}
                                          )
            else:
                well_id = result[0]

            well_data = {'well_number': well_number,
                         'coating': experiment.get('coating', None),
                         'round_number': experiment.get('roundNumber', None),
                         'animal_age': experiment.get('animalAge', experiment.get('AnimalAge', None)),
                         'cell_type': experiment.get('cellType', None),
                         'genotype': experiment.get('genotype', None),
                         'construct': experiment.get('construct', experiment.get('Construct', None)),
                         'transfection_date': None,
                         'transfection_method': experiment.get('transfectionMethod',
                                                               experiment.get('TransfectionMethod', None)),
                         'moi': experiment.get('moi', experiment.get('MOI', None)),
                         'cell_preparation': experiment.get('cellPreparation', None),
                         'plating_treatment': experiment.get('platingTreatment', None),
                         'plating_density': experiment.get('platingDensity', None),
                         'glia_present': glia_present,
                         'glia_type': glia_type,
                         'description': description,
                         'culture_media': experiment.get('cultureMedia', experiment.get('CultureMedia', None)),
                         'cell_id': experiment.get('cellId', None)
                         }

            self.qsm.update(table='well', where_data={'well_id': well_id}, update_data=well_data, attempts=10)

        # now add transfection_date
        # need to do transfection_date, which would be run date - daysSinceTransfection
        days_since_transfection = experiment.get('daysSinceTranduction', experiment.get('DaysSinceTransduction', None))
        if (days_since_transfection and date_time):
            sql = "update well set transfection_date = date(%s) + interval %s day where plate_id= %s"
            self.qsm.query(sql, attempts=10, parameters=(date_time, days_since_transfection, plate_id))

        operatorName = experiment.get('operatorName', None)
        # temporary hack for bad QCR files from October 2017
        if operatorName == 'JaneJacque':
            operatorName = 'JaneJacques'
        # and some bad files from November 2017
        if operatorName == 'StevenNagles':
            operatorName = 'StevenNagle';

        operator_id = None
        if (operatorName):
            operator_id = self.get_operator_id(operatorName)

        # these are fixed vocabulary values that will need to be convered to IDs from
        # corresponding lookup tables, so group them together for later processing
        fix = {'project_id': experiment.get('project', None),
               'imaging_buffer_id': experiment.get('imagingBuffer', None)
               }
        # temporary fix for bad QCR files
        if fix['project_id'] is None:
            fix['project_id'] = 'QCR'
        # i don't know if fullProtocolName is a unique identifer for a particular protocol (i.e. whether for a given fullProtocolName the protocol_json is guaranteed to be the same).  For now, assume that it is not and that all protocols are unique and must be loaded, even if they have the same name (but, someday...)

        self.delete_existing_protocols(experiment_id)
        protocol_name = experiment.get('fullProtocolName', '')
        protocol = metadata.get('protocol', [])
        # no longer write protocol_json to the databases
        if False:
            protocol_json = json.dumps(protocol)
        else:
            protocol_json = None
        # UsingModularProtocols sounds boolean but sometimes has non-boolean values (e.g. '2'), so I need to check on that.
        modular = metadata.get('usingModularProtocols', metadata.get('UsingModularProtocols', 0))
        data = {'name': protocol_name,
                'protocol_json': protocol_json,
                'modular': modular}

        # already deleted any protocol info associated with this experiment_id, so can just insert
        protocol_id = self.qsm.insert('protocol', data)

        self.prepare_fixed(fix)
        input_scans = experiment.get('inputScans', None)
        if input_scans:
            input_scans_json = json.dumps(input_scans)
        else:
            input_scans_json = None
        hardware_info = metadata.get('hardwareInfo', {})
        dmd_settings = hardware_info.get('dmdSettings', hardware_info.get('DMDSettings', None))
        if dmd_settings:
            dmd_settings_json = json.dumps(dmd_settings)
        else:
            dmd_settings_json = None
        live_roi = hardware_info.get('liveRoi', hardware_info.get('LiveROI', []))
        live_roi_blob = dp.get_hex_from_list(live_roi, 'i')
        protocol_roi = hardware_info.get('protocolRoi', hardware_info.get('ProtocolROI', []))
        protocol_roi_blob = dp.get_hex_from_list(protocol_roi, 'i')

        motor_settings = hardware_info.get('motorSettings', hardware_info.get('MotorSettings', None))
        if motor_settings:
            motor_settings_json = json.dumps(motor_settings)
        else:
            motor_settings_json = None
        illuminator_values = hardware_info.get('illuminatorValues', None)
        if illuminator_values:
            illuminator_values_json = json.dumps(illuminator_values)
        else:
            illuminator_values_json = None

        default_file_location = hardware_info.get('defaultFileLocations',
                                                  hardware_info.get('DefaultFileLocations', None))
        if default_file_location:
            default_file_location_json = json.dumps(default_file_location)
        else:
            default_file_location_json = None

        roi = metadata.get('roi', [])
        roi_blob = dp.get_hex_from_list(roi, 'i')
        full_roi = metadata.get('fullRoi', [])
        if isinstance(full_roi, list):
            full_roi_blob = dp.get_hex_from_list(full_roi, 'i')
        else:
            logging.warning("full_roi is not a list; writing None to the database.")
            full_roi_blob = None
        transform = experiment.get('transform', None)
        if transform:
            transform_json = json.dumps(transform)
        else:
            transform_json = None

        file_name = metadata.get('fileName', None)

        # fov info
        fov_number = experiment.get('fov', None)
        fov_name = experiment.get('fovId', None)
        fov_position = experiment.get('fovPosition', [])
        fov_x_value = None;
        fov_y_value = None;
        fov_z_value = None;

        if fov_position and isinstance(fov_position, list):
            (fov_x_value, fov_y_value, fov_z_value) = fov_position

        fov_data = {'fov_number': fov_number,
                    'fov_name': fov_name,
                    'x_value': fov_x_value,
                    'y_value': fov_y_value,
                    'z_value': fov_z_value,
                    'plate_id': plate_id
                    }
        # is a given fov number on a given plate the same FOV if it is read twice?  For now, assume not.  So, if there is an fov associated with this experiment, update it. If there is not, create it

        sql = "select fov_id from experiment where experiment_id = %s"
        results = self.qsm.query(query_string=sql, parameters=(experiment_id,))
        fov_id = (results[0][0] if results else 0)
        # self.cursor.execute(sql,(experiment_id,))

        # fov_id = self.qsm.cursor.fetchone()[0]
        if (not fov_id):
            # no, so add it
            fov_id = self.qsm.insert('fov', fov_data)
        else:
            # yes, so update it in place
            self.qsm.update(table='fov', where_data={'fov_id': fov_id}, update_data=fov_data, attempts=10)

        experiment_data = {'project_id': fix['project_id'],
                           'operator_id': operator_id,
                           'imaging_buffer_id': fix['imaging_buffer_id'],
                           'protocol_id': protocol_id,
                           'fov_number': fov_number,
                           'fov_id': fov_id,
                           'dmd_settings_json': dmd_settings_json,
                           'input_scans_json': input_scans_json,
                           'transform_json': transform_json,
                           'input_scans_json': input_scans_json,
                           'motor_settings_json': motor_settings_json,
                           'default_file_location_json': default_file_location_json,
                           'illuminator_values_json': illuminator_values_json,
                           'file_name': file_name,
                           'git_status': experiment.get('gitStatus', None),
                           'roi': roi_blob,
                           'full_roi': full_roi_blob,
                           'protocol_roi': protocol_roi_blob,
                           'live_roi': live_roi_blob,
                           'well_id': well_id
                           }

        self.qsm.update(table='experiment', where_data={'experiment_id': experiment_id}, update_data=experiment_data,
                        attempts=10)

        sql = "update experiment set plate_id = %s where experiment_id = %s"
        self.qsm.query(sql, attempts=10, parameters=(plate_id, experiment_id))

        # drug/compound addition

        self.delete_existing_compound_additions(experiment_id)
        drugPat = re.compile(r'^Drug_?(\d*)$', re.IGNORECASE)
        concPat = re.compile(r'^concentration_?(\d*)$', re.IGNORECASE)

        bulk_ca_insert_data = []
        for k, v in experiment.items():
            d = drugPat.match(k)
            if (d):
                num = d.group(1)
                drug = str(v)
                if drug == 'None':
                    continue
                # some movies from 09-28-2018
                drug = drug.replace(u'\ufffd', ' ')
                drug = drug.replace(u'\u03b1', 'alpha')
                drug = drug.replace(u'\u03c9', 'omega')
                experiment[k] = drug
                # sometimes the drug field contains the concentration
                drug, concentration_from_drug = dp.get_concentration_from_drug(drug)
                concentration = experiment.get('concentration' + num, None) or experiment.get('Concentration' + num,
                                                                                              None)
                concentration, concentration_units = dp.get_concentration_units(concentration)
                incubationTime = experiment.get('incubationTime' + num, None)
                drugTime = experiment.get('drugTime' + num, None)
                drugTimeUnits = experiment.get('drugTimeUnits', None)
                if (num == ''):
                    num = 1
                data = {'experiment_id': experiment_id,
                        'compound_id': drug,
                        'compound_addition_number': num,
                        'incubation_time': incubationTime,
                        'incubation_time_units': drugTimeUnits,
                        'concentration': concentration,
                        'concentration_units': concentration_units}

                # Adding insert values to bulk insert list for batch operation
                bulk_ca_insert_data.append(data)

            # Perform the bulk insert
            self.qsm.insert('compound_addition', bulk_ca_insert_data)


        # some Rett experiments have a concentration with no compound.  So, if there are any concentrations
        # with no corresponding compound addition entry, add them with compound_id 'None'
        for k, v in experiment.items():
            c = concPat.match(k)
            if (c):
                num = c.group(1)
                concentration = v
                if concentration == 'None':
                    continue
                query_num = num or 1
                sql = "select compound_addition_id from compound_addition where experiment_id = %s and compound_addition_number = %s"
                results = self.qsm.query(query_string=sql, parameters=(experiment_id, query_num))
                result = (results[0] if results else 0)

                # self.cursor.execute(sql,(experiment_id,query_num))
                if not result:
                    concentration, concentration_units = dp.get_concentration_units(concentration)
                    incubationTime = experiment.get('incubationTime' + num, None)
                    drugTime = experiment.get('drugTime' + num, None)
                    drugTimeUnits = experiment.get('drugTimeUnits', None)
                    if (num == ''):
                        num = 1
                    data = {'experiment_id': experiment_id,
                            'compound_id': None,
                            'compound_addition_number': num,
                            'incubation_time': incubationTime,
                            'incubation_time_units': drugTimeUnits,
                            'concentration': concentration,
                            'concentration_units': concentration_units}
                    self.qsm.insert('compound_addition', data)

        # experiment_parameters
        self.delete_existing_experiment_parameters(experiment_id)
        # movie size
        size_list = metadata.get('size', [None, None, None])
        time_dim = metadata.get('timeDim', None)
        # time_dim is one-indexed.
        num_frames = size_list[time_dim - 1]
        time_index = time_dim - 1
        if (time_index == 0):
            height_index = 1
            width_index = 2
        elif (time_index == 2):
            height_index = 0
            width_index = 1;
        elif (time_index == 1):
            # does this ever happen?
            height_index = 0
            width_index = 2
        y_dimension_first = metadata.get('yDimensionFirst', False)
        if y_dimension_first:
            height_index, width_index = width_index, height_index
        width = size_list[width_index]
        height = size_list[height_index]
        num_frames = size_list[time_index]

        self.add_experiment_parameter(experiment_id, 'metadata', 'movieWidth', width)
        self.add_experiment_parameter(experiment_id, 'metadata', 'movieHeight', height)
        self.add_experiment_parameter(experiment_id, 'metadata', 'movieNumFrames', num_frames)
        self.add_experiment_parameter(experiment_id, 'metadata', 'movieTimeDim', time_dim)

        experiment_parameter_types = self.get_experiment_parameter_types()
        # try adding anything in metadata, experiment, or hardwareInfo
        for k, v in experiment.items():
            # if it's a scalar, load it
            # gitStatus is too large to load here, and is already loaded in experiment.git_status
            if k == 'gitStatus':
                continue
            if not isinstance(v, (list, dict)):
                #                logging.info("K {} V {}".format(k,v))
                self.add_experiment_parameter(experiment_id, 'experiment', k, v)

        for k, v in metadata.items():
            #            if k in experiment_parameter_types:
            # filename is too big and is already stored in experiment.file_name
            if k == 'fileName':
                continue
            if not isinstance(v, (list, dict)):
                self.add_experiment_parameter(experiment_id, 'metadata', k, v)

        hardware_info = metadata.get('hardwareInfo', {})
        for k, v in hardware_info.items():
            # there is a bogus pixelsize value in hardwareInfo, it is the units instead of
            # the value and it conflicts with the correct value in metadata
            if k == 'pixelSize':
                continue
            if not isinstance(v, (list, dict)):
                self.add_experiment_parameter(experiment_id, 'hardwareInfo', k, v)

        # add FOV position as a string
        fov_position_string = json.dumps(experiment.get('fovPosition', []))
        self.add_experiment_parameter(experiment_id, 'experiment', 'fovPosition', fov_position_string)

        # now try loading protocol. Any old protocols have already been deleted,,
        # and cascading will have deleted subprotocols, epochs, stimulus_events, and their parameters
        # usually, metadata.protocol is a list of list of subprotocols.  Sometimes it isn't.
        try:
            if (isinstance(protocol, list)):
                subprotocols = protocol[0]
            else:
                subprotocols = [protocol]

            # good_frames_index will be a running total of epochs across all non-supplemental_images protocols.  It is used to index good_frames
            good_frames_index = 0
            bulk_e_insert_data = []
            for i in range(0, len(subprotocols)):
                subprotocol = subprotocols[i]
                # start_frame is the offset for epoch start/ends as defined in the on and off frames
                subprotocol_start_frame = subprotocol.get('StartFrame', 1)
                subprotocol_number = i + 1
                subprotocol_type = subprotocol.get('protocolType', '')
                subprotocol_type_id = self.qsm.get_object_id('subprotocol_type', subprotocol_type)
                epoch_type = subprotocol_type
                epoch_type_id = self.qsm.get_object_id('epoch_type', epoch_type)
                stimulus_event_type = subprotocol_type
                stimulus_event_type_id = self.qsm.get_object_id('stimulus_event_type', stimulus_event_type)
                data = {'protocol_id': protocol_id,
                        'subprotocol_number': subprotocol_number,
                        'subprotocol_type_id': subprotocol_type_id}
                subprotocol_id = self.qsm.insert('subprotocol', data)
                subprotocol_start_index = None
                subprotocol_end_index = None
                if (subprotocol_type == 'Supplemental Images'):
                    # for Supplement Images subprotocols the, number and timing of epochs is in StepFrames. There are no stimulus events
                    step_frames = subprotocol.get('StepFrames', [])
                    if not isinstance(step_frames[0], list):
                        step_frames = [step_frames]
                    for sf_index, sf in enumerate(step_frames):
                        epoch_start_index = sf[0]
                        if epoch_start_index == '_NaN_':
                            epoch_start_index = None
                        epoch_end_index = sf[1]
                        if epoch_end_index == '_NaN_':
                            epoch_end_index = None
                        epoch_number = sf_index + 1
                        data = {'subprotocol_id': subprotocol_id,
                                'epoch_number': epoch_number,
                                'start_index': epoch_start_index,
                                'end_index': epoch_end_index,
                                'epoch_type_id': epoch_type_id}

                        # epoch_id = self.qsm.insert('epoch', data)
                        if (sf_index == 0):
                            subprotocol_start_index = epoch_start_index
                            subprotocol_end_index = epoch_end_index
                        else:
                            subprotocol_end_index = epoch_end_index

                        # Adding insert values to bulk insert list for batch operation
                        bulk_e_insert_data.append(data)

                    # Perform the bulk insert
                    self.qsm.insert('epoch', bulk_e_insert_data)

                else:
                    # for other event types, there are multiple epochs, defined by length(stimulusPower). Sometimes the values in stimulusPower are scalars, sometimes arrays of length 1.  The same is true for stimulusVoltage,but in both cases there is only one value per epoch (even though conceptually these are properties of a stimulus event; the same value will be used for every event belonging to a given epoch).
                    step_frames = subprotocol.get('StepFrames', [])
                    stimulus_powers = subprotocol.get('stimulusPower', [])
                    stimulus_voltages = subprotocol.get('stimulusVoltage', [])
                    stimulus_power_units = subprotocol.get('stimulusPower_units', None)
                    stimulus_voltage_units = subprotocol.get('stimulusVoltage_units', None)

                    # these can be scalars (or a single two-member list in the case of step_frames) if there is only one epoch, so fix that for consistency.  Assumption: if it is true of step_frames, it is true of the other.
                    if not isinstance(stimulus_powers, list):
                        step_frames = [step_frames]
                        stimulus_powers = [stimulus_powers]
                        stimulus_voltages = [stimulus_voltages]

                    # stimulus_start_power is the starting power for ramps; the end power for ramps is stimulus_power.
                    # there is also a value for stimulus_start_power for staircase steps but it is in some complicated way redundant with stimulus_power
                    # so I am only going to store it for ramps, at least for now
                    # is sometimes (always?) a scalar value, but it is the start power for all ramps, so make it a list of same length as stimulus_powers
                    stimulus_start_power = subprotocol.get('StimulatorStartPower', 0)
                    stimulus_start_power_units = subprotocol.get('StimulatorStartPower_units', None)
                    stimulus_start_powers = []
                    # if already a list, just take the list
                    if isinstance(stimulus_start_power, list):
                        stimulus_start_powers = stimulus_start_power
                    # if a scalar, duplicate that scalar in a list as long as stimulus_powers
                    else:
                        for i, value in enumerate(stimulus_powers):
                            stimulus_start_powers.append(stimulus_start_power)

                    # timing and index values are one value per stimulus event, so they are either scalars (one epoch, containing one event) or a list of lists (epoch then event)
                    stimulus_events = {}
                    # each of these should be a list of lists, where the first list is per-epoch, and the second is per-stimulation event.  Sometimes it is only a list (only one
                    for parameter in ('StimulusOnTimes', 'StimulusOffTimes', 'StimulusOnFrames', 'StimulusOffFrames',
                                      'StimulusFrequencies'):
                        # get the associated data structure
                        parameter_values = subprotocol.get(parameter, None)
                        # if it is a list of lists, just store it.
                        # if it is a scalar, make it [[val]]
                        # if it something else (which I have never seen) complain
                        if (parameter_values):
                            if not isinstance(parameter_values, list):
                                parameter_values = [[parameter_values]]
                            elif not isinstance(parameter_values[0], list):
                                # i think this happens when there is only one epoch.
                                #                                logging.info("Got a list of scalars for {} in subprotocol id = {}".format(parameter,subprotocol_id))
                                parameter_values = [parameter_values]
                            #                            for parameter_index in range(0,len(parameter_values)):
                            #                                      parameter_values[parameter_index] = [parameter_values[parameter_index]]
                            #                            raise Exception("Unexpected data structure for {}, expected scalar or list of lists.".format(parameter))
                            stimulus_events[parameter] = parameter_values

                    # length of stimulus power and step frames is number of epochs.
                    # so, j is zero-indexed number of epochs for the i'th subprotocol
                    # for ramps, save map of epoch_id to slope
                    slope_map = {}
                    for j, frames in enumerate(step_frames):
                        epoch_number = j + 1
                        epoch_start_index = frames[0]
                        if epoch_start_index == '_NaN_':
                            epoch_start_index = None
                        epoch_end_index = frames[1]
                        if epoch_end_index == '_NaN_':
                            epoch_end_index = None
                        # create epoch
                        data = {'subprotocol_id': subprotocol_id,
                                'epoch_number': epoch_number,
                                'start_index': epoch_start_index,
                                'end_index': epoch_end_index,
                                'epoch_type_id': epoch_type_id}
                        epoch_id = self.qsm.insert('epoch', data)
                        # there is one stimulus power and one stimulus voltage per epoch
                        stimulus_power = stimulus_powers[j]
                        step_frame = step_frames[j]
                        # convert to a scalar if it is a list
                        if isinstance(stimulus_power, list):
                            if len(stimulus_power) > 1:
                                raise ValueError("stimulusPower is not of length 1 as expected?")
                            stimulus_power = stimulus_power[0]

                        stimulus_voltage = stimulus_voltages[j]
                        # convert to a scalar if it is a list
                        if isinstance(stimulus_voltage, list):
                            if len(stimulus_voltage) > 1:
                                raise ValueError("stimulusVoltage is not of length 1 as expected?")
                            stimulus_voltage = stimulus_voltage[0]
                        # for ramp also get start powers
                        stimulus_start_power = None
                        #                    print("Type {}".format(subprotocol_type))
                        if subprotocol_type == 'Ramp':
                            stimulus_start_power = stimulus_start_powers[j]
                        #                    print("Start power {}".format(stimulus_start_power))
                        # now iterate over and create stimulation events, and save their parameters

                        # for each epoch, the number or stim events is the length of stimulus_on_times FOR THAT EPOCH
                        #                    print(subprotocol_type + " i " + str(i) + " lenSOT " + str(len(stimulus_events['StimulusOnTimes'])) )
                        event_count = len(stimulus_events['StimulusOnTimes'][j])
                        self.qsm.update(table='epoch', where_data={'epoch_id': epoch_id},
                                        update_data={'stimulus_power': stimulus_power,
                                                     'stimulus_start_power': stimulus_start_power}, attempts=10)
                        if (j == 0):
                            subprotocol_start_index = epoch_start_index
                            subprotocol_end_index = epoch_end_index
                        else:
                            subprotocol_end_index = epoch_end_index
                        # k is zero-indexed number of stimulus_event for the epoch
                        stimulus_start_index = None
                        stimulus_end_index = None



                        for k in range(0, event_count):
                            stimulus_event_number = k + 1
                            # add to database
                            data = {'epoch_id': epoch_id,
                                    'stimulus_event_type_id': stimulus_event_type_id,
                                    'stimulus_power': stimulus_power,
                                    'stimulus_start_power': stimulus_start_power,
                                    'stimulus_event_number': stimulus_event_number}
                            stimulus_event_id = self.qsm.insert('stimulus_event', data)

                            # now save parameters for this event
                            # first power and voltage
                            #                        if (stimulus_power):
                            stimulus_power_type_id = self.qsm.get_object_id('stimulus_event_parameter_type',
                                                                            'StimulusPower')
                            data = {'stimulus_event_id': stimulus_event_id,
                                    'stimulus_event_parameter_type_id': stimulus_power_type_id,
                                    'parameter_value': stimulus_power,
                                    'parameter_units': stimulus_power_units}
                            self.qsm.insert('stimulus_event_parameter', data)
                            #                        if (stimulus_voltage):
                            stimulus_voltage_type_id = self.qsm.get_object_id('stimulus_event_parameter_type',
                                                                              'StimulusVoltage')
                            data = {'stimulus_event_id': stimulus_event_id,
                                    'stimulus_event_parameter_type_id': stimulus_voltage_type_id,
                                    'parameter_value': stimulus_voltage,
                                    'parameter_units': stimulus_voltage_units}
                            self.qsm.insert('stimulus_event_parameter', data)

                            # now other parameters
                            for parameter_type, value_list_of_lists in stimulus_events.items():
                                singular_parameter_type = re.sub(r's$', '', parameter_type)
                                value_list = value_list_of_lists[j]
                                val = value_list[k]
                                if val == '_NaN_':
                                    val = None
                                parameter_type_id = self.qsm.get_object_id('stimulus_event_parameter_type',
                                                                           singular_parameter_type)
                                units = subprotocol.get(parameter_type + '_units', None)
                                #                            print("EID" + str(stimulus_event_id) + " PT: " + str(parameter_type_id) + " pt " + parameter_type + " pv " + str(val) + " u " + str(units))
                                data = {'stimulus_event_id': stimulus_event_id,
                                        'stimulus_event_parameter_type_id': parameter_type_id,
                                        'parameter_value': val,
                                        'parameter_units': units}
                                # for StimulusOnFrames and StimulusOnFrames, also save as stimulus_event.start_index and stimulus_event.end_index, respectively.
                                # but, must add value of subprotocol_start_frame, because on and off times are relative to subprotocol_start_frame - 1

                                if not val is None and not subprotocol_start_frame is None:
                                    val += subprotocol_start_frame
                                if (parameter_type == 'StimulusOnFrames'):
                                    self.qsm.update(table='stimulus_event',
                                                    where_data={'stimulus_event_id': stimulus_event_id},
                                                    update_data={'start_index': val}, attempts=10)
                                    stimulus_start_index = val
                                elif (parameter_type == 'StimulusOffFrames'):
                                    self.qsm.update(table='stimulus_event',
                                                    where_data={'stimulus_event_id': stimulus_event_id},
                                                    update_data={'end_index': val}, attempts=10)
                                    stimulus_end_index = val
                                self.qsm.insert('stimulus_event_parameter', data)
                        # for ramps, capture slope per epoch
                        if subprotocol_type == 'Ramp':
                            slope = (stimulus_power - stimulus_start_power) / (
                                        stimulus_end_index - stimulus_start_index)
                            slope_map[epoch_id] = slope
                    # if there are two ramps for this subprotocol, tag them as slow/fast
                    if subprotocol_type == 'Ramp':
                        if len(slope_map) == 2:
                            sorted_epoch_ids = sorted(slope_map.keys(), key=lambda x: slope_map[x])
                            self.qsm.update(table='epoch', where_data={'epoch_id': sorted_epoch_ids[0]},
                                            update_data={'epoch_class': 'slow'})
                            self.qsm.update(table='epoch', where_data={'epoch_id': sorted_epoch_ids[1]},
                                            update_data={'epoch_class': 'fast'})
                # save start and end of subprotocol
                if subprotocol_start_index == '_NaN_':
                    subprotocol_start_index = None
                if subprotocol_end_index == '_NaN_':
                    subprotocol_end_index = None
                logging.debug("Saving start {} and end {} for subprotocol of type {}".format(subprotocol_start_index,
                                                                                             subprotocol_end_index,
                                                                                             subprotocol_type))
                self.qsm.update('subprotocol', {'subprotocol_id': subprotocol_id},
                                {'start_index': subprotocol_start_index, 'end_index': subprotocol_end_index},
                                attempts=10)
        except Exception as e:
            exc_type, exc_obj, exc_tb = sys.exc_info()
            fname = os.path.split(exc_tb.tb_frame.f_code.co_filename)[1]
            logging.warning("Error loading protocol {} {} {} Line {}".format(e, exc_type, fname, exc_tb.tb_lineno))

        # now that epochs have been saved, get good_start_index and good_end_index from goodFrames
        self.save_good_frames(experiment_id, metadata)
        self.save_repeated_measures(experiment_id, metadata)
        self.qsm.update('experiment', where_data={'experiment_id': experiment_id}, update_data={'loading_completed': 1},
                        attempts=10)
        return experiment_id

    def download_files(self, objects):
        """ Download files associated with objects, which is a dict of S3 objects by obj.key
        """
        download_locations = []
        objects_copy = objects.copy()
        if not os.path.exists(self.staging_dir):
            raise IOError("{} does not exist. It has to.".format(staging_dir))
        s3 = boto3.resource('s3')
        total = len(objects)
        count = 0
        for key, obj in objects.items():
            parts = dp.split_path(key)
            subdirectory = parts[0]
            download_dir = os.path.join(self.staging_dir, subdirectory)
            if not os.path.exists(download_dir):
                os.makedirs(download_dir)

            # obj.e_key is a hash of the object contents, but it is not necessarily an md5 checksum
            # so, save the e_key in a separate file after finishing file download, and check this e_key value
            # to determine whether a file needs to be downloaded again.  This is more to save cost than to save time,
            # but it should do both
            source_e_tag = obj.e_tag.replace('"', '')
            source_last_mod = obj.last_modified.astimezone(pytz.utc)
            source_e_tag = obj.e_tag
            # when stored in MySQL, it will become naive, so just make it naive now.
            source_last_mod = source_last_mod.replace(tzinfo=None)
            file_name = ntpath.basename(key)
            count += 1
            # check whether identical file exists.
            dest_file = os.path.join(self.staging_dir, subdirectory, file_name)
            e_tag_file = dest_file + ".etag"
            last_mod_file = dest_file + ".mod"
            dest_e_tag = None
            if os.path.isfile(dest_file):
                if os.path.isfile(e_tag_file) and os.stat(e_tag_file).st_mtime >= os.stat(dest_file).st_mtime:
                    with open(e_tag_file, 'r') as f:
                        dest_e_tag = f.read()
                        logging.debug("{} vs {}".format(dest_e_tag, source_e_tag))
                        if dest_e_tag == source_e_tag:
                            logging.info(
                                "Skipping {} ({} of {}), checksum matches existing file {}.".format(file_name, count,
                                                                                                    total, dest_file))
                            download_locations.append(dest_file)
                            continue
            logging.info("Downloading {} ({} of {}) to {}".format(file_name, count, total, dest_file))
            try:
                try:
                    os.remove(dest_file)
                except:
                    pass
                try:
                    os.remove(e_tag_file)
                except:
                    pass
                try:
                    os.remove(last_mod_file)
                except:
                    pass
                s3.meta.client.download_file(self.s3_bucket, key, dest_file)
                with open(e_tag_file, 'w') as f:
                    f.write(source_e_tag)
                with open(last_mod_file, 'w') as f:
                    f.write(str(source_last_mod))
                del (objects_copy[key])
                download_locations.append(dest_file)
            except botocore.vendored.requests.exceptions.ConnectionError:
                logging.warning("Connection lost, waiting 30s before retrying...")
                time.sleep(30)
                other_locations = self.download_files(objects_copy)
                download_locations.extend(other_locations)
                return download_locations
        return download_locations

    def get_autoload_directories(self):
        """Get the list of directories that have been designated in the db for autoloading
        """

        sql = "select directory from s3_directory where autoload = 1";
        all_rows = self.qsm.query(query_string=sql)
        # if self.cursor is None:
        #     self.connect()
        # c = self.cursor
        # c.execute(sql)
        # all_rows = c.fetchall()
        directories = []
        for row in all_rows:
            directories.append(row[0])
        return sorted(directories, key=lambda x: dp.ucb_first(x))

    def load_files(self, directory, objects):
        """Given a directory and a dict of object keyed with S3 object keys (file names with full path),
        load the corresponding analysis JSON file in staging_dir/directory. Log success and report failures
        """
        loading_start = datetime.datetime.now()
        total_files = len(objects)
        file_count = 0

        for key in objects:
            file_start = datetime.datetime.now()
            file_count += 1
            file_name = ntpath.basename(key)
            logging.info("Loading {} ({} of {}).".format(file_name, file_count, total_files))
            json_file_last_mod = objects[key].last_modified.astimezone(pytz.utc)
            json_file_e_tag = objects[key].e_tag.replace('"', '')
            analysis_json_string = None
            try:
                with open(os.path.join(self.staging_dir, directory, file_name), "r") as f:
                    analysis_json_string = f.read()

            except FileNotFoundError:
                logging.error("Attempt to load non-existent file {} in {}".format(file_name, directory))
                continue
            try:
                self.load_analysis_json(analysis_json_string, json_file_e_tag=json_file_e_tag,
                                        json_file_last_mod=json_file_last_mod)
            except Exception as e:
                traceback.print_exc()
                logging.error("Failed loading: {}".format(file_name))
                logging.error(e)

                continue
            #            logging.info("Completed {}/{}".format(directory,file_name))
            file_end = datetime.datetime.now()
            total_elapsed = file_end - loading_start
            file_elapsed = file_end - file_start
            per_file = total_elapsed / file_count
            logging.info("Completed {}/{} Elapsed: {}; this file: {}: per file: {}".format(directory, file_name,
                                                                                           str(total_elapsed),
                                                                                           str(file_elapsed),
                                                                                           str(per_file)))
            os.remove(os.path.join(self.staging_dir, directory, file_name))
        logging.info("Finished {} ({} files)".format(directory, file_count))

    def load_single_file(self, directory, file_name, dev=False):
        """For use by the parallel version of the autoloader, load a single analysis JSON file given a directory and file_name.
        """
        file_start = datetime.datetime.now()
        logging.info("pid {} Loading {}/{} ".format(os.getpid(), directory, file_name))
        json_file_last_mod = None
        json_file_e_tag = None
        e_tag_file_name = file_name + ".etag"
        last_mod_file_name = file_name + ".mod"
        analysis_json_string = None
        try:
            with open(os.path.join(self.staging_dir, directory, file_name), "r") as f:
                analysis_json_string = f.read()
        except FileNotFoundError:
            logging.error("Attempt to load non-existent file {} in {}; quitting.".format(file_name, directory))
            return False
        if dev is True:
            self.load_analysis_json(analysis_json_string)
            return True

        try:
            with open(os.path.join(self.staging_dir, directory, last_mod_file_name), "r") as f:
                json_file_last_mod = f.read()
            with open(os.path.join(self.staging_dir, directory, e_tag_file_name), "r") as f:
                json_file_e_tag = f.read()
        except FileNotFoundError:
            logging.warning(
                ".mod or .etag file not found for {}/{}/{}, so values will be null".format(staging_dir, directory,
                                                                                           file_name))
        try:
            self.load_analysis_json(analysis_json_string, json_file_e_tag=json_file_e_tag,
                                    json_file_last_mod=json_file_last_mod)
        except Exception as e:
            traceback.print_exc()
            logging.error("Failed loading: {}".format(file_name))
            logging.error(e)
            return False
        file_end = datetime.datetime.now()
        file_elapsed = file_end - file_start
        logging.info("Completed {}/{} Elapsed time: {}".format(directory, file_name, str(file_elapsed)))
        os.remove(os.path.join(self.staging_dir, directory, file_name))
        os.remove(os.path.join(self.staging_dir, directory, last_mod_file_name))
        os.remove(os.path.join(self.staging_dir, directory, e_tag_file_name))
        return True

    def get_file_age_info(self):
        """ Return dict with file age information keyed by base qsm file_name
        """
        qsm = self.qsm
        sql = "select x.experiment_id,a.json_file_last_mod,file_name from experiment x, analysis a where a.experiment_id=x.experiment_id";
        results = qsm.query(sql)
        # Convert tuples to dictionaries
        new_list = []
        for tpl in results:
            new_dict = {'experiment_id': tpl[0], 'json_file_last_mod': tpl[1], 'file_name': tpl[2]}
            new_list.append(new_dict)
        results = new_list
        output = {}
        for result in results:
            file_name = ntpath.basename(result['file_name'])
            output[file_name] = result
        return output

    def get_pending_files(self, directory, staging_directory):
        """ Get list of autoload buckets/directories, then identify any new files they contain (where a file is considered new if there is no corresponding experiment in the target database, or there is a corresponding experiment with a value of ANALYSIS.JSON_FILE_LAST_MOD that is null or precedes the last_mod_date of the S3 file
        """
        s3 = boto3.resource('s3')
        bucket = s3.Bucket(self.s3_bucket)
        prefix = directory + "/"
        p = re.compile("(\d{4}-\d{2}-\d{2}_\d{2}_\d{2}_\d{2}_\d{3}).*\.json")
        results = {}
        file_age_info = self.get_file_age_info()
        download_directory = os.path.join(staging_directory, directory)

        for obj in bucket.objects.filter(Prefix=prefix):
            if not obj.key.endswith(".json"):
                continue
            try:
                date_string = p.search(obj.key).group(1)
            except AttributeError:
                continue
            json_file_name = ntpath.basename(obj.key)
            qsm_file_name = os.path.splitext(json_file_name)[0] + ".qsm"
            # stored qsm filename never contains 'pairwise'
            qsm_file_name = qsm_file_name.replace('pairwise', '')
            downloaded_file_name = os.path.join(download_directory, json_file_name)
            if os.path.isfile(downloaded_file_name):
                logging.info("{} has been downloaded, so it is not pending.".format(downloaded_file_name))
                continue
            # get last mod date.   I will store these as UTC to avoid timezone issues.  It at least sometimes comes as UTC, but
            # I don't know that it always does so convert it.
            source_last_mod = obj.last_modified.astimezone(pytz.utc)
            # when stored in MySQL, it will become naive, so just make it naive now.
            source_last_mod = source_last_mod.replace(tzinfo=None)
            db_last_mod = file_age_info.get(qsm_file_name, {}).get('json_file_last_mod', None)
            if db_last_mod is None or db_last_mod < source_last_mod:
                logging.info("adding {} because {} > {}".format(json_file_name, source_last_mod, db_last_mod))
                results[obj.key] = obj
        results = dp.remove_unpaired(results)
        logging.info("{} pending files for {}.".format(len(results), directory))
        return results

    def get_files_by_substring(self, prefix, substring, directory='temp'):
        """ For a given timestamp (or any substring of the filename), attempt to find corresponding .json file
        and download any files found
        """
        s3 = boto3.resource('s3')
        bucket = s3.Bucket(self.s3_bucket)
        p = re.compile("(\d{4}-\d{2}-\d{2}_\d{2}_\d{2}_\d{2}_\d{3})")
        results = {}
        count = 0
        for obj in bucket.objects.filter(Prefix=prefix):
            if not obj.key.endswith(".json"):
                continue
            if substring not in obj.key:
                continue
            results[obj.key] = obj
        results = dp.remove_unpaired(results)

        res = self.download_files(directory, results)
        return (res)

    @timeout_decorator.timeout(60)
    def get_test_results(self, source_full_path):
        """For a given JSON source file, runs test_optodb_experiment.py, which parses the JSON file, uses the filename
        to try to find a corresponding EXPERIMENT in optodb, then generates JSON from that experiment using
        optodb_experiment.py, then compares the input JSON to the generated JSON and reports any differences found
        using the unittest package.
        """
        logging.info("getting result for {}".format(source_full_path))
        completed = subprocess.run(['python', '/compbio/flavr/python/test_optodb_experiment.py', source_full_path],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        logging.info("completed")
        lines = completed.stderr.decode('utf8')
        lines = lines.splitlines()
        logging.info("Got {} lines from {}.".format(len(lines), source_full_path))
        p = re.compile(r'^([?\-+=]|FAIL:)')
        lines = [line for line in lines if p.match(line)]
        logging.info("Final lines are {} from {}".format(len(lines), source_full_path))
        lines = "\n".join(lines)
        return lines

    def save_test_results(self, source_full_path):
        """Generate test results for the given input file and save the results (in a shortened from which
        attempts to report only mismatch lines
        """
        try:
            results = self.get_test_results(source_full_path)
        except TimeoutError:
            logging.warning("get_test_results timed out for {}".format(source_full_path))
            results = "timed out\n"
        output_file = source_full_path + ".test"
        with open(output_file, "w") as f:
            f.write(results)
        return output_file
