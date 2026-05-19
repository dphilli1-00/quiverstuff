from qsmysql import QSMySQL
from qsmysql import get_qsmysql
from qsoracle import QSOracle
import struct
import re
import binascii
import array
import sys
import warnings
import datetime
import time
# import _mysql_exceptions
import logging
import math # for get_list_from_hex()
import os
import glob
import json
import copy
import cx_Oracle


def _get_deltasoft_cache():
    """ In some case, pre-loading the complete deltasoft mapping between Q-State and Vendor compound IDs
    can be faster than doing a lot of individual lookups.  That's why I added this method and the option
    to use preloading when instantiating plates.  BUT: It turns out this is very rarely (maybe never) faster
    compared to loading plate-by-plate (it would be faster than loading well-by-well, but we don't do that
    here.  So, this should probably not be used and I may eventually remove it if I convince myself of this 
    completely
    """

    logging.info("Pre-loading deltasoft cache as requested...")
    qso = QSOracle()
    qso.connect()
    c = qso.cursor
    sql = """
        SELECT corp_id,batch_num,object_supplier_object_id,object_supplier_batchref 
          FROM chemreg.chemreg_batch"""
    c.execute(sql)
    all_rows = c.fetchall()
    deltasoft_cache = {}
    for row in all_rows:
        (compound_id,batch_id,vendor_compound_id,vendor_batch_id) = row
        if compound_id is not None or batch_id is not None:
            deltasoft_cache.setdefault(compound_id,{})[batch_id] = (vendor_compound_id,vendor_batch_id)
    logging.info("Pre-loading complete.")
    return deltasoft_cache

class CompoundWell(object):
    """Simple container for well info; it is instantiated with a dict of
    attribute value pairs
    """
    def __init__(self,data):
        for k,v in data.items():
            setattr(self,k,v)

    def __str__(self):
        return "\t".join([str(x) for x in (self.compound_plate_barcode,
                                           self.cell_plate_barcode,
                                           self.well_number,
                                           self.well_location,
                                           self.compound_id,
                                           self.batch_id,
                                           self.concentration,
                                           self.concentration_units,
                                           self.vendor_compound_id,
                                           self.vendor_batch_id)])

    def __repl__(self):
        return CompoundWell(self.__dict__)

class CompoundPlate(object):
    """ Object representing a compound plate and its attributes and contents.
    """
    def get_json(self):
        plate_dict = {
          'wells': [], 
          '_by_well_location': {}, 
          '_by_well_number': {}
        }
        for plate_index in range(len(self.wells)):
            well_location = self.wells[plate_index].well_location
            well_number = self.wells[plate_index].well_number
            plate_dict['wells'].append(json.dumps(self.wells[plate_index].__dict__))
            plate_dict['_by_well_location'][well_location] = plate_dict['wells'][plate_index]
            plate_dict['_by_well_number'][well_number] = plate_dict['wells'][plate_index]
            
        plate_dict['registration_date'] = self.registration_date.strftime("%Y-%m-%d")
        return json.dumps(plate_dict)    

    def get_compound_plates(
            self,compound_plate_barcodes = None,compound_plate_ids = None,
            barcode_substring = None,preload_deltasoft = False,
            cell_plate_barcodes=None,oracle_user=None,oracle_password=None):
        """ Constructor method to create a bunch of plate objects at once based 
        on various criteria.
        """
        # as noted above, it is probably not worth preloading the deltasoft data...
        deltasoft_cache = None
        if preload_deltasoft:
            deltasoft_cache = _get_deltasoft_cache()
        output = []
        # create a plate for each of a list of barcodes
        if compound_plate_barcodes:
            if isinstance(compound_plate_barcodes,str):
                compound_plate_barcodes = (compound_plate_barcodes,)
            for barcode in compound_plate_barcodes:
                cp = CompoundPlate(
                    compound_plate_barcode=barcode,
                    deltasoft_cache=deltasoft_cache,
                    oracle_user=oracle_user,
                    oracle_password=oracle_password,
                    qsms=self.qsms,
                    qso=self.qso)
                output.append(cp)
        # create a plate for each of a list of plate_ids
        elif compound_plate_ids:
            for compound_plate_id in compound_plate_ids:
                cp = CompoundPlate(
                    compound_plate_id=compound_plate_id,
                    deltsoft_cache=deltasoft_cache,
                    oracle_user=oracle_user,
                    oracle_password=oracle_password,
                    qsms=self.qsms,
                    qso=self.qso)
                output.append(cp)
        # create a plate for each plate who's barcode matches a substring
        elif barcode_substring:
            sql = """
                SELECT barcode 
                  FROM compound_plate 
                 WHERE barcode like %s AND (deprecated is null or deprecated = 0)"""
            qsms = self._get_qsms()
            qsms.connect()
            all_rows = qsms.query(query_string=sql, parameters=(barcode_substring + "%%",))
            total = len(all_rows)
            count = 1
            for row in all_rows:
                (barcode,) = row
                logging.info("Getting {} of {}".format(count,total))
                count += 1
                cp = CompoundPlate(
                    compound_plate_barcode=barcode,
                    deltasoft_cache=deltasoft_cache,
                    oracle_user=oracle_user,
                    oracle_password=oracle_password,
                    qsms=self.qsms,
                    qso=self.qso)
                output.append(cp)
        elif cell_plate_barcodes:
            qsms = self._get_qsms()
            for cell_plate_barcode in cell_plate_barcodes:
                # This query returns any compoundPlateBarcodes that are associated
                # with the given cellPlateBarcode in OptoDB experimental metadata
                sql = """
                    SELECT DISTINCT xp2.parameter_value as compoundPlateBarcode 
                      FROM optodb.experiment_parameter xp1 
                      JOIN optodb.experiment_parameter_type xpt1 on xp1.experiment_parameter_type_id = xpt1.experiment_parameter_type_id 
                      JOIN optodb.experiment_parameter xp2 on xp2.experiment_id = xp1.experiment_id 
                      JOIN optodb.experiment_parameter_type xpt2 on xpt2.experiment_parameter_type_id = xp2.experiment_parameter_type_id 
                     WHERE xpt1.name = 'cellPlateBarcode' 
                       AND xpt2.name='compoundPlateBarcode' 
                       AND xp1.parameter_value = %s"""
                all_rows = qsms.query(query_string=sql, parameters=(cell_plate_barcode,))
                if len(all_rows) == 0:
                    logging.warning("No compound plate barcode found for cell plate barcode {}".format(cell_plate_barcode))
                    continue
                elif len(all_rows) > 1:
                    raise ValueError("Cell plate barcode {} returned multiple compound plate barcodes, which is unexpected.")
                else:
                    (compound_plate_barcode,) = all_rows[0]
                    cp = CompoundPlate(
                        compound_plate_barcode=compound_plate_barcode,
                        cell_plate_barcode=cell_plate_barcode,
                        deltasoft_cache=deltasoft_cache,
                        oracle_user=oracle_user,
                        oracle_password=oracle_password,
                        qsms=self.qsms,
                        qso=self.qso)
                    output.append(cp)
        return output

    def _get_qsms(self):
        """ Get a MySQL database handle.
        """
        if self.qsms:
            return self.qsms
        else:
            qsms = get_qsmysql(
                schema=self.schema,
                instance=self.instance,
                db=self.mysql_db,
                host=self.mysql_host,
                port=self.mysql_port,
                user=self.mysql_user,
                password=self.mysql_password)
            self.qsms = qsms

    def _get_qso(self):
        """ Get an Oracle database handle
        """
        if self.qso:
            return self.qso
        else:
            try:
                qso = QSOracle(user=self.oracle_user,password=self.oracle_password)
                qso.connect()
                self.qso = qso
            except cx_Oracle.DatabaseError as e:
                logging.warning("Connection to Deltasoft db failed; vendor compoundIds will not be available")

    def __init__(
            self, compound_plate_barcode=None, cell_plate_barcode=None, supplier_barcode=None,
            supplier=None, deltasoft_cache=None, preload_deltasoft=False, mysql_user='readonly',
            schema='phtsp', instance='prod', mysql_password='readonly', mysql_db=None,
            mysql_host=None, mysql_port=None, oracle_user=None, oracle_password=None,
            qsms=None, qso=None):
        # db connection defaults to be passed to qsmysql
        self.schema = schema
        self.instance = instance
        self.mysql_db = mysql_db
        self.mysql_host = mysql_host
        self.mysql_port = mysql_port
        self.mysql_user = mysql_user
        self.mysql_password = mysql_password
        self.oracle_user = oracle_user
        self.oracle_password = oracle_password
        self.testing = False
        # get required db handles
        self.qsms = qsms
        self.qso = qso
        if qsms is None:
            self._get_qsms()
        if qso is None:
            self._get_qso()
        # as described in more detail above, you probably shouldn't preload...
        if preload_deltasoft:
            self.deltasoft_cache = self._get_deltasoft_cache
        else:
            self.deltasoft_cache = deltasoft_cache
        self.cursor = self.qsms.cursor
        self.compound_plate_barcode = compound_plate_barcode
        self.cell_plate_barcode = cell_plate_barcode
        self.supplier_barcode = supplier_barcode
        self.supplier = supplier
        self.wells = None
        self._by_well_number = None
        self._by_well_location = None
        self._vendor_data = None
        if compound_plate_barcode or supplier_barcode:
            # populate plate-level data from QSP
            self.populate()
            # add well-level information
            self.get_wells()

    def populate(self):
        """ Lookup and store plate data based on barcode or supplier barcode (in that order).
        """
        sql = """
            SELECT 
                compound_plate_id,
                barcode,
                supplier_barcode,
                registration_date,
                base_concentration,
                cp.compound_plate_type_id,
                cpt.name as compound_plate_type,
                source_compound_plate_id,
                cp.project_id,
                p.name as project,
                cp.compound_plate_supplier_id,cps.name as compound_plate_supplier,
                cp.compound_library_id,cl.name as compound_library,
                well_count,
                source_quadrant,
                narp,
                assay_dilution_factor 
            FROM compound_plate cp 
            LEFT JOIN compound_plate_type cpt on cpt.compound_plate_type_id = cp.compound_plate_type_id 
            LEFT JOIN cell_culture.project p on p.project_id = cp.project_id 
            LEFT JOIN compound_plate_supplier cps on cps.compound_plate_supplier_id=cp.compound_plate_supplier_id 
            LEFT JOIN compound_library cl on cp.compound_library_id = cl.compound_library_id 
            WHERE (cp.deprecated is null or cp.deprecated = 0)"""
        if self.compound_plate_barcode:
            sql += " and barcode = %s"
            all_rows = self.qsms.query(
                query_string=sql, 
                parameters=(self.compound_plate_barcode,),
                use_dict_cursor=True)
        elif self.supplier_barcode:
            param = [self.supplier_barcode]
            sql += " and supplier_barcode = %s"
            if self.supplier:
                sql += " and cps.name = %s "
                param.append(self.supplier)
            all_rows = self.qsms.query(
                query_string=sql, 
                parameters=tuple(param),
                use_dict_cursor=True)
        row_count = len(all_rows)
        if row_count == 0:
            raise ValueError("Plate lookup criteria found no hits")
        elif row_count > 1:
            raise ValueError("Plate lookup criteria returned multiple hits ({})".format(row_count))
        else:
            row = all_rows[0]
            for key,val in row.items():
                key = key.lower()
                try:
                    current_val = getattr(self,key)
                except AttributeError:
                    current_val = None
                if not current_val:
                    setattr(self,key,val)
        if not self.cell_plate_barcode:
            self.add_cell_plate_barcode()
        return True



    def get_well_location(self,well_count,well_number,digits):
        """ Utility function for converting a well_number (e.g. 1-96) to a well_location (e.g. A01)
        """

        if well_count == 96:
            rows,columns = 8,12
        elif well_count == 384:
            rows,columns = 16,24
        else:
            raise ValueError("well_count must be 96 or 384, not {}.".format(well_count))
        # convert 1-indexed well number to well location based on number of rows and columns
        row_index = int((well_number-1)/(columns))
        row_letter = chr(65 + row_index)
        col_index = (well_number - 1) % columns
        col_number = col_index + 1
        well_location = "{}{:0{}d}".format(row_letter,col_number,digits)
        return well_location

    def get_row_and_col(self,rows,columns,well_number):
        """ Utility function to convert a well number (one-indexed, row-buy-row)
        to a row and column (one-indexed)
        """
        # convert 1-indexed well number to well location based on number of rows and columns
        if well_number is None:
            return (None,None)
        row_index = int((well_number-1)/(columns))
        row_number = row_index + 1
        row_letter = chr(65 + row_index)
        col_index = (well_number - 1) % columns
        col_number = col_index + 1
        well_location = "{}{:02d}".format(row_letter,col_number)
        return (row_number,col_number)

    def get_well_number(self,well_count,well_location):
        """ Untilityfunction for converting a well location (e.g. B10) to a well number (22)
        """
        if well_count == 96:
            rows,cols = 8,12
        elif well_count == 384:
            rows,cols = 16,24
        else:
            raise ValueError("well_count must be 96 or 384, not {}.".format(well_count))
        m = re.match(r'([A-Za-z])(\d+)',well_location)
        try:
            letter = m.group(1).upper()
            number = m.group(2)
        except ValueError:
            logging.warning("Invalid well location {}".format(well_location))
            return None
        row = ord(letter) - 64
        col = number
        well_number = (row - 1) * cols + (col - 1)
        return well_number

    def get_well_count(self,compound_plate_barcode = None,compound_plate_id = None):
        """ Get the number of wells for the plate (typically 96 or 384)
        """
        qsms = self.qsms
        if compound_plate_id:
            sql = "select well_count from compound_plate where compound_plate_id = %s and (deprecated is null or deprecated = 0)"
            row = qsms.query(query_string=sql,parameters=(compound_plate_id,))[0]
        elif compound_plate_barcode:
            sql = "select well_count from compound_plate where barcode = %s and (deprecated is null or deprecated = 0)"
            row = qsms.query(query_string=sql,parameters=(compound_plate_barcode,))[0]
        
        return row[0]

    def get_well(self,well_number = None,well_location = None):
        """ Instantiate the well for this plate based on a well_number (1-indexed, row-by-row) or well_location (e.g. A03)
        """
        if self.wells is None:
            self.get_wells()
        if well_number:
            return self._by_well_number.get(well_number,None)
        elif well_location:
            return self._by_well_location.get(well_number,None)
        else:
            logging.warning("No well specifier (well_number or well_location) provided)")
            return None

    def add_cell_plate_barcode(self):
        """Get any associated cell plate barcode from optodb
        """
        sql = """
            SELECT DISTINCT xp1.parameter_value as cellPlateBarcode 
                       FROM optodb.experiment_parameter xp1 
                       JOIN optodb.experiment_parameter_type xpt1 on xp1.experiment_parameter_type_id = xpt1.experiment_parameter_type_id 
                       JOIN optodb.experiment_parameter xp2 on xp2.experiment_id = xp1.experiment_id 
                       JOIN optodb.experiment_parameter_type xpt2 on xpt2.experiment_parameter_type_id = xp2.experiment_parameter_type_id 
                      WHERE xpt1.name = 'cellPlateBarcode' 
                        AND xpt2.name='compoundPlateBarcode' 
                        AND xp2.parameter_value = %s"""
        qsms = self._get_qsms()
        all_rows = qsms.query(query_string=sql, parameters=(self.compound_plate_barcode,))
        if len(all_rows) == 0:
            logging.info("No cell plate barcode found for {}".format(self.compound_plate_barcode))
            setattr(self,'cell_plate_barcode',None)
        elif len(all_rows) > 1:
            raise ValueError("Multiple cell plate barcodes returned for {}".format(self.compound_plate_barcode))
        else:
            setattr(self,'cell_plate_barcode',all_rows[0][0])

    def add_vendor_ids(self):
        """ Get vendor IDs for each well from the deltasoft database
        """
        if self.deltasoft_cache:
            self._vendor_data = self.deltasoft_cache
        else:
            qso = self.qso
            if qso is None:
                logging.warning("There is no connection to the deltasoft database, so vendor IDs will not be added.")
                return
            c = qso.cursor
            if not self._vendor_data:
                self._vendor_data = {}
            compound_ids = []
            for each_well in self.wells:
                if each_well.compound_id.startswith('QS'):
                    compound_ids.append(each_well.compound_id)
            if compound_ids:
                sql = """SELECT object_supplier_object_id,object_supplier_batchref,corp_id,batch_num 
                           FROM chemreg.chemreg_batch 
                          WHERE corp_id in ('""" + "','".join(compound_ids) + "')"
                c.execute(sql)
                all_rows = c.fetchall()
                for row in all_rows:
                    (vendor_compound_id,vendor_batch_id,compound_id,batch_id) = row
                    self._vendor_data.setdefault(compound_id,{})[batch_id] = (vendor_compound_id,vendor_batch_id)
            else:
                logging.info("No compoundIds")
        for well in self.wells:
            result = self._vendor_data.get(well.compound_id,{}).get(well.batch_id,(None,None))
            setattr(well,'vendor_compound_id',result[0])
            setattr(well,'vendor_batch_id',result[1])

    def get_wells(self):
        """ Lookup and store well data 
        """
        self.wells = []
        self._by_well_number = {}
        self._by_well_location = {}
        sql = """
            SELECT 
                compound_plate_contents_id,
                cp.compound_plate_id,
                cp.barcode as compound_plate_barcode,
                cp.well_count,
                well_number,
                compound_id,
                batch_id,
                concentration,
                concentration_units,
                s.solvent_id,
                s.name as solvent,
                sublibrary,
                batch_exists,
                volume,
                volume_units,
                galenea_compound_id,
                galenea_batch_id 
            FROM compound_plate_contents cpc 
            JOIN compound_plate cp ON cp.compound_plate_id=cpc.compound_plate_id 
            LEFT JOIN solvent s ON s.solvent_id=cpc.solvent_id 
            WHERE cp.compound_plate_id = %s 
            ORDER BY well_number"""
        all_wells = self.qsms.query(
            query_string=sql,
            parameters=(self.compound_plate_id,),
            use_dict_cursor=True)
        for row in all_wells:
            row['well_location'] = self.get_well_location(row['well_count'],row['well_number'],2)
            row['cell_plate_barcode'] = self.cell_plate_barcode
            row['vendor_compound_id'] = None
            row['vendor_batch_id'] = None
            well = CompoundWell(row)
            self.wells.append(well)
            well_number = well.well_number
            assert well_number not in self._by_well_number,"Well number {} for plate {} has multiple contents (which is surprising)".format(well.well_number,well.compound_plate_barcode)
            self._by_well_number[well.well_number] = well
            self._by_well_location[well.well_location] = well
            well_location3 = self.get_well_location(well.well_count,well.well_number,3)
            self._by_well_location[well.well_location] = well
        self.add_vendor_ids()
        return self.wells
