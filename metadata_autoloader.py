import subprocess
import os
import pytz
import re
import datetime
import matlab.engine
from optodb import OptoDB
import logging
import json
import time
metadata_staging = "/compbio/prod/data/metadata_staging"

def get_loadable_pattern(cursor):
    """Search the database for s3 directories that have been marked for autoloading, and return
    a compiled regex that will filter others out
    """

    sql = "select directory from s3_directory where autoload=1"
    cursor.execute(sql)
    all_rows = cursor.fetchall()
    directories = []
    for row in all_rows:
        directory = row[0]
        directories.append(directory)
    if len(directories) == 0:
        directories = ['nothingisloadableiamfullofdespair']
    loadable_pattern = re.compile("(" + "|".join(directories) + ")")
    return loadable_pattern

def get_unloadable_pattern():
    """Return a compiled regex that tries to filter out files containing common red flags that suggest
    they should not be loaded
    """
    unloadable_pattern = re.compile("(no(\s|_)*analy(sis|ze)|misaligned movies|2015_UCB|2016_UCB|CHOOSE MICROSCOPE HERE|2018-08-09_16_02_09_878|2018-08-24_16_24_14_160|2019-02-27_13_17_52_400|U54-002)",re.IGNORECASE)

    return unloadable_pattern

def add_dish_id(metadata):
    """Add dishId and fovId fields to metadata.  These are normally added by the analysis code but can be
    easily generated from available metadata
    """
    experiment = metadata.get('experiment',None)
    if experiment is not None:
        dish_id = experiment.get('dishId',metadata.get('DishId',None))
        fov_number = experiment.get('fov',None)
        if dish_id is None:
            plate_number = experiment.get('plateNumber',None)
            date = experiment.get('datetime',None)
            if plate_number is not None and date is not None:
                (date) = date.split(" ")[0]
                dish_id = "Dish {} {}".format(plate_number,date)
                experiment['dishId'] = dish_id
                if fov_number is not None:
                    fov_id = "{} Fov {}".format(dish_id,fov_number)
                    experiment['fovId'] = fov_id
    return metadata

def has_loaded(cursor,full_path):
    just_root = None
    just_file = os.path.basename(full_path)
    just_root = os.path.splitext(just_file)[0]
    if just_root:
        sql = "select experiment_id from experiment where file_name like '%{}%'".format(just_root)
        cursor.execute(sql)
        rows = cursor.fetchall()
        return len(rows) > 0
    else:
        return False

def load_json_files(json_files,schema=None,instance=None):
    """Given a list of json files, load them into the database as metadata using optodb.load_metadata_json()
    """
    odb = OptoDB()
    odb.schema = schema
    odb.instance = instance
    odb.connect()
    logging.info("Connected to {}".format(odb.qsm))
    total = len(json_files)
    logging.info("Loading {} metadata files.".format(total))
    for index,file in enumerate(json_files):
        logging.info("Index {} file {}".format(index,file))
        number = index + 1
        logging.info("current_json_queue_size: {}".format(total - index))
        logging.info("Loading {} ({} of {}).".format(file,number,total))
        if has_loaded(odb.cursor,file):
            logging.info("File {} has already been loaded...skipping.")
            continue
        try:
            with open(file,'r') as f:
                metadata_json = f.read()
            metadata = json.loads(metadata_json)
            # json file actually contains metadata wrapped in a dict
            metadata = metadata['metadata']
            metadata = add_dish_id(metadata)
            metadata_json = json.dumps(metadata)
        except:
            logging.error("Failed to get metadata json for {}".format(file))
            continue
        try:
            odb.load_metadata_json(metadata_json)
            logging.debug("Loaded metadata for {}".format(file))
        except Exception as e:
            logging.warning("Loading error causing skip:  {}".format(str(e)))
            continue
        os.remove(file)
    logging.info("Done loading.")
    logging.info("current_json_queue_size = 0")
    logging.info("current_qsm_queue_size = 0")

def generate_json(movie_files):
    """Taking as input a list of movie files and create .json files containing metdata json in the metadata_staging directory
    using the matlab.engine package and the WriteJSONFile.m function (which is a wrapper for LoadMovie and jsonlab.savejson()
    """
    json_files = []
    total = len(movie_files)
    if total > 0:
        logging.debug("starting matlab")
        eng = matlab.engine.start_matlab()
        logging.debug("started matlab")
        logging.debug("setting the path")
        eng.addpath(eng.genpath("/compbio/prod/matlab/Analysis"));
        logging.debug("set path")
        json_files = []
        attempted = 0
        successful = 0
        for movie_file in movie_files:
            logging.info("current_qsm_queue_size: {}".format(total - successful))
            attempted += 1
            json_file_name = os.path.basename(movie_file)
            json_file_name = json_file_name.replace(".qsm",".json")
            if os.path.isfile(os.path.join(metadata_staging,json_file_name)):
                successful += 1
                logging.info("Skipping JSON for {} ({} of {} with {} successful so far), because it has already been created.".format(movie_file,attempted,total,successful))
            else:
                logging.info("Generating JSON for {} ({} of {} with {} successful so far)".format(movie_file,attempted,total,successful))
                try:
                    json_file_name = eng.WriteJSONFile(movie_file,metadata_staging)
                except matlab.engine.MatlabExecutionError:
                    logging.warning("Could not get metadata for {}".format(movie_file))
                    continue
            json_files.append(os.path.join(metadata_staging,json_file_name))
            successful = len(json_files)
            logging.info("Created JSON {} in {}".format(json_file_name,metadata_staging))
    else:
        logging.info("No pending files to load.")
    return json_files


def get_pending_movies(schema='optodb',instance='prod',directory=None):
    """Identify .qsm files in Production Data on storage.qstatebio.ocal that are not already represented in the database
    (these will be loaded as metadata, which can be used by the analysis code so that metadata corrections in the db
    will be honored
    """
    odb = OptoDB()
    odb.schema = schema
    odb.instance = instance
    odb.connect()
    qsm = odb.qsm
    c = qsm.cursor
    loaded_files = []
    sql = "select experiment_id,file_name from experiment"
    c.execute(sql)
    all_files = c.fetchall()
    for row in all_files:
        (experiment_id,full_path) = row
        if full_path:
            just_file = os.path.basename(full_path)
            loaded_files.append(just_file)
    timestamp_pattern = re.compile("(\d{4}-\d{2}-\d{2}_\d{2}_\d{2}_\d{2}_\d{3})")
    unloadable_pattern = get_unloadable_pattern()
    loadable = []
    command = "find {} -name \*.qsm".format(directory)
    logging.info("searching {}".format(directory))
    out = subprocess.Popen(command,shell=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    (stdout,stderr) = out.communicate()
    file_list = stdout.decode().split("\n")
    logging.info("iterating over {} files from {}".format(len(file_list),directory))
    for full_path in file_list:
        logging.debug(full_path)
        if unloadable_pattern.search(full_path):
            logging.debug("{} is unloadable".format(full_path))
            continue
        m = timestamp_pattern.search(full_path)
        just_file = os.path.basename(full_path)
        if just_file in loaded_files:
            logging.debug("Already in db")
            pass
        elif full_path.endswith(".qsm"):
            logging.info("Adding {}".format(full_path))
            loadable.append(full_path)
    logging.info("{} loadable files".format(len(loadable)))
    return loadable



if __name__ == "__main__":
    """When machine reboots (or process restarts) allow 5 minutes before doing anything.  This will prevent a /Volumes/MantraArchive folder from being created before the MantraArchive external drive has a chance to mount.  I think.
    """
    logging.basicConfig(level=logging.INFO,format='%(process)s %(asctime)s %(levelname)s %(message)s')
    schema = 'optodb'
    instance = 'prod'
    odb = OptoDB()
    odb.schema = schema
    odb.instance = instance
    odb.connect()
    c = odb.cursor
    logging.info("connected to {}".format(odb.qsm))
    while True:
        logging.info("Beginning load cycle.")
        logging.info("current_json_queue_size = 0")
        logging.info("current_qsm_queue_size = 0")
        sql = "select directory from s3_directory where autoload=1"
        c.execute(sql)
        projects  = []
        all_projects = c.fetchall()
        for row in all_projects:
            (project,) = row
            projects.append(project)
        for directory in ('productionData','volatileData','internalData'):
            for project in projects:
                subdirectory = os.path.join("/mnt/storage",directory,project)
                if os.path.isdir(subdirectory):
                    pending_movies = get_pending_movies(schema=schema,instance=instance,directory=subdirectory)
                    json_files = generate_json(pending_movies)
                    if len(json_files) > 0:
                        load_json_files(json_files,schema=schema,instance=instance)
                logging.info("Finished {}.".format(subdirectory))
            logging.info("Finished {}.".format(directory))
        logging.info("Finished cycle.")
        time.sleep(60)
