#!/usr/bin/env
from optodb import OptoDB
import os
import shutil
import MySQLdb
import re
import traceback
import datetime
import ntpath
import logging
import time
import multiprocessing
import queue
import sys

# Initialize a global lock for multiprocessing
lock = multiprocessing.Lock()

info_log_file = "/var/log/qstate/autoloader.log"
err_log_file = "/var/log/qstate/autoloader.err"

logging.basicConfig(level=logging.INFO,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s',filename=info_log_file)
logging.basicConfig(level=logging.ERROR,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s',filename=err_log_file)

"""This is a parallelized version of the original, serial autoloader. It uses multiprocessing to launch multiple processes
each of which takes loading request from loading_queue until there are none left.Then it waits until the next cycle.
"""
# location of project-named subdirectories contain downloaded files ready for loading.
staging_dir = "/home/ec2-user/staging/optodb_staging"
local_analysis_dir = "/mnt/storage/internalData/localAnalysis"

def loader_main(loading_queue,schema,instance,dev_fp='',dev=False):
    """ Take a file from the queue, load it, and repeat until queue is empty. 
    """
    print(os.getpid()," working")
    odb = OptoDB()
    odb.schema = schema
    odb.instance = instance
    odb.connect()
    logging.info("Connected to {}".format(odb.qsm))

    if dev is True:
        odb.staging_dir = ""
        (path, file) = os.path.split(dev_fp)
        odb.load_single_file(path, file, dev)
    else:
        while True:
            approximate_size = loading_queue.qsize()
            logging.info("current_queue_size = {}".format(approximate_size))
            try:
                # get the next needed file; don't wait if there isn't one, that means you're done.
                file_full_path = loading_queue.get(block=True,timeout=5)
            except queue.Empty:
                logging.info("Queue is empty.  Process {} is returning.".format(os.getpid()))
                break
            (path,file) = os.path.split(file_full_path)
            odb.load_single_file(path,file)
            logging.info("Process {} loaded {}.".format(os.getpid(),file_full_path))
    

def sort_by_date(json_files):
    json_files = sorted(json_files,reverse=True,key = lambda x:os.path.basename(x))
    return json_files

def get_downloaded_files(staging_dir,local_analysis_dir,odb):
    """Check staging dir and get a list of .json files that are in some subdirectory there.  By convention,
    subdirectories are named for projects (e.g 2017_UCB), but anything in a direct subdirectory of 
    staging_dir will be considered loadable
    """

    # retrieve blacklist (movies that won't be loaded)
    select_table = 'experiment_blacklist'
    sql = "SELECT CONCAT(project,'_',json_filename) AS exclude_file from {}".format(select_table)
    odb.cursor.execute(sql)
    blacklist = odb.cursor.fetchall()
    blacklist = [x[0] for x in blacklist]

    json_files = []
    subdirectories = [name for name in os.listdir(staging_dir)
                      if os.path.isdir(os.path.join(staging_dir, name))]
    for sub in sorted(subdirectories):
        json_files.extend([os.path.join(staging_dir,sub,file) for file in os.listdir(os.path.join(staging_dir,sub))
                      if file.endswith(".json") and sub+'_'+file not in blacklist])
    ## BEGIN commenting entire block to prevent local analyses
    # total_files = len(json_files)
    # local_count = 1500 - total_files
    # if local_count > 500:
    #     local_count = 500
    # logging.info("There are {} staged file; will add up to  {} local files.".format(total_files,local_count))
    # # add up to 500 local analysis files
    # if local_count > 0:
    #     subdirectories = [name for name in os.listdir(local_analysis_dir)
    #                       if os.path.isdir(os.path.join(local_analysis_dir,name))]
    #     local_json_files = []
    #     for sub in sorted(subdirectories):
    #         logging.info("Checking {}".format(os.path.join(local_analysis_dir,sub)))
    #         if os.path.isdir(os.path.join(local_analysis_dir,sub)):
    #             local_json_files.extend([os.path.join(local_analysis_dir,sub,file) for file in os.listdir(os.path.join(local_analysis_dir,sub))
    #                                      if file.endswith(".json")])
    #         if len(local_json_files) > local_count:
    #             break
    #     if len(local_json_files) > local_count:
    #         local_json_files = local_json_files[0:local_count]
    #     logging.info("Adding {} local files.".format(len(local_json_files)))
    #     # move these files to staging (where optodb.py expects them to be)
    #     formerly_local_json_files = []
    #     for path in local_json_files:
    #         new_path = path.replace(local_analysis_dir,staging_dir)
    #         new_dir,new_file = os.path.split(new_path)
    #         if not os.path.isdir(new_dir):
    #             os.makedirs(new_dir)
    #         try:
    #             shutil.move(path,new_path)
    #         except:
    #             raise
    #         formerly_local_json_files.append(new_path)
    #         logging.info("Moved {} ({} of {}).".format(path,len(formerly_local_json_files), len(local_json_files)))
    #     json_files = json_files + formerly_local_json_files
    # json_files = sort_by_date(json_files)
    ## END commenting entire block to prevent local analyses
    print('json_files: ')
    print(json_files)
    return json_files

# The time a loading cycle takes is unpredictable (it is a function of how many files there are to load, 
# how many sources they contain, etc.  If a cycle completes quickly, we don't want to start a new cycle immediately,
# because this will incur extra s3 costs. So, as soon as a cycle finishes, or min_cycle_delta after the last cycle start,
# whichever comes last. I'm going to try 8 hours to start:

min_cycle_delta = datetime.timedelta(minutes=10)

def run_cycle_multi(processes=1,staging_dir=None,schema=None,instance=None):
    """Launch a loading cycle with the specified number of processes.  Return time in seconds to sleep before next cycle
    """
    cycle_start = datetime.datetime.now()
    odb = OptoDB()
    odb.schema = schema
    odb.instance = instance
    odb.staging_dir = staging_dir
    odb.connect()
    logging.info("Connection to {}".format(odb.qsm));
    pending_files = get_downloaded_files(staging_dir,local_analysis_dir,odb)
    file_count = len(pending_files)
    # if there are files to load...
    if file_count > 0:
        # create a queue; possible it doesn't need to be joinable but i initially could not get it to work 
        # with a regular queue
        loading_queue = multiprocessing.JoinableQueue()
        # add all the files
        [loading_queue.put(file) for file in pending_files]
        logging.info("starting_queue_size = {}".format(file_count))
        # spawn a pool of processes
        logging.info("Spawning {} process(es) for queue of {} files".format(processes,file_count))

        pool = multiprocessing.Pool(processes,loader_main,(loading_queue,schema,instance,staging_dir))
        # took me a while to understand I need to close and then join the pool.  I don't really understand this...
        pool.close()
        pool.join()
        cycle_end = datetime.datetime.now()
        cycle_time_delta = cycle_end - cycle_start
        cycle_time_seconds = cycle_time_delta.total_seconds()
        cycle_hours, remainder = divmod(cycle_time_seconds,3600)
        cycle_minutes,cycle_seconds = divmod(remainder,60)
        seconds_per_file = cycle_time_seconds/file_count
        file_hours, remainder = divmod(seconds_per_file,3600)
        file_minutes,file_seconds = divmod(remainder,60)
        file_delta = cycle_time_delta/file_count
        
        # report completion of the cycle and some stats
        
        logging.info("Completed queue of {} files in {}h {}m {}s ({} per file).".format(file_count,cycle_hours,cycle_minutes,cycle_seconds,str(file_delta)))
    else:
        logging.info("current_queue_size = 0")
        logging.info("No files to load.")
        cycle_end = datetime.datetime.now()
    next_cycle_time = cycle_start + min_cycle_delta
    sleep_time_seconds = None
    # report time of start of next cycle
    # if we have exceeded min_cycle_delta, just start new cycle immediately
    if next_cycle_time <= cycle_end:
        logging.info("Beginning next cycle immediately.")
        sleep_time_seconds = 0
    else:
        sleep_time_delta = (cycle_start + min_cycle_delta) - cycle_end
        sleep_time_seconds = sleep_time_delta.total_seconds()
        # if time to sleep is negative, make it zero
        if sleep_time_seconds < 0:
            sleep_time_delta = datetime.timedelta(0)
            sleep_time_seconds = 0
    hours, remainder = divmod(sleep_time_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    # report and return time to sleep
    logging.info("Next cycle begins in {}h {}m {}s at {}".format(hours,minutes,seconds,str(next_cycle_time)))
    return sleep_time_seconds
                     
                                                                     
if __name__ == "__main__":
    """When machine reboots (or process restarts) allow 5 minutes before doing anything.  This will prevent a /Volumes/MantraArchive folder from being created before the MantraArchive external drive has a chance to mount.  I think.
    """
    if len(sys.argv) == 2:
        # location of project-named subdirectories contain downloaded files ready for loading.
        staging_dir = "/home/ec2-user/staging/optodb_staging_dev"
        local_analysis_dir = "/mnt/storage/internalData/localAnalysis"

        # check if it is 'dev-serial' or 'dev-parallel'
        # --- serial-dev mode -------------------------
        if sys.argv[1]=='dev-serial':
            dev_full_path = os.path.join("C:\\Users\gus.munoz\Downloads","2021-05-14_18_00_21_299-FireflyThree-2g.json")
            loader_main(loading_queue=None,schema='optodb',instance='dev',dev_fp=dev_full_path,dev=True)
        # --- parallel-dev mode -----------------------
        elif sys.argv[1]=='dev-parallel':
            logging.basicConfig(level=logging.INFO,format='%(process)s %(asctime)s %(levelname)s %(message)s')
            while True:
                sleep_time = run_cycle_multi(processes=8,schema='optodb',instance='dev',staging_dir=staging_dir)
                logging.info("Finished cycle, sleeping for {} seconds.".format(sleep_time))
                time.sleep(sleep_time)
        else:
            logging.error("not a useful input argument to run the autoloader. Terminating call.")
    elif len(sys.argv) > 2:
        logging.error("Too many input arguments to unpack")


    else: #normal function (production)
        logging.basicConfig(level=logging.INFO,format='%(process)s %(asctime)s %(levelname)s %(message)s')
        while True:
            sleep_time = run_cycle_multi(processes=8,schema='optodb',instance='prod',staging_dir=staging_dir)
            logging.info("Finished cycle, sleeping for {} seconds.".format(sleep_time))
            time.sleep(sleep_time)
    
