#!/usr/bin/env
from optodb import OptoDB
from dbsft import dbSFT
import os
import MySQLdb
import re
import traceback
import datetime
import ntpath
import logging
import time
import multiprocessing
import queue
import subprocess

archive_dir = "/mnt/storage/internalData/sftArchive"

def sfter_main(sft_queue,schema,instance,archive_dir):
    """ Take a file from the queue, make and save an SFT, and repeat until queue is empty. 
    """
    dbsft = dbSFT(schema=schema,instance=instance,use_archived_data=False)
    dbsft.odb.connect()
    subdir_p = re.compile("\d+(\d{3})")
    while True:
        approximate_size = sft_queue.qsize()
        logging.info("current_queue_size = {}".format(approximate_size))
        try:
            # get the next analysis_id; don't wait if there isn't one, that means you're done.
            analysis_id = sft_queue.get(block=False)
        except queue.Empty:
            logging.info("Queue is empty.  Process {} is returning.".format(os.getpid()))
            break
        m = subdir_p.match(str(analysis_id))
        subdir = m.group(1)
        subdir = os.path.join(archive_dir,subdir)
        dbsft.output_dir = subdir
        out_file = dbsft.archive_sft(analysis_id)
        logging.info("SFT for {} saved as {}.".format(analysis_id,out_file))

def get_edit_epoch_data(odb):
    """ Get analysis_ids whose metadata has been edited, and the last timestamp of editing
    """
    cursor = odb.cursor
    sql = "select analysis_id,max(timestamp) from experiment_parameter_snapshot xps join analysis a on a.experiment_id=xps.experiment_id group by analysis_id"
    cursor.execute(sql)
    all_rows = cursor.fetchall()
    edit_data = {}
    for row in all_rows:
        analysis_id,timestamp = row
        unix = timestamp.timestamp()
        edit_data[analysis_id] = unix
    return edit_data

def get_saved_analyses(archive_dir,odb):
    edit_epoch_data = get_edit_epoch_data(odb)
    command = "find {} -name \*.sft.csv".format(archive_dir)
    out = subprocess.Popen(command,shell=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    (stdout,stderr) = out.communicate()
    file_list = stdout.decode().split("\n")
    saved_analyses = []
    p = re.compile("0*(\d+)")
    for full_path in file_list:
        try:
            file_last_mod = os.path.getmtime(full_path)
        except FileNotFoundError:
            continue
        file_name = os.path.basename(full_path)
        m = p.search(file_name)
        if (m):
            analysis_id = int(m.group(1))
            if analysis_id in edit_epoch_data:
                if file_last_mod < edit_epoch_data[analysis_id]:
                    logging.info("Analysis {} has been edited {} since archive creation {}; exclude it from archived list so it will be recreated.".format(analysis_id,edit_epoch_data[analysis_id],file_last_mod))
                    continue
            saved_analyses.append(analysis_id)
    return saved_analyses

# The time a loading cycle takes is unpredictable (it is a function of how many files there are to load, 
# how many sources they contain, etc.  If a cycle completes quickly, we don't want to start a new cycle immediately,
# because this will incur extra s3 costs. So, as soon as a cycle finishes, or min_cycle_delta after the last cycle start,
# whichever comes last. I'm going to try 8 hours to start:

min_cycle_delta = datetime.timedelta(minutes=10)

def clean_up_sfts(saved_analyses,extant_analyses):
    for analysis_id in saved_analyses:
        if analysis_id not in extant_analyses:
            dbsft = dbSFT(archive_root=archive_dir)
            full_path = dbsft.get_archive_location(analysis_id=analysis_id)
            logging.info("Deleting orphan file {}".format(full_path))
            os.remove(full_path)

def run_cycle_multi(processes=1,archive_dir=None,schema=None,instance=None):
    """Launch a loading cycle with the specified number of processes.  Return time in seconds to sleep before next cycle
    """
    cycle_start = datetime.datetime.now()
    odb = OptoDB()
    odb.schema = schema
    odb.instance = instance
    odb.connect()
    logging.info("Connected to {}".format(odb.qsm))
    c = odb.cursor
    
    saved_analyses = get_saved_analyses(archive_dir,odb)
    logging.info("Got saved...")
    pending_analyses = []
    expired_analyses = []
    project_ids = []
    sql = "select project_id from project where auto_sft = 1"
    c.execute(sql)
    all_rows = c.fetchall()
    for row in all_rows:
        (project_id,) = row
        project_ids.append(project_id)
    instring = ",".join([str(x) for x in project_ids])
    sql = "select analysis_id from analysis a join experiment x on a.experiment_id = x.experiment_id where project_id in ({}) and a.loading_completed = 1 and x.loading_completed = 1 order by imaging_start desc".format(instring)
    c.execute(sql)
    all_rows = c.fetchall()
    extant_analyses = []
    for row in all_rows:
        (analysis_id,) = row
        if analysis_id not in saved_analyses:
            pending_analyses.append(analysis_id)
        extant_analyses.append(analysis_id)
    logging.info("Got loaded")
    # delete any saved files that don't correspond to a file currently in the db
    clean_up_sfts(saved_analyses,extant_analyses)
                     
    sft_count = len(pending_analyses)
    # if there are SFTs to make...
    if sft_count > 0:
        # create a queue; possible it doesn't need to be joinable but i initially could not get it to work 
        # with a regular queue
        sft_queue = multiprocessing.JoinableQueue()
        # add all the files
        [sft_queue.put(analysis_id) for analysis_id in pending_analyses]

        # spawn a pool of processes
        logging.info("Spawning {} process(es) for queue of {} files".format(processes,sft_count))
        pool = multiprocessing.Pool(processes,sfter_main,(sft_queue,schema,instance,archive_dir))
        # took me a while to understand I need to close and then join the pool.  I don't really understand this...
        pool.close()
        pool.join()
        cycle_end = datetime.datetime.now()
        cycle_time_delta = cycle_end - cycle_start
        cycle_time_seconds = cycle_time_delta.total_seconds()
        cycle_hours, remainder = divmod(cycle_time_seconds,3600)
        cycle_minutes,cycle_seconds = divmod(remainder,60)
        seconds_per_file = cycle_time_seconds/sft_count
        file_hours, remainder = divmod(seconds_per_file,3600)
        file_minutes,file_seconds = divmod(remainder,60)
        file_delta = cycle_time_delta/sft_count
        
        # report completion of the cycle and some stats
        
        logging.info("Completed queue of {} experiments in {}h {}m {}s ({} per experiment).".format(sft_count,cycle_hours,cycle_minutes,cycle_seconds,str(file_delta)))
    else:
        logging.info("current_queue_size = 0")
        logging.info("No SFTs to create.")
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
#    time.sleep(60)
    while True:
        if not os.path.isdir(archive_dir):
            logging.warning("The archive dir ({}) doesn't exist (or isn't a directory). I quit.".format(archive_dir))
            raise Exception("No archive directory")
        sleep_time = run_cycle_multi(processes=1,schema='optodb',instance='prod',archive_dir=archive_dir)
        logging.info("Finished cycle, sleeping for {} seconds.".format(sleep_time))
        time.sleep(sleep_time)
    
