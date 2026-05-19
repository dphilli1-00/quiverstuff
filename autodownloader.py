#!/usr/bin/env
from optodb import OptoDB
import os
#import MySQLdb
import re
import traceback
import datetime
import ntpath
import logging
import time
import glob
import sys
total_download_limit = 1000
#staging_dir = "/compbio/prod/data/optodb_staging"
staging_dir = "/home/ec2-user/staging/optodb_staging"
prioritize = True
prioritize = False
# The time a loading cycle takes is unpredictable (it is a function of how many files there are to load, 
# how many sources they contain, etc.  If a cycle completes quickly, we don't want to start a new cycle immediately,
# because this will incur extra s3 costs. So, as soon as a cycle finishes, or min_cycle_delta after the last cycle start,
# whichever comes last. I'm going to try 8 hours to start:

info_log_file = "/var/log/qstate/autodownloader.log"
err_log_file = "/var/log/qstate/autodownloader.err"

logging.basicConfig(level=logging.INFO,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s',filename=info_log_file)
logging.basicConfig(level=logging.ERROR,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s',filename=err_log_file)

min_cycle_delta = datetime.timedelta(minutes=15)

def get_download_total():
    all_files = glob.glob("{}/*/*.json".format(staging_dir))
    return len(all_files)
                          
def prioritize(pending_files):
    """Organize by date.  Prioritize all files from the most recent date, and then add files by reverse chronological loading date to 
    a total of total_download_limit files
    """
    logging.info("Raw pending count = {}".format(len(pending_files)))
    download_total = get_download_total()
    target_count = total_download_limit - download_total
    logging.info("Looking for {} more files.".format(target_count))
    by_date = {}
    logging.info("Download total is {}".format(download_total))
    for file_name,obj in pending_files.items():
        try:
            m = re.search(r'\d{4}-\d{2}-\d{2}',file_name)
            date_string = m.group(0)
            by_date.setdefault(date_string,{})[file_name] = obj
        except:
            raise
    output = {}
    for date in sorted(by_date,reverse=True):
        files = by_date[date]
        logging.info("For {} there are {}".format(date,len(files)))
        for file_name in sorted(files):
            obj = files[file_name]
            if len(output) >= target_count:
                logging.info("I got my {} files.".format(total_download_limit))
                break
            output[file_name] = obj
    logging.info("The priorizied length is ".format(len(output)))
    return output

if __name__ == "__main__":
    """When machine reboots (or process restarts) allow 5 minutes before doing anything.  This will prevent a /Volumes/MantraArchive folder from being created before the MantraArchive external drive has a chance to mount.  I think.
    """
#    time.sleep(300)



    if len(sys.argv) == 2:
        if sys.argv[1]=='dev':
            instance = 'dev'
            staging_dir = "/home/ec2-user/staging/optodb_staging_dev"
            s3_bucket = "qstatebio-testing"

        else:
            logging.error("not a useful input argument to run the autoloader. Terminating call.")
    elif len(sys.argv) > 2:
        logging.error("Too many input arguments to unpack")
    else:
        instance = 'prod'
        staging_dir = "/home/ec2-user/staging/optodb_staging"
        s3_bucket = "qstatebio-volatile"

    # instance = 'dev'
    # staging_dir = "/home/ec2-user/staging/optodb_staging_dev"

    while True:
        cycle_start = datetime.datetime.now()
        odb = OptoDB()
        odb.schema = 'optodb'
        odb.instance = instance
        odb.s3_bucket = s3_bucket
        odb.staging_dir = staging_dir
        odb.connect()
        logging.info("Connected to {}".format(odb.qsm))
        autoload_directories = odb.get_autoload_directories()
        pending_files = {}
        for directory in autoload_directories:
            logging.info("Checking {}".format(directory))
            pf = odb.get_pending_files(directory,staging_dir)
            total = len(pf)
            count = 0
            for file_name,obj in pf.items():
                logging.info("checking {}".format(file_name))
                staging_subdirectory = os.path.join(staging_dir,directory)
                source_e_tag = obj.e_tag.replace('"','')
                source_e_tag = obj.e_tag
                just_file_name = ntpath.basename(file_name)
                # check whether identical file exists.  
                dest_file = os.path.join(staging_dir,directory,just_file_name)
                logging.info("checking {}".format(dest_file))
                e_tag_file = dest_file + ".etag"
                last_mod_file = dest_file + ".mod"
                dest_e_tag = None
                count += 1
                logging.info("checking e tag {}".format(e_tag_file))
                if os.path.isfile(dest_file):
                    if os.path.isfile(e_tag_file) and os.stat(e_tag_file).st_mtime >= os.stat(dest_file).st_mtime:
                        with open(e_tag_file,'r') as f:
                            dest_e_tag = f.read()
                            logging.info("{} vs {}".format(dest_e_tag,source_e_tag))
                            if dest_e_tag == source_e_tag:
                                logging.info("Skipping {} ({} of {}), checksum matches existing file {}.".format(just_file_name,count,total,dest_file))
                                del(pf[file_name])
                                continue
            if len(pf) > 0:
                pending_files = {**pf,**pending_files}

        if prioritize:
            pending_files = prioritize(pending_files)
        odb.download_files(pending_files)
        cycle_end = datetime.datetime.now()
        logging.info("Download cycle complete.")
        next_cycle_time = cycle_start + min_cycle_delta
        if next_cycle_time <= cycle_end:
            logging.info("Beginning next download cycle immediately.")
            continue
        else:
            sleep_time_delta = (cycle_start + min_cycle_delta) - cycle_end
            sleep_time_seconds = sleep_time_delta.total_seconds()
        if sleep_time_seconds < 0:
            sleep_time_delta = datetime.timedelta(0)
            sleep_time_seconds = 0
        hours, remainder = divmod(sleep_time_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        logging.info("Next cycle begins in {}h {}m {}s at {}".format(hours,minutes,seconds,str(next_cycle_time)))
        time.sleep(sleep_time_seconds)

    
