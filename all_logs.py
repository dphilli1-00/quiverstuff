import json
import pathlib
import pdb
from search_logs import summarize_log_timing, find_git_string

# This part you'll have to customize probably to your own situation
# I used `aws s3 cp` to download all the log files from a round of analysis
# list_of_log_files = sorted(pathlib.Path('~/Downloads').expanduser().absolute().glob('**/clientError*.log'))
# For Nate's PC Analysis, output folders are: StandardRun_NewAMI, OneCore_NewAMI, 
#   NoPar_NewAMI, ThreeCore_NewAMI, FourCore_NewAMI
# list_of_log_files = sorted(pathlib.Path('T:/Users/nate.delaneybusch/Projects/PerformanceChallenge2020/EC2Optimization/NoPar_NewAMI').glob('**/clientError*.log'))
# list_of_log_files = sorted(pathlib.Path('T:/Users/nate.delaneybusch/Projects/PerformanceChallenge2020/EC2Optimization/OneCore_NewAMI').glob('**/clientError*.log'))
# list_of_log_files = sorted(pathlib.Path('T:/Users/nate.delaneybusch/Projects/PerformanceChallenge2020/EC2Optimization/StandardRun_NewAMI').glob('**/clientError*.log'))
# list_of_log_files = sorted(pathlib.Path('T:/Users/nate.delaneybusch/Projects/PerformanceChallenge2020/EC2Optimization/ThreeCore_NewAMI').glob('**/clientError*.log'))
list_of_log_files = sorted(pathlib.Path('T:/Users/nate.delaneybusch/Projects/PerformanceChallenge2020/EC2Optimization/FourCore_NewAMI').glob('**/clientError*.log'))
log_summary = dict()
for log in list_of_log_files:
    print(log)
    print(find_git_string(log))
    clean_key = log.stem.replace("-", "_")
    try:
        log_summary[clean_key] = summarize_log_timing(log)
    except KeyError:
        log_summary[clean_key] = 'Failed'


with open('log_timing_summary.json', 'wt') as file:
    json.dump(log_summary, file)

