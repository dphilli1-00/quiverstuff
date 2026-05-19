from optodb import OptoDB
import os
import sys
import warnings
import MySQLdb

warnings.filterwarnings('error',category=MySQLdb.Warning)
#dir = "/Volumes/SCIENTIFIC_DATA/JSON for Dave Rose 2016-12-01"
#dir = "/Volumes/Internal Data/Users/david.rose/2016-12-25 Json"
#dir = "/Volumes/Internal Data/Users/david.rose/2016-01-12 Json"
dir = "/Users/rose/Documents/Data"
for sub in os.listdir(dir):
    for file in os.listdir(os.path.join(dir,sub)):
        print(file)
#        if not file == '2016-11-18_13_25_58_142.json':
#            continue
        infile = open(os.path.join(dir,sub,file))
        json_string = infile.read()
        odb = OptoDB()
        odb.testing = False
        odb.verbose = True
        odb.load_analysis_json(json_string)
print("Finished.")
