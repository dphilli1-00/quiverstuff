"""
Gives an estimate of how long the plates take from recording to analysis.
Does this by:
- finding all FOV XXXX savefasts
- finding each ones creation date (i.e. when the movie was analysed)
- finding the associated movie date (i.e. when the initial movie was made)
"""

import boto3, botocore, datetime
import pytz

utc=pytz.UTC

targetBucket = 'qstatebio-volatile'
fileType = '.savefast'
FOVNumber = '/FOV_0060/' #CHANGE THIS to look at longer runs but keep the formatting of FOV names (so 0288 is the other one I was mainly doing)
session =  boto3.Session()
s3 = session.resource('s3')
times = {}
stop = 0
bucketObject = s3.Bucket(targetBucket)
buh = bucketObject.objects.all()
for object in bucketObject.objects.all():
  name  = object.key
  if name.endswith(fileType) and FOVNumber in name and not 'pairwise' in name:
    print(name)
    timeOfAnalysis = object.last_modified
    timeOfCreation = utc.localize(datetime.datetime.strptime(name[-32:-13], '%Y-%m-%d_%H_%M_%S'))
    timeForTurnAround = (timeOfAnalysis - timeOfCreation).total_seconds()
    if timeForTurnAround/3600.0 < 100:
      # discard any that took longer than 100 hours
      times[timeOfCreation] = timeForTurnAround
  stop += 1
  if stop % 10000 == 0:
    print(stop)
  #if stop == 100:
  #  break

#outputDates = []
outputTimes = []
outputDates = '{'
for key in times.keys():
  outputDates = outputDates + "'" + key.strftime('%Y-%m-%d_%H_%M_%S') + "'" + ", "
  outputTimes.append(times[key])

outputDates = outputDates + '}'

print('COPY PASTE all of these next lines into the matlab command line')
print('dates = ' + outputDates + ';')
print('values = ' +  str(outputTimes) + ';')

print("dateArray = [datetime('now')];")
print("for i = 1:numel(dates)")
print("    dateArray(i) = datetime(dates{i}, 'InputFormat', 'yyyy-MM-dd_HH_mm_ss');")
print("end")
print("figure; h = plot(dateArray, values/3600, '.'); set(h, 'Marker', 'square')")