import os, time

# BE REALLY CAREFUL RUNNING THIS - if you change localFolder to the base of the synology then all of our Qsms would disappear

# localFolder = 'T:\\Users\\adam.barnett\\2018-08-01_DerekCyr_FireflyThree - Copy'
#
# Start = time.time()
# localFiles = []
# for dirpath, dirnames, filenames in os.walk(localFolder):
#       for filename in filenames:
#         localFiles.append(os.path.join(dirpath, filename))
#
# stopHere = 1
# print('there are ' +  str(len(localFiles)) + ' files')
#
# movies = 0
# for file in localFiles:
#   if file.endswith('.qsm'):
#     os.remove(file)
#     movies += 1
#
#
# End = time.time()
# print('total time to delete was: ' + str(End-Start))
# print('total number of movies was: ' + str(movies))