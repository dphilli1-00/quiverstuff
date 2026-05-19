fileName = 'T:\\NA6\\2022_NA6\\2022-07-27_JaneJacques_FireflySix_NA6-094_02\\Savefasts\\firstHalf\\sourceFeatureTable 60579A88 Cell Id-Plate Id-Plate Type-Cell Type-Project-Exp Description-Div-Cell Plate Barcode-Genotype-Genotype Short-Supplementals-Dmd Od Filter-Temperature-Genotype.mat'
import os
allFolders = [r'T:\NA6', r'T:\UBE', r'T:\STX', r'T:\EPI', r'V:\UBE', r'V:\STX', r'V:\NA6', r'S:\RSR', r'T:\RSR', r'T:\FUS', r'V:\RSR']
#allFolders = [r'S:\RSR', r'T:\RSR', r'T:\FUS', r'V:\RSR']

count = 0
for folder in allFolders:
    localFiles = []
    for dirpath, dirnames, filenames in os.walk(folder):
        for filename in filenames:
            localFiles.append(os.path.join(dirpath, filename))
    for path in localFiles:
        if len(path) > 255:
            print(path)
            print(len(path))
            count += 1


print(count)
