import os
from MakePresentation import comparisonSlide, MakePres


# Setup variables
figureBaseLocation = 'T:\\Users\\nate.delaneybusch\\Projects\\VFX\\'
roundNames = ['71.01', '75.01', '64.02', '71.02', '75.02',
              '61.01', '68.01', '61.02', '68.02',
              '72.01', '76.01', '65.02', '72.02', '76.02',
              '62.01', '69.01', '62.02', '69.02']
DIV30 = '.01'
DIV45 = '.02'
mainFigureFolder = 'chrisplots'
figureVersionsToIgnore = ['propZero', 'propOne', '_First_', 'propMinusOne']
foldersToCompare = ['choc2figs', 'vrtxfigs']


def MakeSlidesFromFeature(featureName, roundsToRun=None, featureNameHumanReadable='', outputDirectory=''):
    DIVComparisons = {} # stores the elements for these slides in the form:
                # [title, right image, right image title, left image, left image title]
    comparisonSlideList = []
    if not roundsToRun:
        roundsToRun = range(0,len(roundNames))

    if not outputDirectory:
        # then we default to a folder in the user's documents folder
        outputDirectory = os.path.expanduser('~') + '\\Documents\\OutputFigures'
    if not os.path.isdir(outputDirectory):
        os.mkdir(outputDirectory)

    for roundID in roundsToRun:
        round = roundNames[roundID]
        print('finding all images for: ' + round)
        roundPath = figureBaseLocation + round.replace('.', '_')
        if os.path.isdir(roundPath):
            # first gather the Lentivirus figures within that round
            images = []
            imageTitles = []
            for subfolder in foldersToCompare:
                subFolderPath = roundPath + '\\' + subfolder
                if os.path.isdir(subFolderPath):
                    image = findFiguresInFolder(subFolderPath, featureName)
                    if image:
                        images.append(subFolderPath + '\\' + image)
                        imageTitles.append('Lenti ' + image[:-5] + ' ' + round)
            if len(images) == 1:
                comparisonSlideList.append(comparisonSlide(featureName, images[0], imageTitles[0]))
            elif len(images) == 2:
                comparisonSlideList.append(comparisonSlide(featureName, images[0], imageTitles[0], images[1], imageTitles[1]))
            # next check for DIV Comparisons
            # this section assumes these will keep the xx.yy format where xx
            # is the same between two DIV comparisons, and yy is 01 = DIV30 and 02 = DIV45
            subFolderPath = roundPath + '\\' + mainFigureFolder
            if os.path.isdir(subFolderPath):
                image = findFiguresInFolder(subFolderPath, featureName)
                if not DIVComparisons.has_key(round[0:2]):
                    # then we set up the title
                    DIVComparisons[round[0:2]] = [featureName, '', '', '', '']
                if round[3:] == '01':
                    DIVComparisons[round[0:2]][3] = subFolderPath + '\\' + image
                    DIVComparisons[round[0:2]][4] = 'DIV 30 - ' + round
                if round[3:] == '02':
                    DIVComparisons[round[0:2]][1] = subFolderPath + '\\' + image
                    DIVComparisons[round[0:2]][2] = 'DIV 45 - ' + round
    for key in DIVComparisons:
        # remove any empty images that still exist
        newSlide = filter(None, DIVComparisons[key])
        if len(newSlide) == 3:
            comparisonSlideList.append(comparisonSlide(newSlide[0], newSlide[1], newSlide[2]))
        elif len(newSlide) == 5:
            comparisonSlideList.append(
                comparisonSlide(newSlide[0], newSlide[1], newSlide[2], newSlide[3], newSlide[4]))
    if featureNameHumanReadable:
        MakePres(comparisonSlideList, featureNameHumanReadable, outputDirectory)
    else:
        MakePres(comparisonSlideList, featureName, outputDirectory)



def findFiguresInFolder(folder, figureName):
    figureMatch = ''
    if os.path.isdir(folder):
        allNames = os.listdir(folder)
        for name in allNames:
            if figureName in name:
                ignoreFigure = False
                for ignore in figureVersionsToIgnore:
                    if ignore in name:
                        ignoreFigure = True
                        break
                if not ignoreFigure:
                    if figureMatch:
                        print('ERROR TWO MATCHING FILES FOUND:')
                        print('folder:' + folder + ' contains ' + figureName + ' in at least two files')
                        print('the files found were: ' + name + ' and ' + figureMatch)
                        #raise ValueError('Could not find single match for a feature from one round')
                    else:
                        figureMatch = name
    return figureMatch

if __name__ == "__main__":
    featureSetExcite = ['SC_1_frequency',
       'SC_2_frequency',
       'SC_3_spikeFrequencyAdaptation',
       'Ramp_1_firstSpikeStimulusPower',
       'Ramp_2_firstSpikeStimulusPower',
       'Ramp_2_lastSpikeTime',
       'Ramp_1_preMaxConcavity',
       'Ramp_2_riseTime']
    # Excitability features are the first 9 rounds
    for feature in featureSetExcite:
        MakeSlidesFromFeature(feature, roundsToRun=range(0,9), featureNameHumanReadable=feature + ' - Excitability Assay')
    featureSetSpont = ['SC_1_frequency',
      'SC_1_riseTime',
      'SC_1_preMaxConcavity',
      'SC_1_postMaxConcavity',
      'Ramp_2_riseTime',
      'Ramp_1_firstSpikeStimulusPower',
      'Ramp_2_lastSpikeStimulusPower',
      'Staircase_1_averageBurstDuration',
      'Staircase_1_averageBurstSpikeFrequency']
    for feature in featureSetSpont:
        MakeSlidesFromFeature(feature, roundsToRun=range(9,17), featureNameHumanReadable=feature + ' - Spontaneous Assay')