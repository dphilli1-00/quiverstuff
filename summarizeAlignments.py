# USAGE: python summarizeAlignments.py inputfilename outputfilename targetgene
# Note that the input file should have 5 columns: asoid, gene alignment, tarseq, edit distance, MD tag, CIGAR, and longest alignment length
# Output will have one row per asoid, 4 columns: asoid, min edit distance, max alignment length, number of disqualifying alignments

import re
import csv
import os
import sys

# Read input and output filenames
inputfilename = sys.argv[1]
outputfilename = sys.argv[2]
# Note that casing has to be correct
targetgene = sys.argv[3]

with open(outputfilename, 'w') as outputfile:
    with open(inputfilename) as alignments:
        alignment_reader = csv.reader(alignments, delimiter='\t')
        minEditDistance = {}
        maxAlignmentLength = {}
        numDisqualifyingAlignments = {}
        for line in alignment_reader:
            #Skip alignments to the intended target gene
            if line[1][0:len(targetgene)] != targetgene:
                #grab relevant features
                asoid = line[0]
                gene = line[1]
                editDistance = int(line[3][5])
                alignmentLength = int(line[6])
                disqualifyingAlignment = 0
                if editDistance < 2:
                    disqualifyingAlignment = 1
                elif alignmentLength > 17:
                    disqualifyingAlignment = 1
                #Update minimum edit distance
                if asoid in minEditDistance.keys():
                    if minEditDistance.get(asoid) > editDistance:
                        minEditDistance.update({asoid:editDistance})
                else:
                    minEditDistance.update({asoid: editDistance})
                #Update maximum alignment length
                if asoid in maxAlignmentLength.keys():
                    if maxAlignmentLength.get(asoid) < alignmentLength:
                        maxAlignmentLength.update({asoid:alignmentLength})
                else:
                    maxAlignmentLength.update({asoid: alignmentLength})
                #If this is a disqualifying alignment, add it to the tally
                if asoid in numDisqualifyingAlignments.keys():
                    updateDisqualifyingAlignments = numDisqualifyingAlignments.get(asoid) + disqualifyingAlignment
                    numDisqualifyingAlignments.update({asoid:updateDisqualifyingAlignments})
                else:
                    numDisqualifyingAlignments.update({asoid: disqualifyingAlignment})

    for asoid in minEditDistance.keys():
        outputfile.write(asoid+'\t'+str(minEditDistance.get(asoid))+'\t'+str(maxAlignmentLength.get(asoid))+'\t'+str(numDisqualifyingAlignments.get(asoid))+'\n')