# USAGE: python returnAlignmentLengths.py inputfilename outputfilename
# Note that the input file should have 5 columns: asoid, gene alignment, tarseq, edit distance, MD tag, CIGAR
# Output will append longest contiguous match as a last column

import re
import csv
import os
import sys

def returnAlignmentLengths(md, cigar):
    # Start with MDtag and CIGAR string, return longest contiguous match
    # Get rid of 'MD:Z:' portion of the MD tag:
    md = md[5:]
    # Split MD tag into its components (digits, which indicate matches, and letters, which indicate mismatches)
    # Note that deletions will be parsed the same as mismatches-- which is actually okay downstream
    MD_split = re.findall('(\d+|[A-Za-z]+)', md)
    # Split cigar string into its subunits numM, numI, numD, which indicate alignment matches, insertions, and deletions
    CIGAR_split = re.findall('(\d+[A-Za-z]+)', cigar)

    # Reformat MD string into indexed 'M' for a match or letters for mismatches
    MD_reformatted = ''
    for stretch in MD_split:
        if stretch.isdigit():
            stretch = int(stretch) * 'M'
            MD_reformatted = MD_reformatted + stretch
        else:
            MD_reformatted = MD_reformatted + stretch

    converted_MD_CIGAR = MD_reformatted
    i = 0
    for subCIGAR in CIGAR_split:
        subCIGAR_type = subCIGAR[-1]
        if subCIGAR_type == 'M':
            # skip locations with matches
            i = i + int(subCIGAR[:-1])
        elif subCIGAR_type == 'I':
            # mark insertions with a single I, regardless of insertion length
            converted_MD_CIGAR = converted_MD_CIGAR[:i] + 'I' + converted_MD_CIGAR[i:]
            i = i + 1
        else:
            # deletions are accounted for in the converted MD tag, but we need to update the index
            i = i + int(subCIGAR[:-1])
    # Find the length of the longest uninterrupted run of Ms
    converted_MD_CIGAR = re.findall('M+', converted_MD_CIGAR)
    longest_contiguous_stretch = len(max(converted_MD_CIGAR, key = len))
    return(longest_contiguous_stretch)

# Read input and output filenames
inputfilename = sys.argv[1]
outputfilename = sys.argv[2]

with open(outputfilename, 'w') as outputfile:
    with open(inputfilename) as alignments:
        alignment_reader = csv.reader(alignments, delimiter='\t')
        for line in alignment_reader:
            length_return = returnAlignmentLengths(line[4], line[5])
            outputfile.write('\t'.join(line + [str(length_return)])+'\n')
