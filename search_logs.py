import re
import pathlib
# import pdb

from datetime import datetime


# testLog = pathlib.Path("/home/mondegreen/testLog.txt")
# testLog = pathlib.Path("/home/mondegreen/Downloads/movie_0006/clientError_2018-08-01_12_02_08_027.log")

# filename should be a valid argument to open()
# Given that argument, `summarize_log_timing` will produce
# a dict object with duration (in seconds) of certain
# hard-coded periods in the analysis, based on ID strings left 
# in the logs
def summarize_log_timing(filename) -> dict:

    with open(filename, 'rt') as file:
        lines = file.readlines() 

    datetime_regex_pattern = '(\[[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9][\s][0-9][0-9].[0-9][0-9].[0-9][0-9]\])'

    log_timing = dict()
    for line in lines:
        if re.search(datetime_regex_pattern, line):
            match = re.search(datetime_regex_pattern, line)
            date_time_obj = datetime.strptime(match.group()[1:-1], '%Y-%m-%d %H.%M.%S')
            if "Entering CompiledAnalyzeMovie" in line:
                key = 'begin_cam'
                log_timing[key] = date_time_obj
            elif "Exiting CompiledAnalyzeMovie" in line:
                key = 'end_cam'
                log_timing[key] = date_time_obj
            elif "In CAM, immediately before LoadMovie()" in line:
                key = 'begin_load'
                log_timing[key] = date_time_obj
            elif "In CAM, immediately after LoadMovie()" in line:
                key = 'end_load'
                log_timing[key] = date_time_obj
            elif "In CAM, immediately before AnalyzeMovie()" in line:
                key = 'begin_analyze_movie'
                log_timing[key] = date_time_obj
            elif "In CAM, immediately after AnalyzeMovie()" in line:
                key = 'end_analyze_movie'
                log_timing[key] = date_time_obj
            elif "In CAM, immediately before savejson" in line:
                key = 'begin_savejson'
                log_timing[key] = date_time_obj
            elif "In CAM, immediately after savejson" in line:
                key = 'end_savejson'
                log_timing[key] = date_time_obj
            elif "In AM, immediately before GetSupplementalImages" in line:
                key = 'begin_gsi'
                log_timing[key] = date_time_obj
            elif "In AM, immediately after GetSupplementalImages" in line:
                key = 'end_gsi'
                log_timing[key] = date_time_obj
            elif "In AM, immediately before callAnalysis" in line:
                key = 'begin_call_analysis'
                log_timing[key] = date_time_obj
            elif "In AM, immediately after callAnalysis" in line:
                key = 'end_call_analysis'
                log_timing[key] = date_time_obj
            elif "In AM, immediately before ParallelBlock" in line:
                key = 'begin_parallel'
                log_timing[key] = date_time_obj
            elif "In AM, immediately after ParallelBlock" in line:
                key = 'end_parallel'
                log_timing[key] = date_time_obj
            elif "In AM, immediately before PreprocessMovie" in line:
                key = 'begin_preprocess_movie'
                log_timing[key] = date_time_obj
            elif "In AM, immediately after PreprocessMovie" in line:
                key = 'end_preprocess_movie'
                log_timing[key] = date_time_obj
            elif "In AM, immediately before SegmentMovie" in line:
                key = 'begin_segment_movie'
                log_timing[key] = date_time_obj
            elif "In AM, immediately after SegmentMovie" in line:
                key = 'end_segment_movie'
                log_timing[key] = date_time_obj
            elif "In AM, immediately before computeMovieProperties" in line:
                key = 'begin_cmp'
                log_timing[key] = date_time_obj
            elif "In AM, immediately after computeMovieProperties" in line:
                key = 'end_cmp'
                log_timing[key] = date_time_obj
            elif "In AM, immediately before getSourceProperties" in line:
                key = 'begin_gsp'
                log_timing[key] = date_time_obj
            elif "In AM, immediately after getSourceProperties" in line:
                key = 'end_gsp'
                log_timing[key] = date_time_obj
            elif "In SM, chopPixels, before" in line:
                key = 'before_sbpr'
                log_timing[key] = date_time_obj
            elif "In SM, chopPixels, after" in line:
                key = 'after_sbpr'
                log_timing[key] = date_time_obj
            elif "In SM>sbpr, numRegions ==" in line:
                key = 'sbpr_num_regions'
                log_timing[key] = date_time_obj
                log_timing['numRegions'] = int(re.search('numRegions == ([0-9]+)', line).group(1))
            elif "In SM>sbpr, numSources ==" in line:
                key = 'sbpr_num_sources'
                log_timing[key] = date_time_obj
                log_timing['numRegions'] = int(re.search('numSources == ([0-9]+)', line).group(1))
            elif "In SM, before postprocessSegmentation" in line:
                key = 'before_postprocess'
                log_timing[key] = date_time_obj
            elif "In SM, after postprocessSegmentation" in line:
                key = 'after_postprocess'
                log_timing[key] = date_time_obj
            elif "In SM>pps, before unfilterSource" in line:
                key = 'before_pps_unfilter'
                log_timing[key] = date_time_obj
            elif "In SM>pps, after unfilterSource" in line:
                key = 'after_pps_unfilter'
                log_timing[key] = date_time_obj
            elif "In SM>pps, before splitSource" in line:
                key = 'before_pps_split_source'
                log_timing[key] = date_time_obj
            elif "In SM>pps, after splitSource" in line:
                key = 'after_pps_split_source'
                log_timing[key] = date_time_obj
            elif "In SM>pps, before deduplicateSources" in line:
                key = 'before_pps_deduplicate'
                log_timing[key] = date_time_obj
            elif "In SM>pps, after deduplicateSources" in line:
                key = 'after_pps_deduplicate'
                log_timing[key] = date_time_obj
            else:
                print(line.strip())

    timing_summary = dict()
    timing_summary['total_analysis_duration'] = (log_timing['end_cam'] - log_timing['begin_cam']).total_seconds()
    timing_summary['load_duration'] = (log_timing['end_load'] - log_timing['begin_load']).total_seconds()
    timing_summary['analyze_movie_duration'] = (log_timing['end_analyze_movie'] - log_timing['begin_analyze_movie']).total_seconds()
    timing_summary['savejson_duration'] = (log_timing['end_savejson'] - log_timing['begin_savejson']).total_seconds()
    timing_summary['parallel_block_setup'] = (log_timing['end_parallel'] - log_timing['begin_parallel']).total_seconds()
    timing_summary['segment_movie_duration'] = (log_timing['end_segment_movie'] - log_timing['begin_segment_movie']).total_seconds()
    timing_summary['movie_props_duration'] = (log_timing['end_cmp'] - log_timing['begin_cmp']).total_seconds()
    timing_summary['source_props_duration'] = (log_timing['end_gsp'] - log_timing['begin_gsp']).total_seconds()
    timing_summary['postprocess_duration'] = (log_timing['after_postprocess'] - log_timing['before_postprocess']).total_seconds()
    timing_summary['unfilter_duration'] = (log_timing['after_pps_unfilter'] - log_timing['before_pps_unfilter']).total_seconds()
    timing_summary['split_duration'] = (log_timing['after_pps_split_source'] - log_timing['before_pps_split_source']).total_seconds()
    timing_summary['deduplicate_duration'] = (log_timing['after_pps_deduplicate'] - log_timing['before_pps_deduplicate']).total_seconds()
    timing_summary['sbpr_duration'] = (log_timing['after_sbpr'] - log_timing['before_sbpr']).total_seconds()

    # print(timing_summary)
    return timing_summary    

def find_git_string(filename) -> str:
    with open(filename, 'rt') as file:
        lines = file.readlines()

    for line in lines:
        match = re.search('from Analysis UpdateLoggingForPerformance', line)
        if match:
            return line.strip()