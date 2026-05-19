from PipelineControl.PipelineController import PipelineController
"""
This file exists to prevent confusion and allow inexperienced users to start
the pipeline from the top level of the repository without needing to dig into
any subfolders to figure it out
"""

PipelineController(['Uploader', 'OnlineAnalyser', 'Downloader', 'Emailer'])