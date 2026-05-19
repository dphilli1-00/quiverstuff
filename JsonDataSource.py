from DataSources import QDataSource

from watchdog.observers import Observer
from watchdog.events import LoggingEventHandler

class JsonDataSource(QDataSource):

    def __init__(self):
        self.JsonFileName = ""
        self.FilePath = ""

        self.fileWatchdog = None

    def JsonDataSource(self):
        """"""
        raise NotImplementedError()

    def Update(self):
        """"""
        # TODO: fileWatchdog will be running
        raise NotImplementedError()

    def ConnectSource(self):
        """"""
        eventHandler = JsonDataSourceEvent(self)
        self.fileWatchdog = Observer()
        self.fileWatchdog.schedule(eventHandler, self.filePath, recursive=True)
        self.fileWatchdog.start()
        # TODO: move observer to own thread to build data events

    def DisconnectSource(self):
        """
        Disconnect from Source.
        """
        if self.fileWatchdog is None or ~self.fileWatchdog.isAlive():
            return

        self.fileWatchdog.stop()
        self.fileWatchdog.join()

    def StartSourceMonitoring(self):
        """
        """
        raise NotImplementedError()

    def StopSourceMonitoring(self):
        """
        """
        raise NotImplementedError()

"""
Source event override for watchdog
"""
class JsonDataSourceEvent(LoggingEventHandler):

    def __init__(self, src_path):
        super().__init__(src_path)
        self.Parent = None

    def JsonDataSourceEvent(self, parent):
        self.Parent = parent

    def on_created(self, event):
        #TODO: mark file for data parsing
        return
