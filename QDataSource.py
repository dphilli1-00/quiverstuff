"""
The intended implementation for inheritors of this class is:
    1. QDataSource is initialized with configuration information
    2. ConnectSource() is called
        a. if ActiveMonitoring == True, StartSourceMonitoring() is called on successful connection
    3. Monitoring program periodically calls QDataSource.Update() for each source to retrieve latest data
       Update() returns object of type QData (class responsible for data writing)
    4. End of monitoring
        a. if ActiveMonitoring == True, StopSourceMonitoring() is called prior to disconnecting source
    5. DisconnectSource() is called
"""

class QDataSource():
    """
    Base class for new data sources to be monitored by QSourceCollector.

    Required functions:
        ConnectSource()
        DisconnectSource()
        Update()
    """

    SourceName = ""             # string representation of data source name
    SourceConnected = False     # True if Source is connected
    SourceMonitoring = False    # indicates source monitoring required (i.e. continuous connection)
    SourceMonitoringOn = False  # True if active monitoring has been started
    UpdateInterval = -1         # seconds, only used if ActiveMonitoring = True

    ConnectionCfg = dict()      # key-value dictionary, keys unique to each type of data source.
                                # contains information required for connection to data source
                                # (ex. IP address, port number, filename, etc.)

    def ConstructFromDictionary(self, dict):
        for propName in dict.keys():
            setattr(self, propName, dict[propName])

    def Update(self):
        """
        Method to retrieve source information for each update cycle

        Returns child class of QData.
        """
        raise NotImplementedError()

    def ConnectSource(self):
        """
        Connect to Source to monitor.

        Returns True if Source successfully connected.
        """
        raise NotImplementedError()

    def DisconnectSource(self):
        """
        Disconnect from Source.
        """
        raise NotImplementedError()

    def StartSourceMonitoring(self):
        """
        Starts active Source monitoring. Designed for use with sources that require additional processing resources
        (i.e. additional threads) to collect/generate source data.
        """
        raise NotImplementedError()

    def StopSourceMonitoring(self):
        """
        Stops active monitoring of Source
        """
        raise NotImplementedError()
