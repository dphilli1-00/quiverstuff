
class QSourceCollector:

    def __init__(self):
        self.sources = None

    def Start(self):
        raise NotImplementedError()

    def Stop(self):
        raise NotImplementedError()