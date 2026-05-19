import sys
import os
import re
import time
import datetime
from collections import deque

from PyQt5 import QtCore, QtGui, QtWidgets, uic
from PyQt5.QtWidgets import QListWidget


class ClickableQListWidget(QListWidget):
    itemRemovedEvent = QtCore.pyqtSignal(int, QtWidgets.QListWidgetItem)
    _contextMenu = None

    def __init__(self, parent=None):
        super(ClickableQListWidget, self).__init__(parent)
        self.itemClicked.connect(self.onItemClicked)
        self.itemPressed.connect(self.onItemPressed)
        self._initContextMenu()

    def _initContextMenu(self):
        self._contextMenu = QtWidgets.QMenu(self)
        self.removeAction = self._contextMenu.addAction("Remove")

    def mousePressEvent(self, event):
        self._mouse_button = event.button()
        self._event_pos = event.pos()
        super(ClickableQListWidget, self).mousePressEvent(event)

    def onItemClicked(self, item):
        return

    def onItemPressed(self, item):
        if self._contextMenu is None:
            return

        self.setCurrentItem(item)
        if self._mouse_button == 2:   # Right-click
            action = self._contextMenu.exec_(self.mapToGlobal((self._event_pos)))
            if action is self.removeAction:
                self.itemRemovedEvent.emit(self.indexFromItem(self.currentItem()).row(), item)

    def DeleteItem(self, item):
        if self.findItems(item.text(), QtCore.Qt.MatchExactly) is not None:
            self.takeItem(self.indexFromItem(item).row())
            self.repaint()


