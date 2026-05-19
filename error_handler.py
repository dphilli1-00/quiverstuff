from contextlib import contextmanager
from typing import Optional

from src.utils.logger import logger


class ToolExecutionError(Exception):
    """Custom exception for tool execution failures"""

    pass


@contextmanager
def handle_tool_errors(tool_name: str, error_prefix: Optional[str] = None):
    """Context manager for standardized error handling in tools"""
    try:
        yield
    except Exception as e:
        prefix = f"{error_prefix}: " if error_prefix else ""
        error_msg = f"{prefix}Error in {tool_name}: {str(e)}"
        logger.error(error_msg, exc_info=True)
        raise ToolExecutionError(error_msg)
