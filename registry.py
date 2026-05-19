"""
Tool Registry System

This module provides a centralized registry for all tools available to the agent.
Tools are automatically registered when imported, making them available to the LLM.

CUSTOMIZE: Import your custom tools here to register them with the system.
"""

from typing import Dict, List, Type

from src.tools.base import BaseTool

# Base tools (required for agent functionality)
from src.tools.respond_message import RespondMessageTool
from src.tools.think import ThinkTool

# Example tools (can be removed if not needed)
from src.tools.uniprot import UniProtNameSearchTool, UniProtIDSearchTool, UniProtIDMappingTool
from src.tools.kegg import KeggKeywordSearchTool, KeggIdSearchTool


class ToolRegistry:
    """
    Central registry for all agent tools.

    Tools are automatically registered when their classes are instantiated below.
    The registry provides methods to:
    - Get a tool instance by name
    - Get all registered tools
    - Get tool schemas for LLM prompting
    """

    _tools: Dict[str, Type[BaseTool]] = {}

    @classmethod
    def register(cls, tool_class: Type[BaseTool]) -> None:
        """Register a tool class with the registry."""
        instance = tool_class()
        cls._tools[instance.name] = tool_class

    @classmethod
    def get_tool(cls, name: str) -> BaseTool:
        """Get a new instance of a tool by name."""
        if name not in cls._tools:
            raise ValueError(f"Tool '{name}' not found in registry")
        return cls._tools[name]()

    @classmethod
    def get_all_tools(cls) -> List[BaseTool]:
        """Get instances of all registered tools."""
        return [tool_class() for tool_class in cls._tools.values()]

    @classmethod
    def get_all_schemas(cls) -> List[dict]:
        """Get schemas for all registered tools."""
        return [tool.get_schema() for tool in cls.get_all_tools()]


# Register all tools
# CUSTOMIZE: Add your custom tools to this tuple to register them
tools = (
    RespondMessageTool,      # Required: Final response to user
    ThinkTool,               # Required: Chain of thought reasoning
    UniProtNameSearchTool,   
    UniProtIDSearchTool,   
    UniProtIDMappingTool,
    KeggKeywordSearchTool,
    KeggIdSearchTool
)

# Auto-register all tools
for tool in tools:
    ToolRegistry.register(tool)
