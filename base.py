import asyncio
from typing import Any, Dict, List

from starlette.concurrency import run_in_threadpool

from src.utils.logger import logger


class BaseTool:
    name: str
    description: str
    parameters: Dict[str, Any]
    required_params: List[str]

    def get_schema(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": self.parameters,
                    "required": self.required_params,
                }
            },
        }

    async def handle_response(self, tool_use: Dict[str, Any]) -> str:
        """Handle the tool response in an async way"""
        logger.info(f"Handling tool response for {self.name}")
        if not asyncio.iscoroutinefunction(self.execute):
            tool_response = await run_in_threadpool(self.execute, **tool_use["input"])
        else:
            tool_response = await self.execute(**tool_use["input"])
        return tool_response

    def execute(self, **kwargs) -> str:
        """
        Default synchronous execute method.
        Override with async def if the tool performs async operations.
        """
        raise NotImplementedError
