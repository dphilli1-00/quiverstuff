import json

from src.tools.base import BaseTool
from src.utils.error_handler import handle_tool_errors


class RespondMessageTool(BaseTool):
    def __init__(self):
        self.name = "respond_message"
        self.description = (
            "This tool should be used to respond to a user's message. "
            "It is typically suited to respond to general user queries, especially "
            "when none of the other tools are applicable in the context/situation. "
        )
        self.parameters = {
            "response": {
                "type": "string",
                "description": ("The response back to the user's message."),
            },
        }
        self.required_params = list(self.parameters.keys())

    async def execute(self, response: str) -> str:
        """Generic tool to respond to a user's message."""
        with handle_tool_errors(self.name):
            return json.dumps(response)
