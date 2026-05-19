from src.tools.base import BaseTool
from src.utils.error_handler import handle_tool_errors


class ThinkTool(BaseTool):
    def __init__(self):
        self.name = "think"
        self.description = (
            "This tool should be used to think through the user's query, understand "
            "the context, decompose the problem, and determine which of the available "
            "tools is best suited to solve the problem. You should take into account "
            "the user's query, the tool calls that have been made, and the responses "
            "from these tools. Use markdown notation to format your response, but "
            "don't wrap it in a markdown block with triple backticks (```). "
            "Think step by step."
        )
        self.parameters = {
            "chain_of_thought": {
                "type": "string",
                "description": (
                    "Your chain of thought and reasoning for the user's query."
                ),
            },
        }
        self.required_params = list(self.parameters.keys())

    async def execute(self, chain_of_thought: str) -> str:
        """Generate a chain of thought for the user's query."""
        with handle_tool_errors(self.name):
            return chain_of_thought
