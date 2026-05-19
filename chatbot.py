import base64
import json
import time
from copy import deepcopy
from typing import Dict, List

import boto3
import chainlit as cl
import tiktoken

from src.tools.registry import ToolRegistry
from src.tools.think import ThinkTool
from src.utils.config import AWS_CONFIG
from src.utils.logger import logger
from src.utils.prompt_manager import PromptManager


class Chatbot:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.client = self._init_bedrock_client()
        self.prompt_manager = PromptManager("src/prompts")
        self.think_tool = ThinkTool()
        # Use gpt-4o as proxy for antrhopic models ..........
        self.encoding = tiktoken.encoding_for_model("gpt-4o")

    def _init_bedrock_client(_self):
        client = boto3.client(
            service_name="bedrock-runtime",
            region_name=AWS_CONFIG["region_name"],
        )
        return client

    async def _slide_message_window(
        self,
        messages: list[dict],
        allowed_input_tokens: int = 150_000,
    ) -> list[dict]:
        """Retain only the last tokens of the conversation"""
        filtered_messages = deepcopy(messages)
        per_message_tokens = []

        for message in messages:
            try:
                message_text = message["content"][0]["text"]
                per_message_tokens.append(len(self.encoding.encode(message_text)))
            except Exception as e:
                logger.error(f"Error counting tokens: {e}")
                per_message_tokens.append(float("inf"))

        logger.info(f"Total tokens for entire history: {sum(per_message_tokens)}")

        while sum(per_message_tokens) > allowed_input_tokens:
            filtered_messages.pop(0)
            per_message_tokens.pop(0)

        return filtered_messages

    async def _get_chat_request_body(
        self,
        messages: List[cl.Message],
        is_thinking: bool = False,
    ) -> Dict:
        formatted_messages = []
        for msg in messages:
            try:
                content = json.loads(msg.content)
            except json.JSONDecodeError:
                content = msg.content
            image = (
                content.pop("image")
                if isinstance(content, dict) and "image" in content
                else None
            )
            formatted_msg = {
                "role": msg.type.replace("_message", ""),
                "content": [
                    {
                        "text": json.dumps(content, indent=4),
                    }
                ],
            }
            if image:
                formatted_msg["content"].append(
                    {
                        "image": {
                            "format": "png",
                            "source": {
                                "bytes": base64.b64decode(image.encode("utf-8")),
                            },
                        }
                    }
                )
            formatted_messages.append(formatted_msg)

        filtered_messages = await self._slide_message_window(formatted_messages)
        system_message = self.prompt_manager.get_prompt("system")

        if not is_thinking:
            tool_config = {
                "tools": [
                    {"toolSpec": schema} for schema in ToolRegistry.get_all_schemas()
                ],
                "toolChoice": {"any": {}},
            }
        else:
            tool_config = {
                "tools": [{"toolSpec": self.think_tool.get_schema()}],
                "toolChoice": {"tool": {"name": self.think_tool.name}},
            }

        return {
            "modelId": self.model_id,
            "messages": filtered_messages,
            "system": [{"text": system_message}],
            "toolConfig": tool_config,
        }

    async def get_response(
        self,
        messages: list[cl.Message],
        is_thinking: bool = False,
    ) -> cl.Message | tuple[str, dict]:
        """Get response from Claude and handle any tool usage"""
        request_params = await self._get_chat_request_body(messages, is_thinking)

        logger.info("Sending request to Bedrock...")
        start_time = time.time()
        response = self.client.converse(**request_params)
        elapsed_time = time.time() - start_time
        logger.info(f"Bedrock response received in {elapsed_time:.2f} seconds")

        content_items = response["output"]["message"]["content"]

        logger.debug(f"Claude raw response: {json.dumps(response, indent=2)}")
        logger.debug(f"Content items: {json.dumps(content_items, indent=2)}")

        if not any("toolUse" in item for item in content_items):
            full_content = " ".join(
                item["text"] for item in content_items if "text" in item
            )
            logger.debug(f"Non-tool response content: {full_content}")
            return cl.Message(content=full_content, type="assistant_message")

        tool_item = next(item for item in content_items if "toolUse" in item)
        tool_use = tool_item["toolUse"]
        logger.info(f"Tool use detected: {json.dumps(tool_use, indent=2)}")
        return tool_use["name"], tool_use["input"]

    async def execute_tool(self, tool_name: str, tool_args: dict) -> str:
        """Execute the specified tool and return both the request and response"""
        logger.info(f"Executing tool: {tool_name}")
        tool = ToolRegistry.get_tool(tool_name)
        logger.info("Handling tool response")
        tool_response = await tool.handle_response(
            {"name": tool_name, "input": tool_args}
        )
        return tool_response
